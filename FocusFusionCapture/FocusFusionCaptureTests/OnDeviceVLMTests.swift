import CoreGraphics
import CryptoKit
import Foundation
import UIKit
import XCTest
@testable import FocusFusionCapture

final class OnDeviceVLMTests: XCTestCase {
    // MARK: - Task 1.1 & 2.2: SceneBundleV1Input & som_markers.json Round-Trip / Replay

    func testSoMMarkersJsonRoundTripAndExplicitNulls() throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let markers = [
            SoMMarker(id: 1, normalizedXY: [0.25, 0.50], patchRadius: 16, dffDepthM: 0.84, lidarDepthM: 0.86),
            SoMMarker(id: 2, normalizedXY: [0.75, 0.40], patchRadius: 16, dffDepthM: nil, lidarDepthM: 1.42)
        ]
        let annotationSet = SoMAnnotationSet(
            sceneId: "scene_test_som",
            referenceWidth: 640,
            referenceHeight: 480,
            defaultPatchRadius: 16,
            updatedAtIso8601: "2026-12-04T18:00:00.000Z",
            markers: markers
        )

        try SoMAnnotationStore.save(annotationSet, to: dir)
        let rawJSON = try String(contentsOf: SoMAnnotationStore.fileURL(in: dir), encoding: .utf8)
        XCTAssertTrue(rawJSON.contains("\"dff_depth_m\" : null"), "Missing depth should encode explicit null")

        let reloaded = try XCTUnwrap(SoMAnnotationStore.load(from: dir))
        XCTAssertEqual(reloaded, annotationSet)
        let base = try makeSolidCGImage(width: 240, height: 180, r: 40, g: 40, b: 40)
        let originalOverlay = SoMMarkerRenderer.render(markers: markers, onto: base)
        let replayedOverlay = SoMMarkerRenderer.render(markers: reloaded.markers, onto: base)
        XCTAssertEqual(pixelBytes(of: replayedOverlay), pixelBytes(of: originalOverlay))

        let reindexed = SoMAnnotationStore.reindexed([markers[1]])
        XCTAssertEqual(reindexed.count, 1)
        XCTAssertEqual(reindexed[0].id, 1)
        XCTAssertEqual(reindexed[0].lidarDepthM, 1.42)
    }

    func testSceneBundleV1ReaderHandlesMissingDepthFilesGracefully() throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let rgb = try makeSolidCGImage(width: 64, height: 48, r: 80, g: 120, b: 160)
        try savePNG(rgb, to: dir.appendingPathComponent("rgb_reference.png"))

        let loaded = try SceneBundleV1Reader.load(bundleURL: dir)
        XCTAssertEqual(loaded.referenceWidth, 64)
        XCTAssertEqual(loaded.referenceHeight, 48)
        XCTAssertNil(loaded.dffDepth)
        XCTAssertNil(loaded.lidarDepth)
    }

    // MARK: - Task 1.2: Normalized Coordinate Mapping & Median Patch Depth Sampler

    func testDepthPatchSamplerResolutionMappingInvalidPixelsAndBoundaryClamping() {
        // Depth map at 40x30 representing a 160x120 RGB reference
        let w = 40
        let h = 30
        var values = [Float](repeating: 2.0, count: w * h)
        var conf = [UInt8](repeating: 2, count: w * h)

        // Around center (20, 15): inject valid 1.0, 1.2, 1.4 plus invalid NaN/0/neg/low-conf
        let cx = 20
        let cy = 15
        values[cy * w + cx] = 1.20
        values[cy * w + (cx - 1)] = 1.00
        values[cy * w + (cx + 1)] = 1.40
        values[(cy - 1) * w + cx] = .nan
        values[(cy + 1) * w + cx] = -0.5
        values[(cy - 1) * w + (cx - 1)] = 0.0
        values[(cy - 1) * w + (cx + 1)] = .infinity
        values[(cy + 1) * w + (cx + 1)] = 9.99
        conf[(cy + 1) * w + (cx + 1)] = 0 // low confidence ignored

        let depthMap = DepthMap2D(values: values, width: w, height: h, confidence: conf, minConfidence: 1)
        let stats = DepthPatchSampler.samplePatch(
            in: depthMap,
            normalizedXY: [Double(cx) / Double(w - 1), Double(cy) / Double(h - 1)],
            patchRadius: 6, // scaled from 160x120 -> ~1.5 px radius in 40x30
            referenceWidth: 160,
            referenceHeight: 120
        )
        XCTAssertNotNil(stats)
        if let stats {
            XCTAssertEqual(stats.medianMeters, 1.30, accuracy: 0.01)
            XCTAssertGreaterThanOrEqual(stats.validCount, 3)
        }

        // Boundary clamping outside [0, 1]
        let clamped = DepthPatchSampler.sampleMedianDepth(
            in: depthMap,
            normalizedXY: [1.8, -0.5],
            patchRadius: 4,
            referenceWidth: 160,
            referenceHeight: 120
        )
        XCTAssertNotNil(clamped)
        XCTAssertEqual(clamped ?? -1, 2.0, accuracy: 1e-4)

        // All-invalid depth map returns nil
        let invalidMap = DepthMap2D(
            values: [Float](repeating: .nan, count: 16),
            width: 4,
            height: 4
        )
        XCTAssertNil(
            DepthPatchSampler.sampleMedianDepth(
                in: invalidMap,
                normalizedXY: [0.5, 0.5],
                patchRadius: 2,
                referenceWidth: 16,
                referenceHeight: 16
            )
        )
    }

    // MARK: - Task 1.3 & 2.2: SoMMarkerRenderer & Deterministic Replay

    func testSoMMarkerRendererDimensionsAndReplayConsistency() throws {
        let base = try makeSolidCGImage(width: 240, height: 180, r: 40, g: 40, b: 40)
        let markers = [
            SoMMarker(id: 1, normalizedXY: [0.30, 0.35], patchRadius: 12, dffDepthM: 0.90, lidarDepthM: 0.92),
            SoMMarker(id: 2, normalizedXY: [0.70, 0.65], patchRadius: 12, dffDepthM: 2.10, lidarDepthM: 2.08)
        ]

        let rendered1 = SoMMarkerRenderer.render(markers: markers, onto: base)
        let rendered2 = SoMMarkerRenderer.render(markers: markers, onto: base)
        XCTAssertEqual(rendered1.width, 240)
        XCTAssertEqual(rendered1.height, 180)

        let bytes1 = pixelBytes(of: rendered1)
        let bytes2 = pixelBytes(of: rendered2)
        XCTAssertEqual(bytes1, bytes2, "Marker rendering must be deterministic across replays")

        // Verify marker dot around (0.30 * 239 = 72, 0.35 * 179 = 63) changed from dark gray (40,40,40)
        let px = Int((0.30 * 239.0).rounded())
        let py = Int((0.35 * 179.0).rounded())
        let offset = (py * 240 + px) * 4
        XCTAssertNotEqual(bytes1[offset], 40)
    }

    // MARK: - Task 3.1: Turbo Colormap LUT & Depth Colorizer

    func testTurboColormapAndDepthColorizerMaskingAndLegend() throws {
        let low = TurboColormapLUT.lookup(-0.5)
        let mid = TurboColormapLUT.lookup(0.5)
        let high = TurboColormapLUT.lookup(1.5)
        let nanColor = TurboColormapLUT.lookup(.nan)

        XCTAssertEqual(low.r, TurboColormapLUT.entries[0].r)
        XCTAssertEqual(high.r, TurboColormapLUT.entries[255].r)
        XCTAssertEqual(nanColor.r, TurboColormapLUT.entries[0].r)
        XCTAssertGreaterThan(mid.g, low.g)

        let w = 120
        let h = 90
        var depthVals = [Float](repeating: 1.5, count: w * h)
        // Top-left pixel invalid (NaN) -> must render black
        depthVals[0] = .nan
        // Top-right pixel non-positive -> must render black
        depthVals[w - 1] = -1.0
        // Bottom-left valid near depth
        depthVals[(h - 1) * w] = 0.5
        // Bottom-right valid far depth
        depthVals[h * w - 1] = 3.5

        let depthMap = DepthMap2D(values: depthVals, width: w, height: h)
        let out = try TurboDepthColorizer.colorize(
            depthMap: depthMap,
            sourceLabel: "DfF",
            markers: [SoMMarker(id: 1, normalizedXY: [0.5, 0.5], patchRadius: 8, dffDepthM: 1.5, lidarDepthM: nil)],
            minMeters: 0.5,
            maxMeters: 3.5,
            legendHeight: 40
        )

        XCTAssertEqual(out.image.width, w)
        XCTAssertEqual(out.image.height, h + 40)
        XCTAssertEqual(out.minMeters, 0.5, accuracy: 1e-5)
        XCTAssertEqual(out.maxMeters, 3.5, accuracy: 1e-5)
        XCTAssertEqual(out.legendRect?.height ?? 0, 40, accuracy: 1e-4)

        let rgba = pixelBytes(of: out.image)
        // Top-left invalid pixel must be masked black (0, 0, 0)
        XCTAssertEqual(rgba[0], 0)
        XCTAssertEqual(rgba[1], 0)
        XCTAssertEqual(rgba[2], 0)

        // Top-right invalid pixel must be masked black
        let topRight = (w - 1) * 4
        XCTAssertEqual(rgba[topRight], 0)
        XCTAssertEqual(rgba[topRight + 1], 0)
        XCTAssertEqual(rgba[topRight + 2], 0)

        // Bottom-left valid pixel must be non-black Turbo color
        let bottomLeft = ((h - 1) * w) * 4
        XCTAssertTrue(rgba[bottomLeft] > 0 || rgba[bottomLeft + 1] > 0 || rgba[bottomLeft + 2] > 0)
    }

    // MARK: - Task 3.2: DepthPromptFormatter (All 5 Conditions + Error Rejection + Composite)

    func testDepthPromptFormatterAllFiveValidPairsAndValidation() throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let rgb = try makeSolidCGImage(width: 120, height: 90, r: 90, g: 110, b: 130)
        let dff = DepthMap2D(values: [Float](repeating: 0.84, count: 120 * 90), width: 120, height: 90)
        let lidar = DepthMap2D(values: [Float](repeating: 1.42, count: 60 * 45), width: 60, height: 45)
        let bundle = SceneBundleV1Input(
            sceneId: "scene_fmt",
            bundleURL: dir,
            referenceRGB: rgb,
            dffDepth: dff,
            lidarDepth: lidar
        )
        let markers = [
            SoMMarker(id: 1, normalizedXY: [0.3, 0.5], patchRadius: 8, dffDepthM: 0.84, lidarDepthM: 1.42),
            SoMMarker(id: 2, normalizedXY: [0.7, 0.5], patchRadius: 8, dffDepthM: 1.95, lidarDepthM: 2.10)
        ]
        let question = "Which object is closer?"

        // 1. rgb_only
        let rgbOnly = try DepthPromptFormatter.format(
            bundle: bundle,
            markers: markers,
            question: question,
            condition: .rgbOnly,
            depthSource: .rgbOnly,
            supportsMultipleImages: true
        )
        XCTAssertEqual(rgbOnly.images.count, 1)
        XCTAssertEqual(rgbOnly.promptText, question)
        XCTAssertNil(rgbOnly.metricSummary)
        XCTAssertFalse(rgbOnly.isCompositeImage)

        // 2 & 3. visual_colormap + dff/lidar (multi-image and single-image composite)
        let visMulti = try DepthPromptFormatter.format(
            bundle: bundle,
            markers: markers,
            question: question,
            condition: .visualColormap,
            depthSource: .dff,
            supportsMultipleImages: true
        )
        XCTAssertEqual(visMulti.images.count, 2)
        XCTAssertFalse(visMulti.isCompositeImage)

        let visComposite = try DepthPromptFormatter.format(
            bundle: bundle,
            markers: markers,
            question: question,
            condition: .visualColormap,
            depthSource: .lidar,
            supportsMultipleImages: false
        )
        XCTAssertEqual(visComposite.images.count, 1)
        XCTAssertTrue(visComposite.isCompositeImage)
        XCTAssertGreaterThan(visComposite.images[0].width, rgb.width)

        // 4 & 5. metric_prompt + dff / lidar
        let metricDff = try DepthPromptFormatter.format(
            bundle: bundle,
            markers: markers,
            question: question,
            condition: .metricPrompt,
            depthSource: .dff,
            supportsMultipleImages: false
        )
        XCTAssertEqual(metricDff.images.count, 1)
        XCTAssertEqual(metricDff.metricSummary, "[1]: 0.84m, [2]: 1.95m")
        XCTAssertTrue(metricDff.promptText.contains("[1]: 0.84m, [2]: 1.95m"))

        let metricLidar = try DepthPromptFormatter.format(
            bundle: bundle,
            markers: markers,
            question: question,
            condition: .metricPrompt,
            depthSource: .lidar,
            supportsMultipleImages: false
        )
        XCTAssertEqual(metricLidar.metricSummary, "[1]: 1.42m, [2]: 2.10m")

        // Invalid (condition, depthSource) combinations must fail before inference
        let invalidPairs: [(DepthCondition, DepthSource)] = [
            (.visualColormap, .rgbOnly),
            (.metricPrompt, .rgbOnly),
            (.rgbOnly, .dff),
            (.rgbOnly, .lidar)
        ]
        for (cond, src) in invalidPairs {
            XCTAssertThrowsError(
                try DepthPromptFormatter.format(
                    bundle: bundle,
                    markers: markers,
                    question: question,
                    condition: cond,
                    depthSource: src,
                    supportsMultipleImages: false
                )
            )
        }

        // Missing depth source file must fail with .missingDepthSource(.dff)
        let missingDffBundle = SceneBundleV1Input(
            sceneId: "scene_no_dff",
            bundleURL: dir,
            referenceRGB: rgb,
            dffDepth: nil,
            lidarDepth: lidar
        )
        XCTAssertThrowsError(
            try DepthPromptFormatter.format(
                bundle: missingDffBundle,
                markers: markers,
                question: question,
                condition: .metricPrompt,
                depthSource: .dff,
                supportsMultipleImages: false
            )
        ) { error in
            XCTAssertEqual(error as? DepthPromptFormatterError, .missingDepthSource(.dff))
        }
    }

    // MARK: - Task 4.1, 4.2, 4.3: VLMResourceCoordinator Lifecycle & Runner Conformance

    func testVLMResourceCoordinatorLowMemoryPreflightAndGuaranteedUnload() async throws {
        let rgb = try makeSolidCGImage(width: 64, height: 64, r: 50, g: 50, b: 50)
        let input = FormattedVQAInput(
            condition: .rgbOnly,
            depthSource: .rgbOnly,
            images: [rgb],
            promptText: "What is [1]?",
            metricSummary: nil,
            isCompositeImage: false,
            depthRangeMeters: nil
        )

        // 1. Preflight rejection under low available memory (400 MB < 1200 MB floor)
        let releaser = MockCaptureReleaser(initiallyReleased: false)
        let lowMemSampler = MockSystemSampler(
            memory: ProcessMemoryReading(physFootprintBytes: 250 * 1024 * 1024, availableMemoryBytes: 400 * 1024 * 1024),
            thermal: .nominal
        )
        let coordinatorLow = VLMResourceCoordinator(
            resourceReleaser: releaser,
            sampler: lowMemSampler,
            minimumAvailableMemoryMB: 1200.0,
            allowZeroAvailableMemoryOnSimulator: false
        )
        let runnerLow = MockVLMRunner(behavior: .succeed("[1] is closer."))
        let lowOutcome = await coordinatorLow.executeStagedRun(runner: runnerLow, input: input)

        XCTAssertTrue(releaser.releaseCalled)
        XCTAssertEqual(lowOutcome.status, .abortedMemory)
        XCTAssertEqual(runnerLow.loadCount, 0, "Model must not load when available memory is below floor")
        XCTAssertEqual(runnerLow.unloadCount, 1)

        // 2. Success path forces unload & cache purge after completion
        let okSampler = MockSystemSampler(
            memory: ProcessMemoryReading(physFootprintBytes: 200 * 1024 * 1024, availableMemoryBytes: 2800 * 1024 * 1024),
            thermal: .fair
        )
        let coordinatorOK = VLMResourceCoordinator(
            resourceReleaser: releaser,
            sampler: okSampler,
            minimumAvailableMemoryMB: 1200.0,
            allowZeroAvailableMemoryOnSimulator: false
        )
        let runnerOK = MockVLMRunner(behavior: .succeed("[1] is 0.84m away."))
        let okOutcome = await coordinatorOK.executeStagedRun(runner: runnerOK, input: input)

        XCTAssertEqual(okOutcome.status, .completed)
        XCTAssertEqual(okOutcome.result?.text, "[1] is 0.84m away.")
        XCTAssertEqual(runnerOK.loadCount, 1)
        XCTAssertEqual(runnerOK.unloadCount, 1)
        XCTAssertFalse(runnerOK.isLoaded)

        // 3. Failure path still guarantees unload & cache purge
        let runnerErr = MockVLMRunner(behavior: .throwError(VLMExecutionError.memoryPressureAborted))
        let errOutcome = await coordinatorOK.executeStagedRun(runner: runnerErr, input: input)
        XCTAssertEqual(errOutcome.status, .abortedMemory)
        XCTAssertEqual(runnerErr.unloadCount, 1)
        XCTAssertFalse(runnerErr.isLoaded)

        // Verify concrete MLX runners expose expected single-image capability & IDs
        let fastRunner = MLXFastVLMRunner(variant: .halfBillion4Bit)
        let smolRunner = MLXSmolVLM2Runner(variant: .fiveHundredMillion4Bit)
        XCTAssertFalse(fastRunner.supportsMultipleImages)
        XCTAssertFalse(smolRunner.supportsMultipleImages)
        XCTAssertEqual(fastRunner.modelId, VLMModelPreset.fastVLM0_5B.huggingFaceId)
        XCTAssertEqual(smolRunner.modelId, VLMModelPreset.smolVLM2_500M.huggingFaceId)
    }

    // MARK: - Task 5.1: HardwareTelemetryMonitor Calculations & Live Readings

    func testHardwareTelemetryMetricCalculationsAndLiveReadings() {
        let startNs: UInt64 = 1_000_000_000
        let firstTokenNs: UInt64 = 1_250_000_000 // 250 ms TTFT
        let endNs: UInt64 = 2_250_000_000        // 1.0 s decode for 20 post-first tokens (21 total)

        let metrics = HardwareTelemetryMonitor.computeLatencyMetrics(
            startNs: startNs,
            firstTokenNs: firstTokenNs,
            endNs: endNs,
            generatedTokens: 21
        )
        XCTAssertEqual(metrics.ttftMs ?? -1, 250.0, accuracy: 1e-4)
        XCTAssertEqual(metrics.decodeTokPerSec ?? -1, 20.0, accuracy: 1e-4)
        XCTAssertEqual(metrics.totalLatencyMs, 1250.0, accuracy: 1e-4)

        // Verify live iOS/Simulator readings populate non-zero phys_footprint & valid thermalState
        let liveMonitor = HardwareTelemetryMonitor()
        liveMonitor.recordEmittedToken()
        liveMonitor.recordEmittedToken()
        let snap = liveMonitor.finish(promptTokens: 32)
        XCTAssertGreaterThan(snap.peakPhysFootprintMB, 0.0)
        XCTAssertNotEqual(snap.thermalStateStart, .unknown)
        XCTAssertEqual(snap.generatedTokens, 2)
    }

    // MARK: - Task 5.2: Atomic ondevice_vlm_runs.json Writer & 5-Condition Suite

    func testAtomicRunLogStorePreservesPriorRunsOnAbortAndExecutesFiveConditions() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let rgb = try makeSolidCGImage(width: 80, height: 60, r: 100, g: 100, b: 100)
        try savePNG(rgb, to: dir.appendingPathComponent("rgb_reference.png"))

        let meta = SceneBundleMetadata(
            schemaVersion: "1.0",
            sceneId: "scene_vqa_5cond",
            createdAtIso8601: "2026-12-04T18:00:00.000Z",
            device: DeviceMetadata(model: "iPhone 13 Pro", machineId: "iPhone14,2", osVersion: "27.2", ramBytes: 6_000_000_000),
            probe: ProbeMetadata(lidarDeviceSupportsLockedFocus: true, lidarLensPositionMoved: true, concurrentDepthActive: true, notes: "test"),
            captureMode: .singleSession,
            handoffDurationMs: nil,
            intrinsics: IntrinsicsPairMetadata(
                rgb: CameraIntrinsicsMetadata(width: 80, height: 60, matrix3x3RowMajor: [80, 0, 40, 0, 80, 30, 0, 0, 1], referenceDimensions: [80, 60]),
                lidar: CameraIntrinsicsMetadata(width: 40, height: 30, matrix3x3RowMajor: [40, 0, 20, 0, 40, 15, 0, 0, 1], referenceDimensions: [40, 30])
            ),
            lockedExposure: LockedExposureMetadata(durationSeconds: 0.016, iso: 100),
            lockedWhiteBalance: LockedWhiteBalanceMetadata(redGain: 1.2, greenGain: 1.0, blueGain: 1.4),
            focalSweep: FocalSweepMetadata(frameCount: 0, diopterRange: [4.0, 0.2], frames: []),
            lidar: LidarMetadata(
                depthFile: "lidar_depth.bin",
                confidenceFile: "lidar_confidence.bin",
                referenceRgbFile: "rgb_reference.png",
                width: 40,
                height: 30,
                depthDtype: "float32_le",
                depthUnit: "meters",
                confidenceDtype: "uint8",
                confidenceValues: [0, 1, 2],
                confidenceSource: .depthDataQualityMapped,
                depthQuality: "high",
                depthAccuracy: "absolute",
                isFiltered: false,
                timestampNs: 1_000
            )
        )
        let metaData = try JSONEncoder().encode(meta)
        try metaData.write(to: dir.appendingPathComponent("metadata.json"), options: .atomic)

        try DffDepthBinary.write(depthMeters: [Float](repeating: 1.15, count: 80 * 60), width: 80, height: 60, to: dir.appendingPathComponent("dff_depth.bin"))
        try DffDepthBinary.write(depthMeters: [Float](repeating: 1.12, count: 40 * 30), width: 40, height: 30, to: dir.appendingPathComponent("lidar_depth.bin"))
        try Data(repeating: 2, count: 40 * 30).write(to: dir.appendingPathComponent("lidar_confidence.bin"), options: .atomic)

        let bundleInput = try SceneBundleV1Reader.load(bundleURL: dir)
        let markers = [
            bundleInput.makeMarker(id: 1, normalizedXY: [0.3, 0.5], patchRadius: 8),
            bundleInput.makeMarker(id: 2, normalizedXY: [0.7, 0.5], patchRadius: 8)
        ]

        let releaser = MockCaptureReleaser(initiallyReleased: true)
        let sampler = MockSystemSampler(
            memory: ProcessMemoryReading(physFootprintBytes: 850 * 1024 * 1024, availableMemoryBytes: 2400 * 1024 * 1024),
            thermal: .nominal
        )
        let coordinator = VLMResourceCoordinator(
            resourceReleaser: releaser,
            sampler: sampler,
            minimumAvailableMemoryMB: 1200.0,
            allowZeroAvailableMemoryOnSimulator: false
        )
        let runner = MockVLMRunner(behavior: .succeed("[1] and [2] are at ~1.1m."))

        for pair in EvaluationConditionPair.allFive {
            let formatted = try DepthPromptFormatter.format(
                bundle: bundleInput,
                markers: markers,
                question: "Which marker is closer?",
                condition: pair.condition,
                depthSource: pair.depthSource,
                supportsMultipleImages: runner.supportsMultipleImages
            )
            let outcome = await coordinator.executeStagedRun(runner: runner, input: formatted)
            let record = OnDeviceVLMRunRecord.make(
                sceneId: bundleInput.sceneId,
                modelId: runner.modelId,
                input: formatted,
                question: "Which marker is closer?",
                outcome: outcome
            )
            try VLMRunLogStore.append(record, to: dir)
        }

        // Now simulate a 6th run that aborts due to low memory and verify first 5 remain intact
        let lowSampler = MockSystemSampler(
            memory: ProcessMemoryReading(physFootprintBytes: 300 * 1024 * 1024, availableMemoryBytes: 200 * 1024 * 1024),
            thermal: .serious
        )
        let lowCoord = VLMResourceCoordinator(
            resourceReleaser: releaser,
            sampler: lowSampler,
            minimumAvailableMemoryMB: 1200.0,
            allowZeroAvailableMemoryOnSimulator: false
        )
        let rgbFmt = try DepthPromptFormatter.format(
            bundle: bundleInput,
            markers: markers,
            question: "Which marker is closer?",
            condition: .rgbOnly,
            depthSource: .rgbOnly,
            supportsMultipleImages: false
        )
        let abortOutcome = await lowCoord.executeStagedRun(runner: runner, input: rgbFmt)
        let abortRec = OnDeviceVLMRunRecord.make(
            sceneId: bundleInput.sceneId,
            modelId: runner.modelId,
            input: rgbFmt,
            question: "Which marker is closer?",
            outcome: abortOutcome
        )
        let finalLog = try VLMRunLogStore.append(abortRec, to: dir)

        XCTAssertEqual(finalLog.runs.count, 6)
        XCTAssertEqual(finalLog.runs.prefix(5).map(\.status), Array(repeating: .completed, count: 5))
        XCTAssertEqual(finalLog.runs[5].status, .abortedMemory)

        let reloadedLog = try XCTUnwrap(VLMRunLogStore.load(from: dir))
        XCTAssertEqual(reloadedLog, finalLog)
    }

    // MARK: - OpenSpec 08: Live Depth Resampling, Preset Resolution, Lineage & VQA Rerun

    func testPreferLiveBundleDepthsOverridesStaleSoMMarkerDepth() throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        try writeTestSceneBundle(to: dir, dffDepthMeters: 0.80, lidarDepthMeters: 0.82)

        let staleMarkers = [
            SoMMarker(id: 1, normalizedXY: [0.5, 0.5], patchRadius: 6, dffDepthM: 0.80, lidarDepthM: 0.82)
        ]

        // Simulate DfF rerun overwriting dff_depth.bin with 2.45m.
        try DffDepthBinary.write(
            depthMeters: [Float](repeating: 2.45, count: 80 * 60),
            width: 80,
            height: 60,
            to: dir.appendingPathComponent("dff_depth.bin")
        )

        let liveBundle = try SceneBundleV1Reader.load(bundleURL: dir)

        let preserved = try DepthPromptFormatter.format(
            bundle: liveBundle,
            markers: staleMarkers,
            question: "How far is [1]?",
            condition: .metricPrompt,
            depthSource: .dff,
            supportsMultipleImages: false,
            preferLiveBundleDepths: false
        )
        XCTAssertEqual(preserved.metricSummary, "[1]: 0.80m")

        let resampled = try DepthPromptFormatter.format(
            bundle: liveBundle,
            markers: staleMarkers,
            question: "How far is [1]?",
            condition: .metricPrompt,
            depthSource: .dff,
            supportsMultipleImages: false,
            preferLiveBundleDepths: true
        )
        XCTAssertEqual(resampled.metricSummary, "[1]: 2.45m")
    }

    func testVLMModelPresetReverseLookupAndRunnerFactory() {
        for preset in VLMModelPreset.allCases {
            XCTAssertEqual(VLMModelPreset.preset(forModelId: preset.huggingFaceId), preset)
            XCTAssertEqual(VLMModelPreset.preset(forModelId: preset.huggingFaceId.lowercased()), preset)
            XCTAssertEqual(VLMModelPreset.preset(forModelId: preset.rawValue), preset)

            let runner = VLMRunnerFactory.makeRunner(forModelId: preset.huggingFaceId)
            XCTAssertEqual(runner.modelId, preset.huggingFaceId)
        }

        XCTAssertNil(VLMModelPreset.preset(forModelId: "custom/FastVLM-test-4bit"))
        let customFast = VLMRunnerFactory.makeRunner(forModelId: "custom/FastVLM-test-4bit")
        XCTAssertEqual(customFast.modelId, "custom/FastVLM-test-4bit")
        XCTAssertTrue(customFast is MLXFastVLMRunner)

        let customSmol = VLMRunnerFactory.makeRunner(forModelId: "custom/SmolVLM2-test-4bit")
        XCTAssertEqual(customSmol.modelId, "custom/SmolVLM2-test-4bit")
        XCTAssertTrue(customSmol is MLXSmolVLM2Runner)
    }

    func testLegacyVLMRunLogDecodingWithoutLineageFields() throws {
        let legacyJSON = """
        {
          "schema_version": "1.0",
          "scene_id": "scene_legacy_01",
          "updated_at_iso8601": "2026-12-05T10:00:00.000Z",
          "runs": [
            {
              "run_id": "legacy-run-123",
              "timestamp_iso8601": "2026-12-05T10:00:00.000Z",
              "scene_id": "scene_legacy_01",
              "model_id": "ekryski/FastVLM-0.5B-4bit",
              "condition": "metric_prompt",
              "depth_source": "dff",
              "question": "Distance to [1]?",
              "formatted_prompt": "Depths (DfF): [1]: 1.20m\\nQuestion: Distance to [1]?",
              "metric_summary": "[1]: 1.20m",
              "is_composite_image": false,
              "status": "completed",
              "error_message": null,
              "response_text": "[1] is about 1.2m away.",
              "ttft_ms": 50.0,
              "decode_tok_per_sec": 25.0,
              "total_latency_ms": 420.0,
              "prompt_tokens": 48,
              "generated_tokens": 10,
              "start_phys_footprint_mb": 200.0,
              "peak_phys_footprint_mb": 900.0,
              "end_phys_footprint_mb": 240.0,
              "start_available_memory_mb": 2600.0,
              "min_available_memory_mb": 1900.0,
              "end_available_memory_mb": 2500.0,
              "thermal_state_start": "nominal",
              "thermal_state_peak": "nominal",
              "thermal_state_end": "nominal",
              "provenance": "device_measured"
            }
          ]
        }
        """
        let decoded = try JSONDecoder().decode(OnDeviceVLMRunLog.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(decoded.runs.count, 1)
        let rec = decoded.runs[0]
        XCTAssertEqual(rec.runId, "legacy-run-123")
        XCTAssertNil(rec.maxTokens)
        XCTAssertNil(rec.parentRunId)
        XCTAssertNil(rec.dffRunTimestampIso8601)
    }

    @MainActor
    func testVQAWorkflowCoordinatorRerunPreservesMemoryHandoffFreshDepthAndRawImmutability() async throws {
        let dir = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        try writeTestSceneBundle(to: dir, dffDepthMeters: 1.95, lidarDepthMeters: 1.92)
        let framesDir = dir.appendingPathComponent("rgb_frames", isDirectory: true)
        try FileManager.default.createDirectory(at: framesDir, withIntermediateDirectories: true)
        let frameRGB = try makeSolidCGImage(width: 80, height: 60, r: 90, g: 90, b: 90)
        try savePNG(frameRGB, to: framesDir.appendingPathComponent("frame_000.png"))

        let rawHashesBefore = try rawBundleHashes(in: dir)

        let lut = CalibrationLUT(
            schemaVersion: "1.0",
            deviceModel: "iPhone 13 Pro",
            machineId: "iPhone14,2",
            cameraPosition: "back_wide",
            focusOperator: "modified_laplacian",
            filterMode: "guided",
            workingResolution: [80, 60],
            modelType: "affine_inv_depth",
            coefficients: .init(a: -15.7034, b: 13.0861, c: 0.0),
            domain: .init(uMin: 0, uMax: 1, minDepthM: 0.25, maxDepthM: 5.0, minDiopter: 0.2, maxDiopter: 4.0),
            breathingPrior: .init(slope: -0.082, intercept: 1.058),
            createdAtIso8601: "2026-12-06T08:00:00.000Z"
        )
        let dffMeta = DffRunMetadata(
            schemaVersion: "1.0",
            sceneId: "scene_vqa_5cond",
            timestampIso8601: "2026-12-06T09:15:00.000Z",
            calibrationSource: "user_override",
            lutFingerprint: lut.fingerprint,
            outputWidth: 80,
            outputHeight: 60,
            workingWidth: 80,
            workingHeight: 60,
            latencyMs: 85.0,
            registrationMs: 12.0,
            metalComputeMs: 70.0,
            medianConfidence: 0.80,
            fallbackFrameCount: 0,
            memorySnapshot: MemorySnapshot(prePipelineBytes: 100, peakDuringDffBytes: 200, postTeardownBytes: 110),
            lidarMetrics: nil
        )
        try DffRunMetadataStore.save(dffMeta, to: dir)

        let staleMarkers = [
            SoMMarker(id: 1, normalizedXY: [0.5, 0.5], patchRadius: 6, dffDepthM: 0.50, lidarDepthM: 1.92)
        ]

        let seedRecord = OnDeviceVLMRunRecord(
            runId: "seed-run-001",
            timestampIso8601: "2026-12-06T07:00:00.000Z",
            sceneId: "scene_vqa_5cond",
            modelId: VLMModelPreset.fastVLM1_5B.huggingFaceId,
            condition: .metricPrompt,
            depthSource: .dff,
            question: "How far is [1]?",
            formattedPrompt: "Depths (DfF): [1]: 0.50m\nQuestion: How far is [1]?",
            metricSummary: "[1]: 0.50m",
            isCompositeImage: false,
            status: .completed,
            errorMessage: nil,
            responseText: "[1] is 0.50m.",
            ttftMs: 40.0,
            decodeTokPerSec: 20.0,
            totalLatencyMs: 300.0,
            promptTokens: 40,
            generatedTokens: 8,
            startPhysFootprintMB: 200.0,
            peakPhysFootprintMB: 850.0,
            endPhysFootprintMB: 220.0,
            startAvailableMemoryMB: 2600.0,
            minAvailableMemoryMB: 2000.0,
            endAvailableMemoryMB: 2500.0,
            thermalStateStart: .nominal,
            thermalStatePeak: .nominal,
            thermalStateEnd: .nominal,
            provenance: "simulator",
            maxTokens: 96,
            parentRunId: nil,
            dffRunTimestampIso8601: nil
        )
        try VLMRunLogStore.append(seedRecord, to: dir)

        let releaser = MockCaptureReleaser(initiallyReleased: false)
        let okSampler = MockSystemSampler(
            memory: ProcessMemoryReading(physFootprintBytes: 200 * 1024 * 1024, availableMemoryBytes: 2800 * 1024 * 1024),
            thermal: .nominal
        )
        let runner = MockVLMRunner(behavior: .succeed("[1] is 1.95m."))
        let coordinator = VQAWorkflowCoordinator(bundleURL: dir, resourceReleaser: releaser)

        coordinator.rerun(
            record: seedRecord,
            markers: staleMarkers,
            runnerOverride: runner,
            sampler: okSampler
        )

        let deadline = Date().addingTimeInterval(5.0)
        while coordinator.isRunning && Date() < deadline {
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        XCTAssertFalse(coordinator.isRunning)
        XCTAssertTrue(releaser.releaseCalled)
        XCTAssertTrue(releaser.areCaptureAndDffBuffersReleased)
        XCTAssertEqual(runner.loadCount, 1)
        XCTAssertEqual(runner.unloadCount, 1)

        let log = try XCTUnwrap(VLMRunLogStore.load(from: dir))
        XCTAssertEqual(log.runs.count, 2)
        let rerun = log.runs[1]
        XCTAssertEqual(rerun.parentRunId, "seed-run-001")
        XCTAssertEqual(rerun.maxTokens, 96)
        XCTAssertEqual(rerun.dffRunTimestampIso8601, "2026-12-06T09:15:00.000Z")
        XCTAssertEqual(rerun.metricSummary, "[1]: 1.95m")
        XCTAssertEqual(rerun.condition, .metricPrompt)
        XCTAssertEqual(rerun.depthSource, .dff)

        let rawHashesAfter = try rawBundleHashes(in: dir)
        XCTAssertEqual(rawHashesAfter, rawHashesBefore)
    }

    private func writeTestSceneBundle(to dir: URL, dffDepthMeters: Float, lidarDepthMeters: Float) throws {
        let rgb = try makeSolidCGImage(width: 80, height: 60, r: 100, g: 100, b: 100)
        try savePNG(rgb, to: dir.appendingPathComponent("rgb_reference.png"))

        let meta = SceneBundleMetadata(
            schemaVersion: "1.0",
            sceneId: "scene_vqa_5cond",
            createdAtIso8601: "2026-12-04T18:00:00.000Z",
            device: DeviceMetadata(model: "iPhone 13 Pro", machineId: "iPhone14,2", osVersion: "27.2", ramBytes: 6_000_000_000),
            probe: ProbeMetadata(lidarDeviceSupportsLockedFocus: true, lidarLensPositionMoved: true, concurrentDepthActive: true, notes: "test"),
            captureMode: .singleSession,
            handoffDurationMs: nil,
            intrinsics: IntrinsicsPairMetadata(
                rgb: CameraIntrinsicsMetadata(width: 80, height: 60, matrix3x3RowMajor: [80, 0, 40, 0, 80, 30, 0, 0, 1], referenceDimensions: [80, 60]),
                lidar: CameraIntrinsicsMetadata(width: 40, height: 30, matrix3x3RowMajor: [40, 0, 20, 0, 40, 15, 0, 0, 1], referenceDimensions: [40, 30])
            ),
            lockedExposure: LockedExposureMetadata(durationSeconds: 0.016, iso: 100),
            lockedWhiteBalance: LockedWhiteBalanceMetadata(redGain: 1.2, greenGain: 1.0, blueGain: 1.4),
            focalSweep: FocalSweepMetadata(frameCount: 0, diopterRange: [4.0, 0.2], frames: []),
            lidar: LidarMetadata(
                depthFile: "lidar_depth.bin",
                confidenceFile: "lidar_confidence.bin",
                referenceRgbFile: "rgb_reference.png",
                width: 40,
                height: 30,
                depthDtype: "float32_le",
                depthUnit: "meters",
                confidenceDtype: "uint8",
                confidenceValues: [0, 1, 2],
                confidenceSource: .depthDataQualityMapped,
                depthQuality: "high",
                depthAccuracy: "absolute",
                isFiltered: false,
                timestampNs: 1_000
            )
        )
        let metaData = try JSONEncoder().encode(meta)
        try metaData.write(to: dir.appendingPathComponent("metadata.json"), options: .atomic)
        try DffDepthBinary.write(depthMeters: [Float](repeating: dffDepthMeters, count: 80 * 60), width: 80, height: 60, to: dir.appendingPathComponent("dff_depth.bin"))
        try DffDepthBinary.write(depthMeters: [Float](repeating: lidarDepthMeters, count: 40 * 30), width: 40, height: 30, to: dir.appendingPathComponent("lidar_depth.bin"))
        try Data([UInt8](repeating: 2, count: 40 * 30)).write(to: dir.appendingPathComponent("lidar_confidence.bin"), options: .atomic)
    }

    private func rawBundleHashes(in bundleURL: URL) throws -> [String: String] {
        let fm = FileManager.default
        var hashes: [String: String] = [:]
        for rel in ["metadata.json", "rgb_reference.png", "lidar_depth.bin", "lidar_confidence.bin"] {
            let fileURL = bundleURL.appendingPathComponent(rel)
            if fm.fileExists(atPath: fileURL.path) {
                let data = try Data(contentsOf: fileURL)
                hashes[rel] = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
            }
        }
        let framesDir = bundleURL.appendingPathComponent("rgb_frames", isDirectory: true)
        if fm.fileExists(atPath: framesDir.path) {
            let items = try fm.contentsOfDirectory(at: framesDir, includingPropertiesForKeys: nil)
                .sorted { $0.lastPathComponent < $1.lastPathComponent }
            for item in items {
                let data = try Data(contentsOf: item)
                hashes["rgb_frames/\(item.lastPathComponent)"] = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
            }
        }
        return hashes
    }

#if ONDEVICE_VLM_SMOKE
    func testFastVLMDeviceRunsAllFiveConditions() async throws {
        let bundleURL = try makeDeviceSmokeBundle()
        defer { try? FileManager.default.removeItem(at: bundleURL) }
        let bundle = try SceneBundleV1Reader.load(bundleURL: bundleURL)
        let marker = bundle.makeMarker(
            id: 1,
            normalizedXY: [0.5, 0.5],
            patchRadius: 16
        )
        try SoMAnnotationStore.save(
            SoMAnnotationSet(
                sceneId: bundle.sceneId,
                referenceWidth: bundle.referenceWidth,
                referenceHeight: bundle.referenceHeight,
                defaultPatchRadius: 16,
                markers: [marker]
            ),
            to: bundleURL
        )

        let runner = MLXFastVLMRunner(variant: .halfBillion4Bit)
        let coordinator = VLMResourceCoordinator(
            resourceReleaser: MockCaptureReleaser(initiallyReleased: true),
            minimumAvailableMemoryMB: VLMModelPreset.fastVLM0_5B.minimumAvailableMemoryMB,
            allowZeroAvailableMemoryOnSimulator: false
        )
        let question = "Describe the scene and estimate the distance to [1]."

        for pair in EvaluationConditionPair.allFive {
            let formatted = try DepthPromptFormatter.format(
                bundle: bundle,
                markers: [marker],
                question: question,
                condition: pair.condition,
                depthSource: pair.depthSource,
                supportsMultipleImages: runner.supportsMultipleImages,
                maxLongEdge: 512
            )
            let outcome = await coordinator.executeStagedRun(
                runner: runner,
                input: formatted,
                config: VLMGenerationConfig(maxTokens: 32, temperature: 0),
                requiredHeadroomMB: VLMModelPreset.fastVLM0_5B.minimumAvailableMemoryMB
            )
            guard outcome.status == .completed, let result = outcome.result else {
                XCTFail("FastVLM failed for \(pair.label): \(outcome.errorMessage ?? "no result")")
                return
            }
            XCTAssertFalse(result.text.isEmpty, "FastVLM returned empty output for \(pair.label)")
            XCTAssertLessThanOrEqual(
                outcome.telemetry.peakPhysFootprintMB,
                3500,
                "FastVLM exceeded the iPhone 13 Pro memory budget for \(pair.label)"
            )

            let record = OnDeviceVLMRunRecord.make(
                sceneId: bundle.sceneId,
                modelId: runner.modelId,
                input: formatted,
                question: question,
                outcome: outcome
            )
            try VLMRunLogStore.append(record, to: bundleURL)
        }

        let runLog = try XCTUnwrap(VLMRunLogStore.load(from: bundleURL))
        XCTAssertEqual(runLog.runs.count, EvaluationConditionPair.allFive.count)
        XCTAssertTrue(runLog.runs.allSatisfy { $0.status == .completed && !$0.responseText.isEmpty })
    }

    func testSmolVLM2DeviceSmokeRun() async throws {
        let bundleURL = try makeDeviceSmokeBundle()
        defer { try? FileManager.default.removeItem(at: bundleURL) }
        let bundle = try SceneBundleV1Reader.load(bundleURL: bundleURL)
        let marker = bundle.makeMarker(
            id: 1,
            normalizedXY: [0.5, 0.5],
            patchRadius: 16
        )
        let pair = EvaluationConditionPair.allFive[0]
        let runner = MLXSmolVLM2Runner(variant: .fiveHundredMillion4Bit)
        let formatted = try DepthPromptFormatter.format(
            bundle: bundle,
            markers: [marker],
            question: "Describe the scene.",
            condition: pair.condition,
            depthSource: pair.depthSource,
            supportsMultipleImages: runner.supportsMultipleImages,
            maxLongEdge: 512
        )
        let coordinator = VLMResourceCoordinator(
            resourceReleaser: MockCaptureReleaser(initiallyReleased: true),
            minimumAvailableMemoryMB: VLMModelPreset.smolVLM2_500M.minimumAvailableMemoryMB,
            allowZeroAvailableMemoryOnSimulator: false
        )
        let outcome = await coordinator.executeStagedRun(
            runner: runner,
            input: formatted,
            config: VLMGenerationConfig(maxTokens: 32, temperature: 0),
            requiredHeadroomMB: VLMModelPreset.smolVLM2_500M.minimumAvailableMemoryMB
        )

        XCTAssertEqual(outcome.status, .completed, outcome.errorMessage ?? "SmolVLM2 did not complete")
        XCTAssertFalse(outcome.result?.text.isEmpty ?? true)
        XCTAssertFalse(runner.isLoaded, "SmolVLM2 weights must be released after inference")
    }

    func testSmolVLM2DeviceRunsAllFiveConditionsAndWritesTelemetry() async throws {
        let bundleURL = try makeDeviceSmokeBundle()
        defer { try? FileManager.default.removeItem(at: bundleURL) }
        let bundle = try SceneBundleV1Reader.load(bundleURL: bundleURL)
        let marker = bundle.makeMarker(
            id: 1,
            normalizedXY: [0.5, 0.5],
            patchRadius: 16
        )
        try SoMAnnotationStore.save(
            SoMAnnotationSet(
                sceneId: bundle.sceneId,
                referenceWidth: bundle.referenceWidth,
                referenceHeight: bundle.referenceHeight,
                defaultPatchRadius: 16,
                markers: [marker]
            ),
            to: bundleURL
        )

        let runner = MLXSmolVLM2Runner(variant: .fiveHundredMillion4Bit)
        let coordinator = VLMResourceCoordinator(
            resourceReleaser: MockCaptureReleaser(initiallyReleased: true),
            minimumAvailableMemoryMB: VLMModelPreset.smolVLM2_500M.minimumAvailableMemoryMB,
            allowZeroAvailableMemoryOnSimulator: false
        )
        let question = "Describe the scene and estimate the distance to [1]."

        for pair in EvaluationConditionPair.allFive {
            let formatted = try DepthPromptFormatter.format(
                bundle: bundle,
                markers: [marker],
                question: question,
                condition: pair.condition,
                depthSource: pair.depthSource,
                supportsMultipleImages: runner.supportsMultipleImages,
                maxLongEdge: 512
            )
            let outcome = await coordinator.executeStagedRun(
                runner: runner,
                input: formatted,
                config: VLMGenerationConfig(maxTokens: 32, temperature: 0),
                requiredHeadroomMB: VLMModelPreset.smolVLM2_500M.minimumAvailableMemoryMB
            )
            guard outcome.status == .completed, let result = outcome.result else {
                XCTFail("SmolVLM2 failed for \(pair.label): \(outcome.errorMessage ?? "no result")")
                return
            }
            XCTAssertFalse(result.text.isEmpty, "SmolVLM2 returned empty output for \(pair.label)")
            XCTAssertLessThanOrEqual(
                outcome.telemetry.peakPhysFootprintMB,
                3500,
                "SmolVLM2 exceeded the iPhone 13 Pro memory budget for \(pair.label)"
            )

            let record = OnDeviceVLMRunRecord.make(
                sceneId: bundle.sceneId,
                modelId: runner.modelId,
                input: formatted,
                question: question,
                outcome: outcome
            )
            try VLMRunLogStore.append(record, to: bundleURL)
        }

        let runLog = try XCTUnwrap(VLMRunLogStore.load(from: bundleURL))
        XCTAssertEqual(runLog.runs.count, EvaluationConditionPair.allFive.count)
        XCTAssertEqual(
            runLog.runs.map(\.condition),
            EvaluationConditionPair.allFive.map(\.condition)
        )
        XCTAssertEqual(
            runLog.runs.map(\.depthSource),
            EvaluationConditionPair.allFive.map(\.depthSource)
        )
        XCTAssertTrue(runLog.runs.allSatisfy {
            $0.status == .completed
                && !$0.responseText.isEmpty
                && ($0.ttftMs ?? 0) > 0
                && $0.decodeTokPerSec != nil
                && $0.totalLatencyMs > 0
                && $0.startPhysFootprintMB > 0
                && $0.peakPhysFootprintMB > 0
                && $0.endPhysFootprintMB > 0
                && $0.startAvailableMemoryMB > 0
                && $0.minAvailableMemoryMB > 0
                && $0.endAvailableMemoryMB > 0
                && $0.thermalStateStart != .unknown
                && $0.thermalStatePeak != .unknown
                && $0.thermalStateEnd != .unknown
        })
    }

    private func makeDeviceSmokeBundle() throws -> URL {
        let fileManager = FileManager.default
        let documents = try XCTUnwrap(
            fileManager.urls(for: .documentDirectory, in: .userDomainMask).first
        )
        let candidates = try fileManager.contentsOfDirectory(
            at: documents,
            includingPropertiesForKeys: nil
        )
        let requiredFiles = ["rgb_reference.png", "metadata.json", "dff_depth.bin", "lidar_depth.bin"]
        let source = try XCTUnwrap(
            candidates.sorted { $0.lastPathComponent > $1.lastPathComponent }.first { candidate in
                requiredFiles.allSatisfy { filename in
                    fileManager.fileExists(atPath: candidate.appendingPathComponent(filename).path)
                }
            },
            "No complete Scene Bundle was found in the app Documents directory"
        )
        let tempBundle = fileManager.temporaryDirectory
            .appendingPathComponent("ff_vlm_device_smoke_\(UUID().uuidString)", isDirectory: true)
        try fileManager.createDirectory(at: tempBundle, withIntermediateDirectories: true)

        for filename in requiredFiles + ["lidar_confidence.bin"] {
            let sourceFile = source.appendingPathComponent(filename)
            if fileManager.fileExists(atPath: sourceFile.path) {
                try fileManager.copyItem(
                    at: sourceFile,
                    to: tempBundle.appendingPathComponent(filename)
                )
            }
        }
        return tempBundle
    }
#endif

    // MARK: - Batch VQA & Auto-SoM Tests

    func testSoMAutoMarkerGeneratorCreatesDistinctMarkersAndPreservesExisting() throws {
        let dirNoSoM = makeTempDirectory()
        let dirExistingSoM = makeTempDirectory()
        defer {
            try? FileManager.default.removeItem(at: dirNoSoM)
            try? FileManager.default.removeItem(at: dirExistingSoM)
        }

        try writeTestSceneBundle(to: dirNoSoM, dffDepthMeters: 1.80, lidarDepthMeters: 1.50)
        // Overwrite lidar_depth.bin with a horizontal depth ramp so auto-markers pick distinct depths.
        var ramp = [Float](repeating: 1.0, count: 40 * 30)
        for y in 0..<30 {
            for x in 0..<40 {
                ramp[y * 40 + x] = 0.60 + Float(x) * 0.06
            }
        }
        let rampData = ramp.withUnsafeBufferPointer { Data(buffer: $0) }
        try rampData.write(to: dirNoSoM.appendingPathComponent("lidar_depth.bin"), options: .atomic)

        let bundleInput = try SceneBundleV1Reader.load(bundleURL: dirNoSoM)
        let (generated, didAutoGen) = try SoMAutoMarkerGenerator.loadOrCreateMarkers(for: bundleInput, defaultPatchRadius: 4)
        XCTAssertTrue(didAutoGen)
        XCTAssertEqual(generated.count, 3)
        XCTAssertEqual(generated.map(\.id), [1, 2, 3])
        XCTAssertTrue(generated.allSatisfy { $0.lidarDepthM != nil && $0.dffDepthM != nil })

        let savedOnDisk = try SoMAnnotationStore.load(from: dirNoSoM)
        XCTAssertEqual(savedOnDisk?.markers.count, 3)

        // Calling again preserves existing som_markers.json without regenerating.
        let (reloaded, didAutoGenAgain) = try SoMAutoMarkerGenerator.loadOrCreateMarkers(for: bundleInput, defaultPatchRadius: 4)
        XCTAssertFalse(didAutoGenAgain)
        XCTAssertEqual(reloaded, generated)

        // Existing custom 2-marker set must also be preserved.
        try writeTestSceneBundle(to: dirExistingSoM, dffDepthMeters: 1.40, lidarDepthMeters: 1.45)
        let customMarkers = [
            SoMMarker(id: 1, normalizedXY: [0.25, 0.25], patchRadius: 4, dffDepthM: 1.40, lidarDepthM: 1.45),
            SoMMarker(id: 2, normalizedXY: [0.75, 0.75], patchRadius: 4, dffDepthM: 1.40, lidarDepthM: 1.45),
        ]
        try SoMAnnotationStore.save(
            SoMAnnotationSet(
                sceneId: "scene_vqa_5cond",
                referenceWidth: 80,
                referenceHeight: 60,
                defaultPatchRadius: 4,
                markers: customMarkers
            ),
            to: dirExistingSoM
        )
        let existingInput = try SceneBundleV1Reader.load(bundleURL: dirExistingSoM)
        let (preserved, didAutoGenExisting) = try SoMAutoMarkerGenerator.loadOrCreateMarkers(for: existingInput, defaultPatchRadius: 4)
        XCTAssertFalse(didAutoGenExisting)
        XCTAssertEqual(preserved, customMarkers)
    }

    @MainActor
    func testBatchVQAExecutorRunsRemainingAblationsSkipsCompletedAndIsolatesErrors() async throws {
        let root = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }

        let dir1 = root.appendingPathComponent("scene_batch_01", isDirectory: true)
        let dir2 = root.appendingPathComponent("scene_batch_02_nolidar", isDirectory: true)
        let dir3 = root.appendingPathComponent("scene_batch_03_2markers", isDirectory: true)
        try FileManager.default.createDirectory(at: dir1, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: dir2, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: dir3, withIntermediateDirectories: true)

        try writeTestSceneBundle(to: dir1, dffDepthMeters: 1.5, lidarDepthMeters: 1.48)
        try writeTestSceneBundle(to: dir2, dffDepthMeters: 2.1, lidarDepthMeters: 2.05)
        try FileManager.default.removeItem(at: dir2.appendingPathComponent("lidar_depth.bin"))
        try writeTestSceneBundle(to: dir3, dffDepthMeters: 1.1, lidarDepthMeters: 1.12)

        // Pre-seed 2 completed runs on dir1 (for MockVLMRunner.modelId) so batch skips them.
        let mockModelId = "mock/fastvlm-0.5b-4bit"
        let seedQuestions = CanonicalVQAQuestionSuite.questions(for: [
            SoMMarker(id: 1, normalizedXY: [0.2, 0.2], patchRadius: 16, dffDepthM: 1.5, lidarDepthM: 1.48),
            SoMMarker(id: 2, normalizedXY: [0.5, 0.5], patchRadius: 16, dffDepthM: 1.5, lidarDepthM: 1.48),
            SoMMarker(id: 3, normalizedXY: [0.8, 0.8], patchRadius: 16, dffDepthM: 1.5, lidarDepthM: 1.48),
        ])
        let seedInput1 = FormattedVQAInput(
            condition: .rgbOnly,
            depthSource: .rgbOnly,
            images: [try makeSolidCGImage(width: 10, height: 10, r: 0, g: 0, b: 0)],
            promptText: seedQuestions[0],
            metricSummary: nil,
            isCompositeImage: false,
            depthRangeMeters: nil
        )
        let seedInput2 = FormattedVQAInput(
            condition: .metricPrompt,
            depthSource: .dff,
            images: [try makeSolidCGImage(width: 10, height: 10, r: 0, g: 0, b: 0)],
            promptText: seedQuestions[1],
            metricSummary: "[1]: 1.50m",
            isCompositeImage: false,
            depthRangeMeters: nil
        )
        let okSampler = MockSystemSampler(
            memory: ProcessMemoryReading(physFootprintBytes: 200 * 1024 * 1024, availableMemoryBytes: 2800 * 1024 * 1024),
            thermal: .nominal
        )
        let seedOutcome = VLMStagedRunOutcome(
            result: VLMGenerationResult(
                text: "{\"answer\": 1.5}",
                promptTokens: 32,
                generatedTokens: 6,
                ttftMs: 25,
                decodeTokPerSec: 30,
                totalLatencyMs: 200,
                peakPhysFootprintMB: 500,
                minAvailableMemoryMB: 2400,
                endPhysFootprintMB: 210,
                endAvailableMemoryMB: 2700,
                thermalStateStart: .nominal,
                thermalStatePeak: .nominal,
                thermalStateEnd: .nominal
            ),
            telemetry: okSampler.sampleMemory() == okSampler.sampleMemory() ? HardwareTelemetryMonitor(sampler: okSampler).finish() : HardwareTelemetryMonitor(sampler: okSampler).finish(),
            status: .completed,
            errorMessage: nil
        )
        try VLMRunLogStore.append(
            OnDeviceVLMRunRecord.make(
                sceneId: "scene_vqa_5cond",
                modelId: mockModelId,
                input: seedInput1,
                question: seedQuestions[0],
                outcome: seedOutcome
            ),
            to: dir1
        )
        try VLMRunLogStore.append(
            OnDeviceVLMRunRecord.make(
                sceneId: "scene_vqa_5cond",
                modelId: mockModelId,
                input: seedInput2,
                question: seedQuestions[1],
                outcome: seedOutcome
            ),
            to: dir1
        )

        // Pre-seed 2 custom markers on dir3 (so 3 questions * 5 ablations = 15 runs).
        try SoMAnnotationStore.save(
            SoMAnnotationSet(
                sceneId: "scene_vqa_5cond",
                referenceWidth: 80,
                referenceHeight: 60,
                defaultPatchRadius: 4,
                markers: [
                    SoMMarker(id: 1, normalizedXY: [0.3, 0.3], patchRadius: 4, dffDepthM: 1.1, lidarDepthM: 1.12),
                    SoMMarker(id: 2, normalizedXY: [0.7, 0.7], patchRadius: 4, dffDepthM: 1.1, lidarDepthM: 1.12),
                ]
            ),
            to: dir3
        )

        let bundles = [
            SavedSceneBundle(id: "scene_batch_01", url: dir1, createdAt: Date(), captureMode: .singleSession, frameCount: 0),
            SavedSceneBundle(id: "scene_batch_02_nolidar", url: dir2, createdAt: Date(), captureMode: .singleSession, frameCount: 0),
            SavedSceneBundle(id: "scene_batch_03_2markers", url: dir3, createdAt: Date(), captureMode: .singleSession, frameCount: 0),
        ]
        let releaser = MockCaptureReleaser(initiallyReleased: false)
        var progressHistory: [BatchVQAProgress] = []

        let summary = await BatchVQAExecutor.runBatch(
            bundles: bundles,
            preset: .primary,
            pairs: EvaluationConditionPair.allFive,
            resourceReleaser: releaser,
            runnerFactory: { _ in MockVLMRunner(behavior: .succeed("{\"answer\": 1}")) },
            sampler: okSampler,
            isCancelled: { false },
            onProgress: { progressHistory.append($0) }
        )

        XCTAssertTrue(releaser.releaseCalled)
        XCTAssertFalse(summary.wasCancelled)
        XCTAssertFalse(summary.abortedForMemory)
        XCTAssertEqual(summary.outcomes.count, 3)

        // Bundle 1: 4 questions * 5 pairs = 20 tasks -> 2 skipped, 18 newly completed
        XCTAssertEqual(summary.outcomes[0].completedRuns, 18)
        XCTAssertEqual(summary.outcomes[0].skippedRuns, 2)
        XCTAssertEqual(summary.outcomes[0].failedRuns, 0)
        XCTAssertTrue(summary.outcomes[0].autoGeneratedSoM)

        // Bundle 2 (no lidar_depth.bin): 4 questions * 3 non-lidar pairs = 12 completed, 8 lidar pairs failed gracefully
        XCTAssertEqual(summary.outcomes[1].completedRuns, 12)
        XCTAssertEqual(summary.outcomes[1].failedRuns, 8)
        XCTAssertNotNil(summary.outcomes[1].errorMessage)

        // Bundle 3 (2 existing markers): 3 questions * 5 pairs = 15 completed
        XCTAssertEqual(summary.outcomes[2].completedRuns, 15)
        XCTAssertEqual(summary.outcomes[2].failedRuns, 0)
        XCTAssertFalse(summary.outcomes[2].autoGeneratedSoM)

        XCTAssertEqual(summary.totalRunsCompleted, 45)
        XCTAssertEqual(summary.totalRunsSkipped, 2)
        XCTAssertEqual(summary.totalRunsFailed, 8)
        XCTAssertEqual(progressHistory.last?.completedScenes, 3)
        XCTAssertEqual(progressHistory.last?.totalScenes, 3)
    }

    @MainActor
    func testBatchVQAExecutorCancellationStopsAfterCurrentRun() async throws {
        let root = makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }

        let dir1 = root.appendingPathComponent("scene_cancel_01", isDirectory: true)
        let dir2 = root.appendingPathComponent("scene_cancel_02", isDirectory: true)
        try FileManager.default.createDirectory(at: dir1, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: dir2, withIntermediateDirectories: true)
        try writeTestSceneBundle(to: dir1, dffDepthMeters: 1.5, lidarDepthMeters: 1.48)
        try writeTestSceneBundle(to: dir2, dffDepthMeters: 1.8, lidarDepthMeters: 1.75)

        let bundles = [
            SavedSceneBundle(id: "scene_cancel_01", url: dir1, createdAt: Date(), captureMode: .singleSession, frameCount: 0),
            SavedSceneBundle(id: "scene_cancel_02", url: dir2, createdAt: Date(), captureMode: .singleSession, frameCount: 0),
        ]
        let releaser = MockCaptureReleaser(initiallyReleased: true)
        let okSampler = MockSystemSampler(
            memory: ProcessMemoryReading(physFootprintBytes: 200 * 1024 * 1024, availableMemoryBytes: 2800 * 1024 * 1024),
            thermal: .nominal
        )
        var shouldCancel = false

        let summary = await BatchVQAExecutor.runBatch(
            bundles: bundles,
            preset: .primary,
            pairs: EvaluationConditionPair.allFive,
            resourceReleaser: releaser,
            runnerFactory: { _ in MockVLMRunner(behavior: .succeed("{\"answer\": 1}")) },
            sampler: okSampler,
            isCancelled: { shouldCancel },
            onProgress: { progress in
                if progress.completedRuns >= 1 {
                    shouldCancel = true
                }
            }
        )

        XCTAssertTrue(summary.wasCancelled)
        XCTAssertEqual(summary.outcomes.count, 1)
        let log1 = try VLMRunLogStore.load(from: dir1)
        XCTAssertEqual(log1?.runs.count, 1)
        XCTAssertNil(try VLMRunLogStore.load(from: dir2))
    }

    // MARK: - Helpers

    private func makeTempDirectory() -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("ff_vlm_test_\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func makeSolidCGImage(width: Int, height: Int, r: UInt8, g: UInt8, b: UInt8) throws -> CGImage {
        var rgba = [UInt8](repeating: 255, count: width * height * 4)
        for i in 0..<(width * height) {
            rgba[i * 4 + 0] = r
            rgba[i * 4 + 1] = g
            rgba[i * 4 + 2] = b
            rgba[i * 4 + 3] = 255
        }
        let cs = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue
        let cg: CGImage? = rgba.withUnsafeMutableBytes { raw in
            CGContext(
                data: raw.baseAddress,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: width * 4,
                space: cs,
                bitmapInfo: bitmapInfo
            )?.makeImage()
        }
        return try XCTUnwrap(cg)
    }

    private func savePNG(_ image: CGImage, to url: URL) throws {
        let data = try XCTUnwrap(UIImage(cgImage: image).pngData())
        try data.write(to: url, options: .atomic)
    }

    private func pixelBytes(of image: CGImage) -> [UInt8] {
        let w = image.width
        let h = image.height
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        let cs = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue
        rgba.withUnsafeMutableBytes { raw in
            if let ctx = CGContext(
                data: raw.baseAddress,
                width: w,
                height: h,
                bitsPerComponent: 8,
                bytesPerRow: w * 4,
                space: cs,
                bitmapInfo: bitmapInfo
            ) {
                ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            }
        }
        return rgba
    }
}

// MARK: - Test Doubles

private final class MockCaptureReleaser: CaptureBufferReleasing, @unchecked Sendable {
    private var released: Bool
    private(set) var releaseCalled = false

    init(initiallyReleased: Bool) {
        self.released = initiallyReleased
    }

    @MainActor var areCaptureAndDffBuffersReleased: Bool {
        released
    }

    @MainActor func releaseResourcesForVLM() async {
        releaseCalled = true
        released = true
    }
}

private struct MockSystemSampler: SystemResourceSampling {
    let memory: ProcessMemoryReading
    let thermal: ThermalLevel

    func sampleMemory() -> ProcessMemoryReading { memory }
    func sampleThermalState() -> ThermalLevel { thermal }
}

private final class MockVLMRunner: OnDeviceVLMRunner, @unchecked Sendable {
    enum Behavior: Sendable {
        case succeed(String)
        case throwError(Error)
    }

    let modelId = "mock/fastvlm-0.5b-4bit"
    let supportsMultipleImages = false
    private(set) var isLoaded = false
    private(set) var loadCount = 0
    private(set) var unloadCount = 0
    private let behavior: Behavior

    init(behavior: Behavior) {
        self.behavior = behavior
    }

    func loadModel(progressHandler: (@Sendable (Double) -> Void)?) async throws {
        loadCount += 1
        isLoaded = true
        progressHandler?(1.0)
    }

    func generate(
        input: FormattedVQAInput,
        config: VLMGenerationConfig,
        onFirstToken: (@Sendable () -> Void)?,
        onTokenChunk: (@Sendable (String) -> Void)?
    ) async throws -> VLMGenerationResult {
        guard isLoaded else { throw VLMExecutionError.modelNotLoaded }
        switch behavior {
        case .succeed(let text):
            onFirstToken?()
            onTokenChunk?(text)
            return VLMGenerationResult(
                text: text,
                promptTokens: 64,
                generatedTokens: 12,
                ttftMs: 45.0,
                decodeTokPerSec: 28.0,
                totalLatencyMs: 440.0,
                peakPhysFootprintMB: 910.0,
                minAvailableMemoryMB: 2100.0,
                endPhysFootprintMB: 300.0,
                endAvailableMemoryMB: 2500.0,
                thermalStateStart: .nominal,
                thermalStatePeak: .fair,
                thermalStateEnd: .nominal
            )
        case .throwError(let err):
            throw err
        }
    }

    func unloadAndPurgeCaches() async {
        unloadCount += 1
        isLoaded = false
    }
}
