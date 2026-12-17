import CoreVideo
import CryptoKit
import Foundation
import Metal
import simd
import XCTest
@testable import FocusFusionCapture

final class DffPipelineTests: XCTestCase {
    // MARK: - Task 3.1: calibration_lut.json Decoder & dff_depth.bin Writer/Validator

    func testCalibrationLUTDecoderAndPythonParity() throws {
        let json = """
        {
          "schema_version": "1.0",
          "device_model": "iPhone 13 Pro",
          "machine_id": "iPhone14,2",
          "camera_position": "back_wide",
          "focus_operator": "modified_laplacian",
          "filter_mode": "guided",
          "working_resolution": [640, 480],
          "model_type": "affine_inv_depth",
          "coefficients": { "a": -15.7034, "b": 13.0861, "c": 0.0 },
          "domain": {
            "u_min": 0.0,
            "u_max": 1.0,
            "min_depth_m": 0.25,
            "max_depth_m": 5.0,
            "min_diopter": 0.2,
            "max_diopter": 4.0
          },
          "breathing_prior": { "slope": -0.082, "intercept": 1.058 }
        }
        """
        let lut = try CalibrationLUT.decode(from: Data(json.utf8))
        XCTAssertEqual(lut.workingWidth, 640)
        XCTAssertEqual(lut.workingHeight, 480)

        // Exact values matching Python CalibrationLUT.evaluate:
        // d(u) = 1 / clip(-15.7034 * clip(u, 0, 1) + 13.0861, 0.2, 4.0)
        let testCases: [(Float, Double)] = [
            (0.00, 1.0 / 4.0),
            (0.65, 1.0 / (-15.7034 * 0.65 + 13.0861)),
            (0.75, 1.0 / (-15.7034 * 0.75 + 13.0861)),
            (0.80, 1.0 / (-15.7034 * 0.80 + 13.0861)),
            (0.95, 1.0 / 0.2),
            (1.20, 1.0 / 0.2),
        ]
        for (u, expectedMeters) in testCases {
            let swiftVal = Double(lut.evaluate(lensPosition: u))
            XCTAssertEqual(swiftVal, expectedMeters, accuracy: 1e-4, "Mismatch at u=\(u)")
        }
    }

    func testDffDepthBinaryRoundTripAndValidation() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("dff_bin_\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: tmp) }

        let depths: [Float] = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
        try DffDepthBinary.write(depthMeters: depths, width: 3, height: 2, to: tmp)

        let stats = try DffDepthBinary.validate(url: tmp, expectedWidth: 3, expectedHeight: 2)
        XCTAssertEqual(stats.width, 3)
        XCTAssertEqual(stats.height, 2)
        XCTAssertEqual(stats.byteCount, 24)
        XCTAssertEqual(stats.minDepthM, 0.5, accuracy: 1e-6)
        XCTAssertEqual(stats.maxDepthM, 3.0, accuracy: 1e-6)

        let reloaded = try DffDepthBinary.read(from: tmp, width: 3, height: 2)
        for (a, b) in zip(depths, reloaded) {
            XCTAssertEqual(a, b, accuracy: 1e-6)
        }
    }

    // MARK: - Task 3.2: Accelerate vImage Downsampling & Registration

    func testAccelerateVImageDownsampleAndBT709Luma() throws {
        let pb = try makePatternBGRAPixelBuffer(width: 64, height: 48, shiftX: 0, shiftY: 0, lowTexture: false)
        let luma = try FocalStackRegistration.downsampleBGRAPixelBufferToLuma(pb, targetWidth: 32, targetHeight: 24)
        XCTAssertEqual(luma.count, 32 * 24)
        XCTAssertTrue(luma.allSatisfy { $0.isFinite && $0 >= 0 && $0 <= 1.0 })

        // Verify vImageAffineWarp_PlanarF matches CPU reference warp
        let warp: (Float, Float, Float, Float, Float, Float) = (1.03, 0.02, -2.5, -0.02, 1.03, 1.8)
        let cpu = FocalStackRegistration.warpLumaCPU(luma, warp: warp, width: 32, height: 24)
        let acc = FocalStackRegistration.warpLumaAccelerate(luma, warp: warp, width: 32, height: 24)
        var maxInteriorDiff: Float = 0
        for y in 4..<20 {
            for x in 4..<28 {
                maxInteriorDiff = max(maxInteriorDiff, abs(cpu[y * 32 + x] - acc[y * 32 + x]))
            }
        }
        XCTAssertLessThan(maxInteriorDiff, 0.05)
    }

    func testFocalStackRegistrationShiftAndLowTextureFallback() throws {
        let w = 160
        let h = 120
        let refPB = try makePatternBGRAPixelBuffer(width: w, height: h, shiftX: 0, shiftY: 0, lowTexture: false)
        let shiftedPB = try makePatternBGRAPixelBuffer(width: w, height: h, shiftX: 4, shiftY: -3, lowTexture: false)
        let blankPB = try makePatternBGRAPixelBuffer(width: w, height: h, shiftX: 0, shiftY: 0, lowTexture: true)

        let refLuma = try FocalStackRegistration.downsampleBGRAPixelBufferToLuma(refPB, targetWidth: w, targetHeight: h)
        let shiftedLuma = try FocalStackRegistration.downsampleBGRAPixelBufferToLuma(shiftedPB, targetWidth: w, targetHeight: h)
        let blankLuma = try FocalStackRegistration.downsampleBGRAPixelBufferToLuma(blankPB, targetWidth: w, targetHeight: h)

        let stack = try FocalStackRegistration.estimateStackWarps(
            referenceLuma: refLuma,
            frameLumas: [shiftedLuma, blankLuma],
            lensPositions: [0.75, 0.85],
            width: w,
            height: h,
            breathingPrior: (slope: -0.08, intercept: 1.06)
        )

        XCTAssertEqual(stack.frameWarps.count, 2)
        // Frame 0 (textured shifted) should align and reduce MAE substantially
        XCTAssertLessThan(stack.frameWarps[0].registeredMAE, stack.frameWarps[0].rawMAE * 0.65)
        // Frame 1 (flat gray) must cleanly fall back without corrupting warp
        XCTAssertTrue(stack.frameWarps[1].usedFallback)
        XCTAssertTrue(stack.frameWarps[1].fallbackReason?.contains("low texture") == true)
    }

    func testFocalStackRegistrationAtWorkingResolution() throws {
        let width = 640
        let height = 480
        let refPB = try makePatternBGRAPixelBuffer(
            width: width,
            height: height,
            shiftX: 0,
            shiftY: 0,
            lowTexture: false
        )
        let shiftedPB = try makePatternBGRAPixelBuffer(
            width: width,
            height: height,
            shiftX: 8,
            shiftY: -6,
            lowTexture: false
        )
        let refLuma = try FocalStackRegistration.downsampleBGRAPixelBufferToLuma(
            refPB,
            targetWidth: width,
            targetHeight: height
        )
        let shiftedLuma = try FocalStackRegistration.downsampleBGRAPixelBufferToLuma(
            shiftedPB,
            targetWidth: width,
            targetHeight: height
        )

        let start = DispatchTime.now().uptimeNanoseconds
        let stack = try FocalStackRegistration.estimateStackWarps(
            referenceLuma: refLuma,
            frameLumas: [shiftedLuma],
            lensPositions: [0.75],
            width: width,
            height: height,
            breathingPrior: (slope: -0.08, intercept: 1.06)
        )
        let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000.0

        XCTAssertEqual(stack.frameWarps.count, 1)
        XCTAssertLessThan(stack.frameWarps[0].registeredMAE, stack.frameWarps[0].rawMAE * 0.65)
        print(String(format: "[REG_640x480] registration=%.1f ms", elapsedMs))
    }

    // MARK: - Task 3.3: Metal Compute Shaders & Python Parity + Latency

    func testMetalDffParityAgainstPythonFixture() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable in test host")
        }

        let testBundle = Bundle(for: DffPipelineTests.self)
        guard let fixturesURL = testBundle.url(forResource: "Fixtures", withExtension: nil) else {
            throw XCTSkip("Parity fixtures not bundled")
        }

        let lut = try CalibrationLUT.load(from: fixturesURL.appendingPathComponent("parity_calibration_lut.json"))
        let sceneURL = fixturesURL.appendingPathComponent("scene_20261204_000300_par01", isDirectory: true)
        let pyDepthURL = sceneURL.appendingPathComponent("dff_depth_python.bin")
        let pyDepth = try DffDepthBinary.read(from: pyDepthURL, width: 160, height: 120)

        let tmpBundle = FileManager.default.temporaryDirectory.appendingPathComponent("par_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.copyItem(at: sceneURL, to: tmpBundle)
        defer { try? FileManager.default.removeItem(at: tmpBundle) }

        let pipeline = try MetalDffPipeline()
        var cfg = DffRuntimeConfig()
        cfg.guidedRadius = 8
        cfg.refinementRadius = 6
        cfg.refineLensWithConfidence = true

        let res = try pipeline.processSceneBundle(at: tmpBundle, lut: lut, config: cfg)
        let swiftDepth = try DffDepthBinary.read(from: res.dffDepthURL, width: res.outputWidth, height: res.outputHeight)

        // Compare interior pixels (away from border) against Python reference
        var absDiffs: [Float] = []
        for y in 16..<(120 - 16) {
            for x in 16..<(160 - 16) {
                let idx = y * 160 + x
                absDiffs.append(abs(swiftDepth[idx] - pyDepth[idx]))
            }
        }
        absDiffs.sort()
        let medianDiff = absDiffs[absDiffs.count / 2]
        let p90Diff = absDiffs[Int(Double(absDiffs.count) * 0.90)]
        print("[PARITY] Metal vs Python: medianDiff=\(medianDiff)m p90Diff=\(p90Diff)m")
        XCTAssertLessThan(medianDiff, 0.06, "Median Metal-vs-Python parity exceeded 6 cm")
        XCTAssertLessThan(p90Diff, 0.25, "90th-pct Metal-vs-Python parity exceeded 25 cm")
    }

    func testMetalDffProcessesTwentyFourFocusSlices() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable in test host")
        }

        let width = 64
        let height = 48
        let reference = (0..<(width * height)).map { index in
            let x = Float(index % width)
            let y = Float(index / width)
            return 0.5 + 0.25 * sin(x * 0.25) * cos(y * 0.22)
        }
        let frameCount = 24
        let frames = (0..<frameCount).map { index in
            let offset = Float(index) * 1e-5
            return reference.map { min(max($0 + offset, 0), 1) }
        }
        let lensPositions = (0..<frameCount).map {
            Float(0.58 + (0.82 - 0.58) * Double($0) / Double(frameCount - 1))
        }
        let lut = makeTestCalibration()
        let pipeline = try MetalDffPipeline()
        let outputURL = FileManager.default.temporaryDirectory.appendingPathComponent("dff_24_\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: outputURL) }
        var config = DffRuntimeConfig()
        config.guidedRadius = 4
        config.refinementRadius = 8

        let result = try pipeline.reconstructFromLumaFrames(
            sceneId: "24_slice_test",
            referenceLuma: reference,
            frameLumas: frames,
            lensPositions: lensPositions,
            workingWidth: width,
            workingHeight: height,
            outputWidth: width,
            outputHeight: height,
            lut: lut,
            destinationURL: outputURL,
            config: config
        )

        XCTAssertEqual(result.workingWidth, width)
        XCTAssertEqual(result.workingHeight, height)
        XCTAssertLessThan(result.medianConfidence, 0.01)
        XCTAssertEqual(try DffDepthBinary.validate(url: outputURL, expectedWidth: width, expectedHeight: height).byteCount, width * height * 4)
    }

    func testMetalDff640x480LatencyAndMemoryReclamation() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable in test host")
        }

        let workW = 640
        let workH = 480
        let outW = 1560
        let outH = 1170
        let frameCount = 12

        // Build synthetic 640x480 luma stack
        var refLuma = [Float](repeating: 0, count: workW * workH)
        for y in 0..<workH {
            for x in 0..<workW {
                refLuma[y * workW + x] = 0.5 + 0.3 * sin(Float(x) * 0.15) * cos(Float(y) * 0.15)
            }
        }
        let frames = (0..<frameCount).map { _ in refLuma }
        let lens = (0..<frameCount).map { Float(0.11 + Double($0) * 0.075) }

        let lutJSON = """
        {
          "schema_version": "1.0",
          "device_model": "iPhone 13 Pro",
          "machine_id": "iPhone14,2",
          "camera_position": "back_wide",
          "focus_operator": "modified_laplacian",
          "filter_mode": "guided",
          "working_resolution": [640, 480],
          "model_type": "affine_inv_depth",
          "coefficients": { "a": -15.7034, "b": 13.0861, "c": 0.0 },
          "domain": { "u_min": 0.0, "u_max": 1.0, "min_depth_m": 0.25, "max_depth_m": 5.0, "min_diopter": 0.2, "max_diopter": 4.0 },
          "breathing_prior": { "slope": -0.082, "intercept": 1.058 }
        }
        """
        let lut = try CalibrationLUT.decode(from: Data(lutJSON.utf8))
        let pipeline = try MetalDffPipeline()
        let outURL = FileManager.default.temporaryDirectory.appendingPathComponent("bench_dff_\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: outURL) }

        // Warm up Vision/Metal framework once (one-time system library paging)
        let warmupRes = try pipeline.reconstructFromLumaFrames(
            sceneId: "bench_warmup",
            referenceLuma: refLuma,
            frameLumas: frames,
            lensPositions: lens,
            workingWidth: workW,
            workingHeight: workH,
            outputWidth: outW,
            outputHeight: outH,
            lut: lut,
            destinationURL: outURL
        )
        print(
            String(
                format: "[BENCH_WARMUP] total=%.1f ms | RAM pre=%.1f peak=%.1f post=%.1f MB",
                warmupRes.latencyMs,
                warmupRes.memorySnapshot.preMB,
                warmupRes.memorySnapshot.peakMB,
                warmupRes.memorySnapshot.postMB
            )
        )

        let res = try pipeline.reconstructFromLumaFrames(
            sceneId: "bench_01",
            referenceLuma: refLuma,
            frameLumas: frames,
            lensPositions: lens,
            workingWidth: workW,
            workingHeight: workH,
            outputWidth: outW,
            outputHeight: outH,
            lut: lut,
            destinationURL: outURL
        )

        print(
            String(
                format: "[BENCH] total=%.1f ms (reg=%.1f ms, metal=%.1f ms) | RAM pre=%.1f peak=%.1f post=%.1f MB",
                res.latencyMs,
                res.registrationMs,
                res.metalComputeMs,
                res.memorySnapshot.preMB,
                res.memorySnapshot.peakMB,
                res.memorySnapshot.postMB
            )
        )

        let stats = try DffDepthBinary.validate(url: outURL, expectedWidth: outW, expectedHeight: outH)
        XCTAssertEqual(stats.byteCount, outW * outH * 4)
#if !targetEnvironment(simulator)
        XCTAssertLessThan(res.latencyMs, 500.0, "On-device DfF exceeded 500 ms latency budget")
#else
        print("[BENCH_SIMULATOR] iPhone latency target is not evaluated on simulator")
#endif

        // Memory reclamation check: post-teardown footprint must return near pre-stack baseline
        let retainedDeltaMB = res.memorySnapshot.postMB - res.memorySnapshot.preMB
        XCTAssertLessThan(retainedDeltaMB, 10.0, "Unexpected retained memory after DfF teardown: \(retainedDeltaMB) MB")
    }

    // MARK: - Task 4.1: AbsRel / RMSE Evaluation & Side-by-Side Colorized Preview

    func testDepthMetricsAndTurboPreviewGeneration() throws {
        let rgbIntr = CameraIntrinsicsMetadata(
            width: 80,
            height: 60,
            matrix3x3RowMajor: [80, 0, 40, 0, 80, 30, 0, 0, 1],
            referenceDimensions: [80, 60]
        )
        let lidIntr = CameraIntrinsicsMetadata(
            width: 20,
            height: 15,
            matrix3x3RowMajor: [80, 0, 40, 0, 80, 30, 0, 0, 1],
            referenceDimensions: [80, 60]
        )

        let dff = [Float](repeating: 1.10, count: 80 * 60)
        let lidar = [Float](repeating: 1.00, count: 20 * 15)
        let conf = [UInt8](repeating: 2, count: 20 * 15)

        let metrics = try XCTUnwrap(
            DepthMetricsAndPreview.evaluate(
                sceneId: "test_scene",
                dffDepth: dff,
                rgbIntrinsics: rgbIntr,
                lidarDepth: lidar,
                lidarConfidence: conf,
                lidarIntrinsics: lidIntr
            )
        )

        XCTAssertEqual(metrics.absRel, 0.10, accuracy: 1e-4)
        XCTAssertEqual(metrics.rmseMeters, 0.10, accuracy: 1e-4)
        XCTAssertEqual(metrics.delta1, 1.0, accuracy: 1e-4)

        let img = DepthMetricsAndPreview.renderTurboImage(
            depth: dff,
            confidence: nil,
            width: 80,
            height: 60,
            vmin: 0.5,
            vmax: 2.0
        )
        XCTAssertEqual(Int(img.size.width), 80)
        XCTAssertEqual(Int(img.size.height), 60)
    }

    func testConfidenceMaskedTurboOverlayAlphaAndLegacyFallback() throws {
        let width = 4
        let height = 2
        let depths: [Float] = [1.0, 1.5, 2.0, 2.5, 1.2, 1.8, 2.2, 0.0]
        let confidences: [Float] = [0.10, 0.25, 0.35, 0.80, 0.29, 0.30, 0.90, 0.95]

        let masked = DepthMetricsAndPreview.renderConfidenceMaskedTurboOverlay(
            depth: depths,
            confidence: confidences,
            width: width,
            height: height,
            vmin: 0.5,
            vmax: 3.0,
            minConfidence: 0.30
        )
        let cgMasked = try XCTUnwrap(masked.cgImage)
        let rgbaMasked = try readRGBA8Bytes(from: cgMasked)
        // Expected opaque indices: 2 (0.35), 3 (0.80), 5 (0.30), 6 (0.90). Index 7 has invalid depth 0.0.
        let expectedOpaqueAt030: Set<Int> = [2, 3, 5, 6]
        for i in 0..<(width * height) {
            let offset = i * 4
            if expectedOpaqueAt030.contains(i) {
                XCTAssertEqual(rgbaMasked[offset + 3], 255, "Pixel \(i) should be opaque")
            } else {
                XCTAssertEqual(rgbaMasked[offset], 0)
                XCTAssertEqual(rgbaMasked[offset + 1], 0)
                XCTAssertEqual(rgbaMasked[offset + 2], 0)
                XCTAssertEqual(rgbaMasked[offset + 3], 0, "Pixel \(i) should be transparent")
            }
        }

        let unmasked = DepthMetricsAndPreview.renderConfidenceMaskedTurboOverlay(
            depth: depths,
            confidence: confidences,
            width: width,
            height: height,
            vmin: 0.5,
            vmax: 3.0,
            minConfidence: 0.0
        )
        let cgUnmasked = try XCTUnwrap(unmasked.cgImage)
        let rgbaUnmasked = try readRGBA8Bytes(from: cgUnmasked)
        for i in 0..<7 {
            XCTAssertEqual(rgbaUnmasked[i * 4 + 3], 255, "Valid pixel \(i) should be opaque at minConfidence 0")
        }
        XCTAssertEqual(rgbaUnmasked[7 * 4 + 3], 0, "Invalid depth pixel remains transparent")

        // Verify DepthMetricsAndPreview.buildPreviewPackage handles missing vs present dff_confidence.bin
        let fm = FileManager.default
        let tmpDir = fm.temporaryDirectory.appendingPathComponent("dff_conf_pkg_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpDir) }

        let metaJSON = """
        {
          "schema_version": "1.0",
          "scene_id": "scene_conf_pkg",
          "created_at_iso8601": "2026-12-12T00:00:00.000Z",
          "device": { "model": "iPhone 13 Pro", "machine_id": "iPhone14,2", "os_version": "17.0", "ram_bytes": 6000000000 },
          "probe": { "lidar_device_supports_locked_focus": true, "lidar_lens_position_moved": true, "concurrent_depth_active": true, "notes": "test" },
          "capture_mode": "single_session",
          "handoff_duration_ms": null,
          "intrinsics": {
            "rgb": { "width": 16, "height": 12, "matrix_3x3_row_major": [16,0,8,0,16,6,0,0,1], "reference_dimensions": [16,12] },
            "lidar": { "width": 8, "height": 6, "matrix_3x3_row_major": [8,0,4,0,8,3,0,0,1], "reference_dimensions": [8,6] }
          },
          "locked_exposure": { "duration_seconds": 0.016, "iso": 100 },
          "locked_white_balance": { "red_gain": 1.0, "green_gain": 1.0, "blue_gain": 1.0 },
          "focal_sweep": { "frame_count": 0, "diopter_range": [4.0, 0.2], "frames": [] },
          "lidar": {
            "depth_file": "lidar_depth.bin", "confidence_file": "lidar_confidence.bin", "reference_rgb_file": "rgb_reference.png",
            "width": 8, "height": 6, "depth_dtype": "float32_le", "depth_unit": "meters",
            "confidence_dtype": "uint8", "confidence_values": [0,1,2], "confidence_source": "depth_data_quality_mapped",
            "depth_quality": "high", "depth_accuracy": "absolute", "is_filtered": false, "timestamp_ns": 1
          }
        }
        """
        try Data(metaJSON.utf8).write(to: tmpDir.appendingPathComponent("metadata.json"), options: .atomic)
        let refPB = try makePatternBGRAPixelBuffer(width: 16, height: 12, shiftX: 0, shiftY: 0, lowTexture: false)
        try SceneBundleWriter.encodeBGRAPixelBufferToPNG(refPB, destinationURL: tmpDir.appendingPathComponent("rgb_reference.png"))
        try DffDepthBinary.write(depthMeters: [Float](repeating: 1.5, count: 16 * 12), width: 16, height: 12, to: tmpDir.appendingPathComponent("dff_depth.bin"))
        try DffDepthBinary.write(depthMeters: [Float](repeating: 1.5, count: 8 * 6), width: 8, height: 6, to: tmpDir.appendingPathComponent("lidar_depth.bin"))
        try Data(repeating: 2, count: 8 * 6).write(to: tmpDir.appendingPathComponent("lidar_confidence.bin"), options: .atomic)

        let lut = makeTestCalibration()
        let result = DffReconstructionResult(
            sceneId: "scene_conf_pkg",
            dffDepthURL: tmpDir.appendingPathComponent("dff_depth.bin"),
            outputWidth: 16,
            outputHeight: 12,
            workingWidth: 8,
            workingHeight: 6,
            latencyMs: 10.0,
            registrationMs: 2.0,
            metalComputeMs: 8.0,
            medianConfidence: 0.5,
            fallbackFrameCount: 0,
            memorySnapshot: MemorySnapshot(prePipelineBytes: 10, peakDuringDffBytes: 20, postTeardownBytes: 10),
            appliedLUT: lut
        )
        try DffRunMetadataStore.save(DffRunMetadata.make(result: result, lut: lut), to: tmpDir)

        // Legacy case: no dff_confidence.bin on disk
        let legacyPkg = try DepthMetricsAndPreview.buildPreviewPackage(bundleURL: tmpDir, previewSize: CGSize(width: 16, height: 12))
        XCTAssertNil(legacyPkg.dffConfidenceOverlay)

        // Present case: half high-conf (0.8), half low-conf (0.1) at working resolution 8x6
        var workConf = [Float](repeating: 0.1, count: 8 * 6)
        for y in 0..<3 {
            for x in 0..<8 {
                workConf[y * 8 + x] = 0.8
            }
        }
        try DffDepthBinary.write(depthMeters: workConf, width: 8, height: 6, to: tmpDir.appendingPathComponent("dff_confidence.bin"))
        let confPkg = try DepthMetricsAndPreview.buildPreviewPackage(bundleURL: tmpDir, previewSize: CGSize(width: 16, height: 12))
        let overlay = try XCTUnwrap(confPkg.dffConfidenceOverlay)
        XCTAssertEqual(overlay.width, 16)
        XCTAssertEqual(overlay.height, 12)
        XCTAssertEqual(overlay.keptFraction(minConfidence: 0.30), 0.5, accuracy: 1e-6)
        XCTAssertEqual(overlay.keptFraction(minConfidence: 0.0), 1.0, accuracy: 1e-6)
    }

    func testPortraitBundleUsesPortraitWorkingAndPreviewDimensions() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable in test host")
        }

        let fm = FileManager.default
        let tempContainer = fm.temporaryDirectory.appendingPathComponent("ff_portrait_\(UUID().uuidString)", isDirectory: true)
        let docsRoot = tempContainer.appendingPathComponent("Documents", isDirectory: true)
        let stagingRoot = tempContainer.appendingPathComponent("Staging", isDirectory: true)
        try fm.createDirectory(at: stagingRoot, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tempContainer) }

        let rgbW = 48
        let rgbH = 64
        let lidW = 12
        let lidH = 16
        let lut = makeTestCalibration() // workingResolution = [64, 48] landscape
        let steps = try DiopterSchedule.build(frameCount: 10, nearDiopter: 4.0, farDiopter: 0.2, calibration: lut)
        let wb = LockedWhiteBalanceMetadata(redGain: 1.5, greenGain: 1.0, blueGain: 1.8)
        let exp = LockedExposureMetadata(durationSeconds: 0.016, iso: 100)
        let intr = simd_float3x3(columns: (
            SIMD3<Float>(60, 0, 0),
            SIMD3<Float>(0, 60, 0),
            SIMD3<Float>(24, 32, 1)
        ))

        let frames: [CapturedRGBFrame] = try steps.map { step in
            let pb = try makePatternBGRAPixelBuffer(width: rgbW, height: rgbH, shiftX: 0, shiftY: 0, lowTexture: false)
            return CapturedRGBFrame(
                frameIndex: step.frameIndex,
                lensPosition: step.lensPosition,
                actualLensPosition: step.lensPosition,
                targetDiopter: step.targetDiopter,
                timestampNs: Int64(1_000_000_000 + step.frameIndex * 30_000_000),
                exposureDurationSeconds: exp.durationSeconds,
                iso: exp.iso,
                whiteBalanceGains: wb,
                pixelBuffer: pb,
                intrinsics: intr
            )
        }

        let depthCount = lidW * lidH
        var depthData = Data(count: depthCount * 4)
        depthData.withUnsafeMutableBytes { raw in
            let dst = raw.assumingMemoryBound(to: UInt32.self)
            for i in 0..<depthCount {
                dst[i] = Float32(1.0).bitPattern.littleEndian
            }
        }
        let confData = Data(repeating: 2, count: depthCount)
        let refPB = try makePatternBGRAPixelBuffer(width: rgbW, height: rgbH, shiftX: 0, shiftY: 0, lowTexture: false)

        let lidarSnap = CapturedLidarSnapshot(
            depthData: depthData,
            confidenceData: confData,
            width: lidW,
            height: lidH,
            confidenceSource: .depthDataQualityMapped,
            depthQuality: "high",
            depthAccuracy: "absolute",
            isFiltered: false,
            timestampNs: 2_000_000_000,
            lidarIntrinsics: intr,
            lidarReferenceDimensions: [rgbW, rgbH],
            referencePixelBuffer: refPB,
            referenceTimestampNs: 1_990_000_000,
            referenceIntrinsics: intr
        )

        let input = SceneBundleWriteInput(
            sceneId: "scene_20261205_190000_port01",
            createdAt: Date(),
            device: DeviceMetadata(model: "iPhone 13 Pro", machineId: "iPhone14,2", osVersion: "17.0", ramBytes: 6_000_000_000),
            probe: ProbeMetadata(lidarDeviceSupportsLockedFocus: true, lidarLensPositionMoved: true, concurrentDepthActive: true, notes: "portrait"),
            captureMode: .singleSession,
            handoffDurationMs: nil,
            diopterRange: [4.0, 0.2],
            lockedExposure: exp,
            lockedWhiteBalance: wb,
            frames: frames,
            lidarSnapshot: lidarSnap
        )

        let saved = try SceneBundleWriter.writeBundle(input, destinationRoot: docsRoot, temporaryRoot: stagingRoot)
        let pipeline = try MetalDffPipeline()
        var cfg = DffRuntimeConfig()
        cfg.guidedRadius = 4
        cfg.refinementRadius = 4
        let res = try pipeline.processSceneBundle(at: saved.url, lut: lut, config: cfg)

        // Landscape LUT [64, 48] must orient to [48, 64] for portrait RGB.
        XCTAssertEqual(res.workingWidth, 48)
        XCTAssertEqual(res.workingHeight, 64)
        XCTAssertEqual(res.outputWidth, rgbW)
        XCTAssertEqual(res.outputHeight, rgbH)

        let preview = try DepthMetricsAndPreview.buildPreviewPackage(bundleURL: saved.url, reconstructionResult: res)
        XCTAssertEqual(Int(preview.dffColorImage.size.width), 240)
        XCTAssertEqual(Int(preview.dffColorImage.size.height), 320)
        XCTAssertEqual(Int(preview.lidarColorImage.size.width), 240)
        XCTAssertEqual(Int(preview.lidarColorImage.size.height), 320)
    }

    // MARK: - Calibration Fitting & Peak Extraction Tests

    func testFocusBreathingModelRegression() {
        let lens: [Float] = [0.60, 0.70, 0.80, 0.90, 0.95]
        let trueSlope: Float = -0.075
        let trueIntercept: Float = 1.052
        let warps: [FrameWarpMatrix] = lens.enumerated().map { idx, u in
            let isFallback = (idx == 4)
            let s = isFallback ? Float(1.18) : (trueSlope * u + trueIntercept)
            return FrameWarpMatrix(
                m00: s, m01: 0, m02: 0,
                m10: 0, m11: s, m12: 0,
                scale: s,
                rotationDegrees: 0,
                translationXY: (0, 0),
                rawMAE: 0.02,
                registeredMAE: 0.01,
                usedFallback: isFallback,
                fallbackReason: isFallback ? "low texture" : nil
            )
        }

        let fitted = FocalStackRegistration.fitBreathingModel(
            lensPositions: lens,
            frameWarps: warps,
            defaultSlope: -0.082
        )
        XCTAssertEqual(fitted.slope, trueSlope, accuracy: 1e-4)
        XCTAssertEqual(fitted.intercept, trueIntercept, accuracy: 1e-4)

        // Single valid warp anchors intercept using defaultSlope
        let oneValid = FocalStackRegistration.fitBreathingModel(
            lensPositions: [0.75, 0.85],
            frameWarps: [warps[1], warps[4]],
            defaultSlope: -0.082
        )
        XCTAssertEqual(oneValid.slope, -0.082, accuracy: 1e-5)
        XCTAssertEqual(oneValid.intercept, warps[1].scale - (-0.082) * 0.75, accuracy: 1e-4)

        // Zero valid warps anchors s=1.0 at median u
        let zeroValid = FocalStackRegistration.fitBreathingModel(
            lensPositions: [0.60, 0.80, 1.00],
            frameWarps: [warps[4], warps[4], warps[4]],
            defaultSlope: -0.082
        )
        XCTAssertEqual(zeroValid.slope, -0.082, accuracy: 1e-5)
        XCTAssertEqual(zeroValid.intercept, 1.0 - (-0.082) * 0.80, accuracy: 1e-5)
    }

    func testLidarEdgeErosionAndSobelSmoothnessMasking() {
        let width = 40
        let height = 30
        var depth = [Float](repeating: 0.70, count: width * height)
        var conf = [UInt8](repeating: 2, count: width * height)
        let midX = width / 2

        for y in 0..<height {
            for x in 0..<width {
                let idx = y * width + x
                if x >= midX {
                    depth[idx] = 2.00
                }
                if x == midX - 1 || x == midX {
                    depth[idx] = 4.90 // edge bleed
                }
            }
        }
        conf[5 * width + 5] = 1 // low confidence pixel

        let masked = FocusCalibrationFitter.erodeAndMaskNativeLidarConfidence(
            lidarDepth: depth,
            lidarConfidence: conf,
            width: width,
            height: height
        )
        XCTAssertEqual(masked.count, width * height)

        // Edge bleed columns and their 5x5 neighborhood must be zeroed out
        for y in 0..<height {
            for x in (midX - 2)...(midX + 1) {
                XCTAssertEqual(masked[y * width + x], 0, "Expected eroded edge at (\(x), \(y))")
            }
        }
        // Low confidence pixel and 5x5 neighborhood must be zeroed out
        XCTAssertEqual(masked[5 * width + 5], 0)
        // Interior smooth pixels remain confidence 2
        XCTAssertEqual(masked[15 * width + 10], 2)
        XCTAssertEqual(masked[15 * width + 32], 2)
    }

    func testAffineAndMonotonicQuadraticFittingAndClamping() throws {
        // 1. Affine fit with noise on u and extreme outliers
        let aTrue = -15.0
        let bTrue = 12.5
        var uSamples: [Double] = []
        var invDSamples: [Double] = []
        for i in 0..<400 {
            let invD = 0.25 + (3.5 / 399.0) * Double(i)
            let jitter = 0.003 * sin(Double(i) * 1.7)
            let u = (invD - bTrue) / aTrue + jitter
            uSamples.append(u)
            invDSamples.append(invD)
        }
        // Add outliers
        for i in 0..<25 {
            uSamples.append(0.88)
            invDSamples.append(2.8 + 0.01 * Double(i))
        }

        let affineFit = try FocusCalibrationFitter.fitCurves(
            uAll: uSamples,
            invDAll: invDSamples,
            deviceModel: "iPhone 13 Pro",
            machineId: "iPhone14,2"
        )
        XCTAssertEqual(affineFit.affineLUT.coefficients.a, aTrue, accuracy: 0.35)
        XCTAssertEqual(affineFit.affineLUT.coefficients.b, bTrue, accuracy: 0.35)
        XCTAssertGreaterThan(affineFit.affineLUT.fitDiagnostics?.r2Diopter ?? 0, 0.95)
        XCTAssertLessThan(affineFit.affineLUT.fitDiagnostics?.rmseDiopter ?? 1, 0.15)
        XCTAssertNotNil(affineFit.affineLUT.calibratedDiopterRange)

        // 2. Curved monotonic quadratic fit
        var qU: [Double] = []
        var qInvD: [Double] = []
        let qaTrue = -22.0
        let qbTrue = 13.0
        let qcTrue = 8.0
        for i in 0..<400 {
            let u = 0.05 + 0.90 * Double(i) / 399.0
            let invD = qaTrue * u + qbTrue + qcTrue * u * u + 0.005 * cos(Double(i) * 0.9)
            qU.append(u)
            qInvD.append(invD)
        }
        let quadFit = try FocusCalibrationFitter.fitCurves(
            uAll: qU,
            invDAll: qInvD,
            deviceModel: "iPhone 13 Pro",
            machineId: "iPhone14,2"
        )
        let quadLUT = try XCTUnwrap(quadFit.quadraticLUT)
        XCTAssertNotNil(quadLUT.calibratedDiopterRange)
        XCTAssertLessThan(
            quadLUT.fitDiagnostics?.rmseDiopter ?? 1,
            (quadFit.affineLUT.fitDiagnostics?.rmseDiopter ?? 0) * 0.90
        )
        XCTAssertEqual(quadFit.recommendedModelType, "quadratic_inv_depth")

        // 3. Monotonicity clamping & non-monotonic rejection
        let clampedDom = FocusCalibrationFitter.validateQuadraticMonotonicity(
            a: -15.0,
            b: 9.5,
            c: 8.0,
            observedUMin: 0.50,
            observedUMax: 0.85
        )
        XCTAssertFalse(clampedDom.isMonotonicFullDomain)
        XCTAssertTrue(clampedDom.isMonotonicObserved)
        XCTAssertTrue(clampedDom.wasClamped)
        XCTAssertLessThan(clampedDom.safeUMax, 15.0 / 16.0)

        let rejectedDom = FocusCalibrationFitter.validateQuadraticMonotonicity(
            a: -10.0,
            b: 10.0,
            c: 20.0,
            observedUMin: 0.20,
            observedUMax: 0.80
        )
        XCTAssertFalse(rejectedDom.isMonotonicObserved)
    }

    func testPeakExtractionAndCalibrationFitOnParityFixture() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable in test host")
        }
        let testBundle = Bundle(for: DffPipelineTests.self)
        guard let fixturesURL = testBundle.url(forResource: "Fixtures", withExtension: nil) else {
            throw XCTSkip("Parity fixtures not bundled")
        }
        let sceneURL = fixturesURL.appendingPathComponent("scene_20261204_000300_par01", isDirectory: true)
        let tmpBundle = FileManager.default.temporaryDirectory.appendingPathComponent("cal_par_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.copyItem(at: sceneURL, to: tmpBundle)
        defer { try? FileManager.default.removeItem(at: tmpBundle) }

        let pipeline = try MetalDffPipeline()
        var cfg = DffRuntimeConfig()
        cfg.guidedRadius = 6
        cfg.refinementRadius = 4

        let peaks = try pipeline.extractFocusPeakMaps(at: tmpBundle, config: cfg)
        XCTAssertEqual(peaks.workingWidth, 160)
        XCTAssertEqual(peaks.workingHeight, 120)
        XCTAssertEqual(peaks.lensPositionMap.count, 160 * 120)
        XCTAssertEqual(peaks.confidenceMap.count, 160 * 120)
        XCTAssertEqual(peaks.isBoundaryPeak.count, 160 * 120)
        let retainedDeltaMB = peaks.memorySnapshot.postMB - peaks.memorySnapshot.preMB
        XCTAssertLessThan(retainedDeltaMB, 10.0)

        let fit = try FocusCalibrationFitter.fitCalibration(
            bundleURLs: [tmpBundle],
            pipeline: pipeline,
            dffConfig: cfg
        )
        XCTAssertEqual(fit.bundleSummaries.count, 1)
        XCTAssertGreaterThan(fit.diagnostics.sampleCountRaw ?? 0, 20)
        XCTAssertNotNil(fit.affineLUT.calibratedDiopterRange)
        XCTAssertEqual(fit.affineLUT.machineId, "iPhone14,2")
        XCTAssertNotNil(fit.affineLUT.createdAtIso8601)
    }

    // MARK: - OpenSpec 08: Single-Scene Rerun, Batch Rerun, Derived Metadata & Raw Immutability

    func testDffRunMetadataStoreRoundTripAndCalibrationFingerprint() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("dff_meta_rt_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let json = """
        {
          "schema_version": "1.0",
          "device_model": "iPhone 13 Pro",
          "machine_id": "iPhone14,2",
          "camera_position": "back_wide",
          "focus_operator": "modified_laplacian",
          "filter_mode": "guided",
          "working_resolution": [640, 480],
          "model_type": "affine_inv_depth",
          "coefficients": { "a": -15.7034, "b": 13.0861, "c": 0.0 },
          "domain": {
            "u_min": 0.0,
            "u_max": 1.0,
            "min_depth_m": 0.25,
            "max_depth_m": 5.0,
            "min_diopter": 0.2,
            "max_diopter": 4.0
          },
          "breathing_prior": { "slope": -0.082, "intercept": 1.058 },
          "created_at_iso8601": "2026-12-06T08:00:00.000Z"
        }
        """
        let lut = try CalibrationLUT.decode(from: Data(json.utf8))
        XCTAssertEqual(lut.createdAtIso8601, "2026-12-06T08:00:00.000Z")
        XCTAssertEqual(lut.fingerprint.modelType, "affine_inv_depth")
        XCTAssertEqual(lut.fingerprint.workingResolution, [640, 480])
        XCTAssertTrue(lut.compactSummary.contains("2026-12-06T08:00:00.000Z"))

        let result = DffReconstructionResult(
            sceneId: "scene_meta_test",
            dffDepthURL: dir.appendingPathComponent("dff_depth.bin"),
            outputWidth: 640,
            outputHeight: 480,
            workingWidth: 640,
            workingHeight: 480,
            latencyMs: 142.5,
            registrationMs: 28.0,
            metalComputeMs: 110.5,
            medianConfidence: 0.72,
            fallbackFrameCount: 1,
            memorySnapshot: MemorySnapshot(
                prePipelineBytes: 100_000_000,
                peakDuringDffBytes: 220_000_000,
                postTeardownBytes: 102_000_000
            ),
            appliedLUT: lut
        )
        let metrics = DepthComparisonMetrics(
            sceneId: "scene_meta_test",
            validPixelCount: 12000,
            absRel: 0.064,
            rmseMeters: 0.145,
            maeMeters: 0.098,
            delta1: 0.94,
            dffMedianMeters: 1.42,
            lidarMedianMeters: 1.45
        )
        let runMeta = DffRunMetadata.make(
            result: result,
            lut: lut,
            calibrationSource: .userOverride,
            metrics: metrics
        )
        try DffRunMetadataStore.save(runMeta, to: dir)

        let reloaded = try XCTUnwrap(DffRunMetadataStore.load(from: dir))
        XCTAssertEqual(reloaded, runMeta)
        XCTAssertFalse(FileManager.default.fileExists(atPath: dir.appendingPathComponent("metadata.json").path))
    }

    @MainActor
    func testExplicitDffRerunOverwritesDffDepthAndPreservesRawCaptureInputs() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable in test host")
        }
        let testBundle = Bundle(for: DffPipelineTests.self)
        guard let fixturesURL = testBundle.url(forResource: "Fixtures", withExtension: nil) else {
            throw XCTSkip("Parity fixtures not bundled")
        }

        let tmpRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("dff_rerun_\(UUID().uuidString)", isDirectory: true)
        let overrideDir = tmpRoot.appendingPathComponent("override", isDirectory: true)
        let sceneDir = tmpRoot.appendingPathComponent("scene_20261204_000300_par01", isDirectory: true)
        try FileManager.default.createDirectory(at: overrideDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpRoot) }

        let fixtureScene = fixturesURL.appendingPathComponent("scene_20261204_000300_par01", isDirectory: true)
        try FileManager.default.copyItem(at: fixtureScene, to: sceneDir)
        let fixtureLUT = try CalibrationLUT.load(from: fixturesURL.appendingPathComponent("parity_calibration_lut.json"))
        try CalibrationLUT.saveActive(fixtureLUT, to: overrideDir)

        // Seed a sentinel dff_depth.bin so we can distinguish cached load vs explicit rerun.
        let sentinelDepths = [Float](repeating: 4.5, count: 160 * 120)
        let dffURL = sceneDir.appendingPathComponent("dff_depth.bin")
        try DffDepthBinary.write(depthMeters: sentinelDepths, width: 160, height: 120, to: dffURL)

        let rawHashesBefore = try rawCaptureFileHashes(in: sceneDir)
        let savedBundle = SavedSceneBundle(
            id: "scene_20261204_000300_par01",
            url: sceneDir,
            createdAt: Date(),
            captureMode: .singleSession,
            frameCount: 24
        )
        let coordinator = CameraSessionCoordinator()

        // 1. Default preview (forceRerun == false) uses existing dff_depth.bin on disk.
        let cachedPkg = try await coordinator.computeDepthPreview(
            for: savedBundle,
            forceRerun: false,
            overrideDirectory: overrideDir
        )
        XCTAssertEqual(cachedPkg.metrics?.dffMedianMeters ?? 0, 4.5, accuracy: 1e-4)
        XCTAssertNil(try DffRunMetadataStore.load(from: sceneDir))

        // 2. Explicit rerun (forceRerun == true) overwrites dff_depth.bin and writes dff_run_metadata.json.
        let rerunPkg = try await coordinator.computeDepthPreview(
            for: savedBundle,
            forceRerun: true,
            overrideDirectory: overrideDir
        )
        XCTAssertNotEqual(rerunPkg.metrics?.dffMedianMeters ?? 4.5, 4.5, accuracy: 0.05)
        XCTAssertNotNil(rerunPkg.dffRunMetadata)
        XCTAssertNotNil(coordinator.lastDepthPreview?.dffRunMetadata)
        let savedRunMeta = try XCTUnwrap(DffRunMetadataStore.load(from: sceneDir))
        XCTAssertEqual(savedRunMeta.lutFingerprint, fixtureLUT.fingerprint)
        XCTAssertEqual(savedRunMeta.calibrationSource, CalibrationSource.userOverride.rawValue)

        let rawHashesAfter = try rawCaptureFileHashes(in: sceneDir)
        XCTAssertEqual(rawHashesAfter, rawHashesBefore, "Raw capture files must remain byte-for-byte immutable")

        // 3. Explicit rerun also persists working-resolution dff_confidence.bin and populates overlay data.
        let confURL = sceneDir.appendingPathComponent("dff_confidence.bin")
        XCTAssertTrue(FileManager.default.fileExists(atPath: confURL.path))
        let confValues = try DffDepthBinary.read(from: confURL, width: savedRunMeta.workingWidth, height: savedRunMeta.workingHeight)
        XCTAssertEqual(confValues.count, savedRunMeta.workingWidth * savedRunMeta.workingHeight)
        XCTAssertTrue(confValues.allSatisfy { $0.isFinite && $0 >= 0.0 && $0 <= 1.0 })
        XCTAssertNotNil(rerunPkg.dffConfidenceOverlay)

        // 4. Temporary candidate preview destination does NOT write dff_confidence.bin.
        let tempPreviewDir = tmpRoot.appendingPathComponent("temp_preview", isDirectory: true)
        try FileManager.default.createDirectory(at: tempPreviewDir, withIntermediateDirectories: true)
        let tempPreviewURL = tempPreviewDir.appendingPathComponent("candidate_preview.bin")
        let pipeline = try MetalDffPipeline()
        _ = try pipeline.processSceneBundle(
            at: sceneDir,
            lut: fixtureLUT,
            overrideDirectory: overrideDir,
            destinationURL: tempPreviewURL
        )
        XCTAssertTrue(FileManager.default.fileExists(atPath: tempPreviewURL.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: tempPreviewDir.appendingPathComponent("dff_confidence.bin").path))
    }

    @MainActor
    func testBatchDffRerunSequentialErrorIsolationAndCancellation() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable in test host")
        }
        let testBundle = Bundle(for: DffPipelineTests.self)
        guard let fixturesURL = testBundle.url(forResource: "Fixtures", withExtension: nil) else {
            throw XCTSkip("Parity fixtures not bundled")
        }

        let tmpRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("dff_batch_\(UUID().uuidString)", isDirectory: true)
        let overrideDir = tmpRoot.appendingPathComponent("override", isDirectory: true)
        try FileManager.default.createDirectory(at: overrideDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpRoot) }

        let fixtureScene = fixturesURL.appendingPathComponent("scene_20261204_000300_par01", isDirectory: true)
        let fixtureLUT = try CalibrationLUT.load(from: fixturesURL.appendingPathComponent("parity_calibration_lut.json"))
        try CalibrationLUT.saveActive(fixtureLUT, to: overrideDir)

        let bundleAURL = tmpRoot.appendingPathComponent("scene_batch_a", isDirectory: true)
        let bundleCorruptURL = tmpRoot.appendingPathComponent("scene_batch_corrupt", isDirectory: true)
        let bundleBURL = tmpRoot.appendingPathComponent("scene_batch_b", isDirectory: true)
        try FileManager.default.copyItem(at: fixtureScene, to: bundleAURL)
        try FileManager.default.copyItem(at: fixtureScene, to: bundleBURL)
        try FileManager.default.createDirectory(at: bundleCorruptURL, withIntermediateDirectories: true)
        try Data("{ invalid json".utf8).write(to: bundleCorruptURL.appendingPathComponent("metadata.json"))

        try? FileManager.default.removeItem(at: bundleAURL.appendingPathComponent("dff_depth.bin"))
        try? FileManager.default.removeItem(at: bundleBURL.appendingPathComponent("dff_depth.bin"))
        let hashesA = try rawCaptureFileHashes(in: bundleAURL)
        let hashesB = try rawCaptureFileHashes(in: bundleBURL)

        let bundles = [
            SavedSceneBundle(id: "scene_batch_a", url: bundleAURL, createdAt: Date(), captureMode: .singleSession, frameCount: 24),
            SavedSceneBundle(id: "scene_batch_corrupt", url: bundleCorruptURL, createdAt: Date(), captureMode: .singleSession, frameCount: nil),
            SavedSceneBundle(id: "scene_batch_b", url: bundleBURL, createdAt: Date(), captureMode: .singleSession, frameCount: 24)
        ]

        let coordinator = CameraSessionCoordinator()
        let summary = await coordinator.rerunDffBatch(for: bundles, overrideDirectory: overrideDir)

        XCTAssertEqual(summary.totalRequested, 3)
        XCTAssertEqual(summary.succeededCount, 2)
        XCTAssertEqual(summary.failedCount, 1)
        XCTAssertFalse(summary.wasCancelled)
        XCTAssertTrue(summary.outcomes[0].succeeded)
        XCTAssertFalse(summary.outcomes[1].succeeded)
        XCTAssertNotNil(summary.outcomes[1].errorMessage)
        XCTAssertTrue(summary.outcomes[2].succeeded)
        XCTAssertTrue(FileManager.default.fileExists(atPath: bundleAURL.appendingPathComponent("dff_depth.bin").path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: bundleBURL.appendingPathComponent("dff_depth.bin").path))
        XCTAssertNotNil(try DffRunMetadataStore.load(from: bundleAURL))
        XCTAssertNotNil(try DffRunMetadataStore.load(from: bundleBURL))
        XCTAssertEqual(try rawCaptureFileHashes(in: bundleAURL), hashesA)
        XCTAssertEqual(try rawCaptureFileHashes(in: bundleBURL), hashesB)

        // Cancellation test across multiple queued bundles.
        let manyBundles = (0..<6).map { idx in
            SavedSceneBundle(
                id: "scene_cancel_\(idx)",
                url: idx.isMultiple(of: 2) ? bundleAURL : bundleBURL,
                createdAt: Date(),
                captureMode: .singleSession,
                frameCount: 24
            )
        }
        let batchTask = Task { @MainActor in
            await coordinator.rerunDffBatch(for: manyBundles, overrideDirectory: overrideDir)
        }
        while coordinator.batchDffProgress == nil {
            await Task.yield()
        }
        coordinator.cancelBatchDff()
        let cancelledSummary = await batchTask.value
        XCTAssertTrue(cancelledSummary.wasCancelled)
        XCTAssertLessThan(cancelledSummary.outcomes.count, manyBundles.count)
    }

    func testDiopterBandCoverageAndTargetBandGuidanceAboveLidarFloor() {
        // Near: >= 1.0 D (~0.70-1.0 m); Mid: 0.5-1.0 D (1.0-2.0 m); Far: 0.2-0.5 D (2.0-5.0 m)
        let invDiopters: [Double] = [
            1.33, // 0.75 m -> Near
            1.00, // 1.00 m -> Near
            0.80, // 1.25 m -> Mid
            0.50, // 2.00 m -> Mid
            0.40, // 2.50 m -> Far
            0.25, // 4.00 m -> Far
            0.10, // > 5.0 m -> outside
            .nan
        ]
        let coverage = DiopterBandCoverage.compute(from: invDiopters)
        XCTAssertEqual(coverage.nearCount, 2)
        XCTAssertEqual(coverage.midCount, 2)
        XCTAssertEqual(coverage.farCount, 2)
        XCTAssertEqual(coverage.totalCount, 6)

        XCTAssertTrue(CalibrationTargetBand.near.distanceHint.contains("0.75"))
        XCTAssertTrue(CalibrationTargetBand.near.diopterHint.contains("1.0"))
        XCTAssertTrue(CalibrationTargetBand.near.guidanceText.contains("0.70"))
    }

    private func rawCaptureFileHashes(in bundleURL: URL) throws -> [String: String] {
        let fm = FileManager.default
        var hashes: [String: String] = [:]
        let topLevel = ["metadata.json", "rgb_reference.png", "lidar_depth.bin", "lidar_confidence.bin"]
        for rel in topLevel {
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

    // MARK: - Helpers

    private func readRGBA8Bytes(from cgImage: CGImage) throws -> [UInt8] {
        let width = cgImage.width
        let height = cgImage.height
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue
        try bytes.withUnsafeMutableBytes { raw in
            guard let ctx = CGContext(
                data: raw.baseAddress,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: width * 4,
                space: colorSpace,
                bitmapInfo: bitmapInfo
            ) else {
                throw XCTSkip("Failed to create CGContext for RGBA verification")
            }
            ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
        }
        return bytes
    }

    private func makePatternBGRAPixelBuffer(
        width: Int,
        height: Int,
        shiftX: Int,
        shiftY: Int,
        lowTexture: Bool
    ) throws -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_32BGRA,
            nil,
            &pb
        )
        XCTAssertEqual(status, kCVReturnSuccess)
        let buffer = try XCTUnwrap(pb)

        CVPixelBufferLockBaseAddress(buffer, [])
        let base = try XCTUnwrap(CVPixelBufferGetBaseAddress(buffer))
        let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
        for y in 0..<height {
            let row = base.advanced(by: y * bytesPerRow).assumingMemoryBound(to: UInt8.self)
            for x in 0..<width {
                let v: UInt8
                if lowTexture {
                    v = 128
                } else {
                    let sx = Float(x - shiftX)
                    let sy = Float(y - shiftY)
                    let val = 128.0 + 90.0 * sin(sx * 0.25) * cos(sy * 0.22)
                    v = UInt8(min(max(val, 0), 255))
                }
                row[x * 4 + 0] = v
                row[x * 4 + 1] = v
                row[x * 4 + 2] = v
                row[x * 4 + 3] = 255
            }
        }
        CVPixelBufferUnlockBaseAddress(buffer, [])
        return buffer
    }

    private func makeTestCalibration() -> CalibrationLUT {
        CalibrationLUT(
            schemaVersion: "1.0",
            deviceModel: "iPhone 13 Pro",
            machineId: "iPhone14,2",
            cameraPosition: "back_wide",
            focusOperator: "modified_laplacian",
            filterMode: "guided",
            workingResolution: [64, 48],
            modelType: "affine_inv_depth",
            coefficients: .init(a: -15.7034, b: 13.0861, c: 0),
            domain: .init(
                uMin: 0,
                uMax: 1,
                minDepthM: 0.25,
                maxDepthM: 5.0,
                minDiopter: 0.2,
                maxDiopter: 4.0
            ),
            breathingPrior: .init(slope: -0.082, intercept: 1.058)
        )
    }
}
