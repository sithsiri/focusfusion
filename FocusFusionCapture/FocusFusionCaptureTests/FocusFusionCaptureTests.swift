import AVFoundation
import CoreVideo
import simd
import XCTest
@testable import FocusFusionCapture

final class FocusFusionCaptureTests: XCTestCase {
    func testDiopterScheduleUsesCalibrationAndClampsToItsRange() throws {
        let calibration = makeTestCalibration()
        let tooFew = try DiopterSchedule.build(frameCount: 4, calibration: calibration)
        XCTAssertEqual(tooFew.count, 10)

        let tooMany = try DiopterSchedule.build(frameCount: 25, calibration: calibration)
        XCTAssertEqual(tooMany.count, 24)
        XCTAssertEqual(try DiopterSchedule.build(frameCount: 10, calibration: calibration).count, 10)
        XCTAssertEqual(try DiopterSchedule.build(frameCount: 12, calibration: calibration).count, 12)
        XCTAssertEqual(try DiopterSchedule.build(frameCount: 24, calibration: calibration).count, 24)

        let steps = try DiopterSchedule.build(
            frameCount: 12,
            nearDiopter: 4.0,
            farDiopter: 0.2,
            calibration: calibration
        )
        XCTAssertEqual(steps.count, 12)
        XCTAssertEqual(steps.first?.targetDiopter ?? -1, 4.0, accuracy: 1e-6)
        XCTAssertEqual(steps.last?.targetDiopter ?? -1, 0.4, accuracy: 1e-6)

        let expectedStep = (4.0 - 0.4) / 11.0
        for i in 1..<steps.count {
            XCTAssertEqual(steps[i - 1].targetDiopter - steps[i].targetDiopter, expectedStep, accuracy: 1e-6)
            XCTAssertGreaterThan(steps[i].lensPosition, steps[i - 1].lensPosition)
            XCTAssertGreaterThanOrEqual(steps[i].lensPosition, 0.1)
            XCTAssertLessThanOrEqual(steps[i].lensPosition, 1.0)
        }
        XCTAssertEqual(steps.first?.lensPosition ?? -1, 0.1, accuracy: 1e-6)
        XCTAssertEqual(steps.last?.lensPosition ?? -1, 1.0, accuracy: 1e-6)
    }

    func testDiopterScheduleRejectsMissingCalibrationAndChecksCompatibility() {
        XCTAssertThrowsError(try DiopterSchedule.build(calibration: nil))
        let calibration = makeTestCalibration()
        XCTAssertTrue(calibration.isCompatible(machineId: "iPhone14,2", cameraPosition: "back_wide"))
        XCTAssertFalse(calibration.isCompatible(machineId: "iPhone15,2", cameraPosition: "back_wide"))
        XCTAssertFalse(calibration.isCompatible(machineId: "iPhone14,2", cameraPosition: "other"))
    }

    func testCalibrationCameraPositionMatchesCaptureDevice() {
        XCTAssertEqual(
            CameraSessionCoordinator.calibrationCameraPosition(for: .builtInWideAngleCamera),
            "back_wide"
        )
        XCTAssertEqual(
            CameraSessionCoordinator.calibrationCameraPosition(for: .builtInLiDARDepthCamera),
            "back_wide"
        )
        XCTAssertEqual(
            CameraSessionCoordinator.calibrationCameraPosition(for: .builtInTrueDepthCamera),
            "other"
        )
    }

    func testSweepExposurePolicyCapsDurationAndCompensatesISO() throws {
        let exposure = try SweepExposurePolicy.limited(
            durationSeconds: 1.0 / 15.0,
            iso: 100,
            minimumDurationSeconds: 1.0 / 1000.0,
            maximumSupportedDurationSeconds: 1.0 / 2.0,
            minimumISO: 32,
            maximumISO: 1600
        )
        XCTAssertEqual(exposure.durationSeconds, 1.0 / 30.0, accuracy: 1e-8)
        XCTAssertEqual(exposure.iso, 200, accuracy: 1e-8)
    }

    func testSweepExposurePolicyUsesFastestSupportedDurationAndClampsISO() throws {
        let exposure = try SweepExposurePolicy.limited(
            durationSeconds: 0.1,
            iso: 800,
            minimumDurationSeconds: 0.05,
            maximumSupportedDurationSeconds: 0.2,
            minimumISO: 100,
            maximumISO: 1000
        )
        XCTAssertEqual(exposure.durationSeconds, 0.05, accuracy: 1e-8)
        XCTAssertEqual(exposure.iso, 1000, accuracy: 1e-8)

        let alreadyFast = try SweepExposurePolicy.limited(
            durationSeconds: 0.01,
            iso: 50,
            minimumDurationSeconds: 0.001,
            maximumSupportedDurationSeconds: 0.2,
            minimumISO: 100,
            maximumISO: 800
        )
        XCTAssertEqual(alreadyFast.durationSeconds, 0.01, accuracy: 1e-8)
        XCTAssertEqual(alreadyFast.iso, 100, accuracy: 1e-8)
    }

    func testCapabilityProbeEvaluationAndModeSelection() {
        XCTAssertTrue(CapabilityProbe.evaluateLensMovement(targets: [0.1, 0.5, 0.9], observed: [0.11, 0.50, 0.89]))
        XCTAssertFalse(CapabilityProbe.evaluateLensMovement(targets: [0.1, 0.5, 0.9], observed: [0.5, 0.5, 0.5]))
        XCTAssertFalse(CapabilityProbe.evaluateLensMovement(targets: [0.1, 0.5, 0.9], observed: [0.1, 0.11, 0.12]))

        XCTAssertEqual(
            CapabilityProbe.selectCaptureMode(supportsLockedFocus: true, lensPositionMoved: true, concurrentDepthActive: true),
            .singleSession
        )
        XCTAssertEqual(
            CapabilityProbe.selectCaptureMode(supportsLockedFocus: true, lensPositionMoved: false, concurrentDepthActive: true),
            .sequentialHandoff
        )
        XCTAssertEqual(
            CapabilityProbe.selectCaptureMode(supportsLockedFocus: false, lensPositionMoved: true, concurrentDepthActive: true),
            .sequentialHandoff
        )
        XCTAssertEqual(
            CapabilityProbe.selectCaptureMode(supportsLockedFocus: true, lensPositionMoved: true, concurrentDepthActive: false),
            .sequentialHandoff
        )
    }

    func testTimedDeviceCallbackCompletesAndTimesOutCleanly() async throws {
        try await CapabilityProbe.runTimedDeviceCallback(timeoutNs: 500_000_000, operation: "immediate") { completion in
            completion()
        }

        do {
            try await CapabilityProbe.runTimedDeviceCallback(timeoutNs: 100_000_000, operation: "stalled") { _ in
                // Intentionally never invoke completion to simulate a dropped AVFoundation callback.
            }
            XCTFail("Expected stalled callback to time out")
        } catch let error as CaptureError {
            guard case .sessionConfigurationFailed(let detail) = error else {
                XCTFail("Unexpected CaptureError: \(error)")
                return
            }
            XCTAssertTrue(detail.contains("timed out"))
        }
    }

    func testIntrinsicsRowMajorOrdering() {
        let matrix = simd_float3x3(columns: (
            SIMD3<Float>(1000, 0, 0),
            SIMD3<Float>(0, 1005, 0),
            SIMD3<Float>(640, 480, 1)
        ))
        let rowMajor = CameraIntrinsicsMetadata.rowMajorArray(from: matrix)
        XCTAssertEqual(rowMajor, [1000, 0, 640, 0, 1005, 480, 0, 0, 1])
    }

    func testDepthBufferConverterHandlesPaddingAndConfidence() throws {
        let width = 4
        let height = 3
        var pixelBuffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_DepthFloat32,
            nil,
            &pixelBuffer
        )
        XCTAssertEqual(status, kCVReturnSuccess)
        let pb = try XCTUnwrap(pixelBuffer)

        CVPixelBufferLockBaseAddress(pb, [])
        let base = try XCTUnwrap(CVPixelBufferGetBaseAddress(pb))
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pb)
        let values: [[Float32]] = [
            [1.0, 2.0, .nan, 0.0],
            [0.5, -1.0, 3.25, .infinity],
            [1.5, 2.5, 3.5, 4.5]
        ]
        for r in 0..<height {
            let rowPtr = base.advanced(by: r * bytesPerRow).assumingMemoryBound(to: Float32.self)
            for c in 0..<width {
                rowPtr[c] = values[r][c]
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, [])

        let converted = try DepthBufferConverter.convertPixelBuffer(
            pb,
            quality: .high,
            qualityString: "high",
            accuracyString: "absolute",
            isFiltered: false
        )

        XCTAssertEqual(converted.width, width)
        XCTAssertEqual(converted.height, height)
        XCTAssertEqual(converted.depthData.count, width * height * 4)
        XCTAssertEqual(converted.confidenceData.count, width * height)

        let confBytes = [UInt8](converted.confidenceData)
        XCTAssertEqual(confBytes, [
            2, 2, 0, 0,
            2, 0, 2, 0,
            2, 2, 2, 2
        ])

        let firstFloatBits = converted.depthData.withUnsafeBytes { raw in
            UInt32(littleEndian: raw.load(fromByteOffset: 0, as: UInt32.self))
        }
        XCTAssertEqual(Float32(bitPattern: firstFloatBits), 1.0, accuracy: 1e-6)
    }

    func testDepthBufferConverterRotate90ClockwiseAndIntrinsics() throws {
        let width = 3
        let height = 2
        var pixelBuffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_DepthFloat32,
            nil,
            &pixelBuffer
        )
        XCTAssertEqual(status, kCVReturnSuccess)
        let pb = try XCTUnwrap(pixelBuffer)

        CVPixelBufferLockBaseAddress(pb, [])
        let base = try XCTUnwrap(CVPixelBufferGetBaseAddress(pb))
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pb)
        let values: [[Float32]] = [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0]
        ]
        for r in 0..<height {
            let rowPtr = base.advanced(by: r * bytesPerRow).assumingMemoryBound(to: Float32.self)
            for c in 0..<width {
                rowPtr[c] = values[r][c]
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, [])

        let converted = try DepthBufferConverter.convertPixelBuffer(
            pb,
            quality: .high,
            qualityString: "high",
            accuracyString: "absolute",
            isFiltered: false
        )
        let rotated = DepthBufferConverter.rotate90Clockwise(converted)
        XCTAssertEqual(rotated.width, 2)
        XCTAssertEqual(rotated.height, 3)

        let rotatedDepths: [Float32] = rotated.depthData.withUnsafeBytes { raw in
            let ptr = raw.assumingMemoryBound(to: UInt32.self)
            return (0..<(rotated.width * rotated.height)).map { Float32(bitPattern: UInt32(littleEndian: ptr[$0])) }
        }
        XCTAssertEqual(rotatedDepths, [4.0, 1.0, 5.0, 2.0, 6.0, 3.0])

        let intrinsics = simd_float3x3(columns: (
            SIMD3<Float>(3000, 0, 0),
            SIMD3<Float>(0, 3010, 0),
            SIMD3<Float>(2000, 1500, 1)
        ))
        let rotIntr = DepthBufferConverter.rotateIntrinsics90Clockwise(
            intrinsics,
            referenceWidth: 4032,
            referenceHeight: 3024
        )
        XCTAssertEqual(rotIntr.columns.0.x, 3010, accuracy: 1e-4)
        XCTAssertEqual(rotIntr.columns.1.y, 3000, accuracy: 1e-4)
        XCTAssertEqual(rotIntr.columns.2.x, 1524, accuracy: 1e-4)
        XCTAssertEqual(rotIntr.columns.2.y, 2000, accuracy: 1e-4)
    }

    func testCalibrationLUTOrientedWorkingResolution() {
        let lut = makeTestCalibration()
        XCTAssertEqual(lut.orientedWorkingResolution(forWidth: 1560, height: 1170).width, 640)
        XCTAssertEqual(lut.orientedWorkingResolution(forWidth: 1560, height: 1170).height, 480)
        XCTAssertEqual(lut.orientedWorkingResolution(forWidth: 1170, height: 1560).width, 480)
        XCTAssertEqual(lut.orientedWorkingResolution(forWidth: 1170, height: 1560).height, 640)
    }

    func testSceneBundleWriterAtomicOutput() throws {
        let fm = FileManager.default
        let tempContainer = fm.temporaryDirectory.appendingPathComponent("ff_test_\(UUID().uuidString)", isDirectory: true)
        let docsRoot = tempContainer.appendingPathComponent("Documents", isDirectory: true)
        let stagingRoot = tempContainer.appendingPathComponent("Staging", isDirectory: true)
        try fm.createDirectory(at: stagingRoot, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tempContainer) }

        let rgbWidth = 16
        let rgbHeight = 12
        let depthWidth = 8
        let depthHeight = 6

        let steps = try DiopterSchedule.build(
            frameCount: 10,
            nearDiopter: 4.0,
            farDiopter: 0.2,
            calibration: makeTestCalibration()
        )
        let wb = LockedWhiteBalanceMetadata(redGain: 1.5, greenGain: 1.0, blueGain: 1.8)
        let exp = LockedExposureMetadata(durationSeconds: 0.016, iso: 100)
        let intrinsics = simd_float3x3(columns: (
            SIMD3<Float>(100, 0, 0),
            SIMD3<Float>(0, 100, 0),
            SIMD3<Float>(8, 6, 1)
        ))

        let frames: [CapturedRGBFrame] = try steps.map { step in
            let pb = try makeSolidBGRAPixelBuffer(width: rgbWidth, height: rgbHeight, value: UInt8(step.frameIndex * 20))
            return CapturedRGBFrame(
                frameIndex: step.frameIndex,
                lensPosition: step.lensPosition,
                actualLensPosition: step.lensPosition,
                targetDiopter: step.targetDiopter,
                timestampNs: Int64(1_000_000_000 + step.frameIndex * 50_000_000),
                exposureDurationSeconds: exp.durationSeconds,
                iso: exp.iso,
                whiteBalanceGains: wb,
                pixelBuffer: pb,
                intrinsics: intrinsics
            )
        }

        let depthCount = depthWidth * depthHeight
        var depthData = Data(count: depthCount * 4)
        depthData.withUnsafeMutableBytes { raw in
            let dst = raw.assumingMemoryBound(to: UInt32.self)
            for i in 0..<depthCount {
                dst[i] = Float32(1.25).bitPattern.littleEndian
            }
        }
        let confData = Data(repeating: 2, count: depthCount)
        let refPB = try makeSolidBGRAPixelBuffer(width: rgbWidth, height: rgbHeight, value: 128)

        let lidarSnap = CapturedLidarSnapshot(
            depthData: depthData,
            confidenceData: confData,
            width: depthWidth,
            height: depthHeight,
            confidenceSource: .depthDataQualityMapped,
            depthQuality: "high",
            depthAccuracy: "absolute",
            isFiltered: false,
            timestampNs: 2_000_000_000,
            lidarIntrinsics: intrinsics,
            lidarReferenceDimensions: [rgbWidth, rgbHeight],
            referencePixelBuffer: refPB,
            referenceTimestampNs: 1_990_000_000,
            referenceIntrinsics: intrinsics
        )

        let input = SceneBundleWriteInput(
            sceneId: "scene_20261202_120000_test01",
            createdAt: Date(),
            device: DeviceMetadata(model: "iPhone 13 Pro", machineId: "iPhone14,2", osVersion: "17.0", ramBytes: 6_000_000_000),
            probe: ProbeMetadata(
                lidarDeviceSupportsLockedFocus: true,
                lidarLensPositionMoved: true,
                concurrentDepthActive: true,
                notes: "unit test"
            ),
            captureMode: .singleSession,
            handoffDurationMs: nil,
            diopterRange: [4.0, 0.2],
            lockedExposure: exp,
            lockedWhiteBalance: wb,
            frames: frames,
            lidarSnapshot: lidarSnap
        )

        let saved = try SceneBundleWriter.writeBundle(input, destinationRoot: docsRoot, temporaryRoot: stagingRoot)
        XCTAssertEqual(saved.id, "scene_20261202_120000_test01")
        XCTAssertTrue(fm.fileExists(atPath: saved.url.appendingPathComponent("metadata.json").path))
        XCTAssertTrue(fm.fileExists(atPath: saved.url.appendingPathComponent("rgb_reference.png").path))
        XCTAssertTrue(fm.fileExists(atPath: saved.url.appendingPathComponent("lidar_depth.bin").path))
        XCTAssertTrue(fm.fileExists(atPath: saved.url.appendingPathComponent("lidar_confidence.bin").path))
        XCTAssertEqual(try fm.contentsOfDirectory(atPath: stagingRoot.path), [])

        let metadataRaw = try String(contentsOf: saved.url.appendingPathComponent("metadata.json"), encoding: .utf8)
        XCTAssertTrue(metadataRaw.contains("\"schema_version\" : \"1.0\""))
        XCTAssertTrue(metadataRaw.contains("\"handoff_duration_ms\" : null"))
    }

    @MainActor
    func testOnDeviceHardwareProbeAndCapture() async throws {
        guard AVCaptureDevice.default(.builtInLiDARDepthCamera, for: .video, position: .back) != nil else {
            throw XCTSkip("Requires physical iPhone with builtInLiDARDepthCamera")
        }

        let authStatus = AVCaptureDevice.authorizationStatus(for: .video)
        print("[HW_TEST] Camera authorizationStatus rawValue=\(authStatus.rawValue)")
        if authStatus == .denied || authStatus == .restricted {
            throw XCTSkip("Camera permission denied or restricted on device")
        }

        let coordinator = CameraSessionCoordinator()
        await coordinator.start()

        print("[HW_TEST] After start: phase=\(coordinator.phase.statusLabel)")
        for line in coordinator.logMessages {
            print("[HW_TEST_LOG] \(line)")
        }

        if let probe = coordinator.probeDiagnostics {
            print("[HW_TEST] Probe supportsLockedMode=\(probe.supportsLockedMode) supportsCustomLensPosition=\(probe.supportsCustomLensPosition) targets=\(probe.probeTargets) observed=\(probe.observedLensPositions) depthCallbacks=\(probe.depthCallbacksObserved) moved=\(probe.lidarLensPositionMoved) concurrentDepth=\(probe.concurrentDepthActive) selectedMode=\(probe.selectedMode.rawValue)")
        } else {
            XCTFail("Expected probeDiagnostics after coordinator.start(), phase=\(coordinator.phase.statusLabel)")
            return
        }

        XCTAssertEqual(coordinator.phase, .ready, "Expected coordinator.phase == .ready, got \(coordinator.phase.statusLabel)")

        coordinator.triggerCapture()
        let deadline = Date().addingTimeInterval(45)
        var sawBusy = false
        while Date() < deadline {
            if coordinator.phase.isBusy {
                sawBusy = true
            } else if sawBusy {
                break
            }
            try await Task.sleep(nanoseconds: 100_000_000)
        }

        print("[HW_TEST] After capture: phase=\(coordinator.phase.statusLabel)")
        for line in coordinator.logMessages {
            print("[HW_TEST_LOG_AFTER] \(line)")
        }

        XCTAssertEqual(coordinator.phase, .ready, "Expected capture to finish in .ready, got \(coordinator.phase.statusLabel)")
        let saved = try XCTUnwrap(coordinator.lastSavedBundle)
        print("[HW_TEST] Saved bundle id=\(saved.id) path=\(saved.url.path) mode=\(saved.captureMode?.rawValue ?? "nil") frames=\(saved.frameCount ?? -1)")
    }

    func testCalibrationLUTLoadActiveOverrideCompatibilityFallbackAndReset() throws {
        let fm = FileManager.default
        let tmpDir = fm.temporaryDirectory.appendingPathComponent("lut_active_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpDir) }

        // 1. No override -> bundled default
        XCTAssertEqual(
            CalibrationLUT.activeSource(machineId: "iPhone14,2", cameraPosition: "back_wide", overrideDirectory: tmpDir),
            .bundledDefault
        )
        let bundled = try XCTUnwrap(
            CalibrationLUT.loadActive(machineId: "iPhone14,2", cameraPosition: "back_wide", overrideDirectory: tmpDir)
        )
        XCTAssertEqual(bundled.machineId, "iPhone14,2")

        // 2. Compatible user override takes precedence and round-trips fitDiagnostics + createdAtIso8601
        let overrideLUT = CalibrationLUT(
            schemaVersion: "1.0",
            deviceModel: "iPhone 13 Pro",
            machineId: "iPhone14,2",
            cameraPosition: "back_wide",
            focusOperator: "modified_laplacian",
            filterMode: "guided",
            workingResolution: [640, 480],
            modelType: "affine_inv_depth",
            coefficients: .init(a: -14.2, b: 12.1, c: 0.0),
            domain: .init(uMin: 0.0, uMax: 1.0, minDepthM: 0.25, maxDepthM: 5.0, minDiopter: 0.2, maxDiopter: 4.0),
            breathingPrior: .init(slope: -0.08, intercept: 1.05),
            fitDiagnostics: .init(
                method: "huber_unbiased",
                sampleCountRaw: 1200,
                sampleCountBalanced: 800,
                sampleCountFiltered: 790,
                scenesUsed: ["scene_test_01"],
                r2Diopter: 0.96,
                rmseDiopter: 0.08,
                rmseMeters: 0.19,
                absRel: 0.07,
                isMonotonic: true
            ),
            createdAtIso8601: "2026-12-06T00:00:00.000Z"
        )
        let savedURL = try CalibrationLUT.saveActive(overrideLUT, to: tmpDir)
        XCTAssertEqual(savedURL, CalibrationLUT.userOverrideURL(in: tmpDir))
        XCTAssertEqual(
            CalibrationLUT.activeSource(machineId: "iPhone14,2", cameraPosition: "back_wide", overrideDirectory: tmpDir),
            .userOverride
        )
        let loadedOverride = try XCTUnwrap(
            CalibrationLUT.loadActive(machineId: "iPhone14,2", cameraPosition: "back_wide", overrideDirectory: tmpDir)
        )
        XCTAssertEqual(loadedOverride.coefficients.a, -14.2, accuracy: 1e-6)
        XCTAssertEqual(loadedOverride.fitDiagnostics?.r2Diopter ?? -1, 0.96, accuracy: 1e-6)
        XCTAssertEqual(loadedOverride.createdAtIso8601, "2026-12-06T00:00:00.000Z")

        // 3. Incompatible override falls back to bundled default (or nil when no bundled default matches)
        let incompatibleLUT = CalibrationLUT(
            schemaVersion: "1.0",
            deviceModel: "iPhone 14 Pro",
            machineId: "iPhone15,2",
            cameraPosition: "back_wide",
            focusOperator: "modified_laplacian",
            filterMode: "guided",
            workingResolution: [640, 480],
            modelType: "affine_inv_depth",
            coefficients: .init(a: -10.0, b: 9.0, c: 0.0),
            domain: .init(uMin: 0.0, uMax: 1.0, minDepthM: 0.25, maxDepthM: 5.0, minDiopter: 0.2, maxDiopter: 4.0),
            breathingPrior: .init(slope: -0.08, intercept: 1.05)
        )
        try CalibrationLUT.saveActive(incompatibleLUT, to: tmpDir)
        XCTAssertEqual(
            CalibrationLUT.activeSource(machineId: "iPhone14,2", cameraPosition: "back_wide", overrideDirectory: tmpDir),
            .bundledDefault
        )
        XCTAssertEqual(
            CalibrationLUT.activeSource(machineId: "iPhone16,1", cameraPosition: "back_wide", overrideDirectory: tmpDir),
            .none
        )
        XCTAssertNil(
            CalibrationLUT.loadActive(machineId: "iPhone16,1", cameraPosition: "back_wide", overrideDirectory: tmpDir)
        )

        // 4. Corrupt override JSON falls back to bundled default
        try Data("{corrupt".utf8).write(to: CalibrationLUT.userOverrideURL(in: tmpDir), options: .atomic)
        XCTAssertEqual(
            CalibrationLUT.activeSource(machineId: "iPhone14,2", cameraPosition: "back_wide", overrideDirectory: tmpDir),
            .bundledDefault
        )

        // 5. Reset removes override cleanly
        try CalibrationLUT.saveActive(overrideLUT, to: tmpDir)
        try CalibrationLUT.resetActive(in: tmpDir)
        XCTAssertFalse(fm.fileExists(atPath: CalibrationLUT.userOverrideURL(in: tmpDir).path))
        XCTAssertEqual(
            CalibrationLUT.activeSource(machineId: "iPhone14,2", cameraPosition: "back_wide", overrideDirectory: tmpDir),
            .bundledDefault
        )
    }

    func testDiopterScheduleBuildActiveAndCalibrationSweep() throws {
        let fm = FileManager.default
        let tmpDir = fm.temporaryDirectory.appendingPathComponent("sched_active_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpDir) }

        let custom = CalibrationLUT(
            schemaVersion: "1.0",
            deviceModel: "iPhone 13 Pro",
            machineId: "iPhone14,2",
            cameraPosition: "back_wide",
            focusOperator: "modified_laplacian",
            filterMode: "guided",
            workingResolution: [640, 480],
            modelType: "affine_inv_depth",
            coefficients: .init(a: -5.0, b: 5.5, c: 0.0),
            domain: .init(uMin: 0.1, uMax: 0.9, minDepthM: 0.2, maxDepthM: 1.0, minDiopter: 1.0, maxDiopter: 5.0),
            breathingPrior: .init(slope: -0.08, intercept: 1.0)
        )
        try CalibrationLUT.saveActive(custom, to: tmpDir)

        let activeSteps = try DiopterSchedule.buildActive(
            frameCount: 12,
            nearDiopter: 4.0,
            farDiopter: 1.5,
            machineId: "iPhone14,2",
            cameraPosition: "back_wide",
            overrideDirectory: tmpDir
        )
        XCTAssertEqual(activeSteps.count, 12)
        // 4.0 D -> (4.0 - 5.5) / -5.0 = 0.30; 1.5 D -> (1.5 - 5.5) / -5.0 = 0.80
        XCTAssertEqual(try XCTUnwrap(activeSteps.first).lensPosition, 0.30, accuracy: 1e-5)
        XCTAssertEqual(try XCTUnwrap(activeSteps.last).lensPosition, 0.80, accuracy: 1e-5)

        // Calibration sweep without any LUT
        let rawSweep = try DiopterSchedule.buildCalibrationSweep(frameCount: 24, uMin: 0.0, uMax: 1.0)
        XCTAssertEqual(rawSweep.count, 24)
        XCTAssertEqual(try XCTUnwrap(rawSweep.first).lensPosition, 0.0, accuracy: 1e-6)
        XCTAssertEqual(try XCTUnwrap(rawSweep.last).lensPosition, 1.0, accuracy: 1e-6)
        for i in 1..<rawSweep.count {
            XCTAssertGreaterThan(rawSweep[i].lensPosition, rawSweep[i - 1].lensPosition)
        }
        XCTAssertEqual(try DiopterSchedule.buildCalibrationSweep(frameCount: 4).count, 10)
        XCTAssertEqual(try DiopterSchedule.buildCalibrationSweep(frameCount: 30).count, 24)
        XCTAssertThrowsError(try DiopterSchedule.buildCalibrationSweep(frameCount: 12, uMin: 0.8, uMax: 0.2))
    }

    func testMetalDffPipelineAutomaticActiveLUTResolution() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable in test host")
        }
        let testBundle = Bundle(for: FocusFusionCaptureTests.self)
        guard let fixturesURL = testBundle.url(forResource: "Fixtures", withExtension: nil) else {
            throw XCTSkip("Parity fixtures not bundled")
        }
        let sceneURL = fixturesURL.appendingPathComponent("scene_20261204_000300_par01", isDirectory: true)

        let fm = FileManager.default
        let tmpRoot = fm.temporaryDirectory.appendingPathComponent("auto_lut_\(UUID().uuidString)", isDirectory: true)
        let bundleCopy = tmpRoot.appendingPathComponent("scene_copy", isDirectory: true)
        let overrideDir = tmpRoot.appendingPathComponent("docs", isDirectory: true)
        try fm.createDirectory(at: overrideDir, withIntermediateDirectories: true)
        try fm.copyItem(at: sceneURL, to: bundleCopy)
        defer { try? fm.removeItem(at: tmpRoot) }

        let customLUT = CalibrationLUT(
            schemaVersion: "1.0",
            deviceModel: "iPhone 13 Pro",
            machineId: "iPhone14,2",
            cameraPosition: "back_wide",
            focusOperator: "modified_laplacian",
            filterMode: "guided",
            workingResolution: [160, 120],
            modelType: "affine_inv_depth",
            coefficients: .init(a: -10.0, b: 9.0, c: 0.0),
            domain: .init(uMin: 0.0, uMax: 1.0, minDepthM: 0.25, maxDepthM: 5.0, minDiopter: 0.2, maxDiopter: 4.0),
            breathingPrior: .init(slope: -0.08, intercept: 1.06)
        )
        try CalibrationLUT.saveActive(customLUT, to: overrideDir)

        let pipeline = try MetalDffPipeline()
        var cfg = DffRuntimeConfig()
        cfg.guidedRadius = 6
        cfg.refinementRadius = 4

        let autoOut = try pipeline.processSceneBundle(
            at: bundleCopy,
            overrideDirectory: overrideDir,
            config: cfg
        )
        let autoDepth = try DffDepthBinary.read(from: autoOut.dffDepthURL, width: 160, height: 120)

        let explicitURL = tmpRoot.appendingPathComponent("explicit.bin")
        _ = try pipeline.processSceneBundle(
            at: bundleCopy,
            lut: customLUT,
            destinationURL: explicitURL,
            config: cfg
        )
        let explicitDepth = try DffDepthBinary.read(from: explicitURL, width: 160, height: 120)

        for i in autoDepth.indices {
            XCTAssertEqual(autoDepth[i], explicitDepth[i], accuracy: 1e-5)
        }

        // Remove override -> falls back to bundled default
        try CalibrationLUT.resetActive(in: overrideDir)
        let fallbackOut = try pipeline.processSceneBundle(
            at: bundleCopy,
            overrideDirectory: overrideDir,
            config: cfg
        )
        let fallbackDepth = try DffDepthBinary.read(from: fallbackOut.dffDepthURL, width: 160, height: 120)
        // Bundled default has a=-15.74 vs custom a=-10.0 so median depth differs noticeably
        let maxDiff = zip(autoDepth, fallbackDepth).map { abs($0 - $1) }.max() ?? 0
        XCTAssertGreaterThan(maxDiff, 0.05)
    }

    private func makeTestCalibration() -> CalibrationLUT {
        CalibrationLUT(
            schemaVersion: "1.0",
            deviceModel: "iPhone 13 Pro",
            machineId: "iPhone14,2",
            cameraPosition: "back_wide",
            focusOperator: "modified_laplacian",
            filterMode: "guided",
            workingResolution: [640, 480],
            modelType: "affine_inv_depth",
            coefficients: .init(a: -4.0, b: 4.4, c: 0.0),
            domain: .init(
                uMin: 0.1,
                uMax: 1.0,
                minDepthM: 0.25,
                maxDepthM: 2.5,
                minDiopter: 0.4,
                maxDiopter: 4.0
            ),
            breathingPrior: .init(slope: -0.08, intercept: 1.0)
        )
    }

    private func makeSolidBGRAPixelBuffer(width: Int, height: Int, value: UInt8) throws -> CVPixelBuffer {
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
        for r in 0..<height {
            let row = base.advanced(by: r * bytesPerRow).assumingMemoryBound(to: UInt8.self)
            for c in 0..<width {
                row[c * 4 + 0] = value
                row[c * 4 + 1] = value
                row[c * 4 + 2] = value
                row[c * 4 + 3] = 255
            }
        }
        CVPixelBufferUnlockBaseAddress(buffer, [])
        return buffer
    }
}
