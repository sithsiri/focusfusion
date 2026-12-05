import CoreVideo
import Foundation
import Metal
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

    // MARK: - Helpers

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
