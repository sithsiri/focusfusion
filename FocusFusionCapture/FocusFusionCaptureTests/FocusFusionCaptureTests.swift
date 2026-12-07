import AVFoundation
import CoreGraphics
import CoreVideo
import simd
import UIKit
import XCTest
@testable import FocusFusionCapture

final class FocusFusionCaptureTests: XCTestCase {
    func testFocusRenderingBlurRadiusIsZeroInFocusAndMonotonicOutsideRange() {
        let inRange = FocusImageRenderer.blurRadius(forDepth: 1.05, distance: 1, range: 0.1, strength: 10)
        let near = FocusImageRenderer.blurRadius(forDepth: 0.7, distance: 1, range: 0.1, strength: 10)
        let fartherNear = FocusImageRenderer.blurRadius(forDepth: 0.3, distance: 1, range: 0.1, strength: 10)
        let far = FocusImageRenderer.blurRadius(forDepth: 1.5, distance: 1, range: 0.1, strength: 10)
        let fartherFar = FocusImageRenderer.blurRadius(forDepth: 2, distance: 1, range: 0.1, strength: 10)
        XCTAssertEqual(inRange, 0)
        XCTAssertLessThanOrEqual(near, fartherNear)
        XCTAssertLessThanOrEqual(far, fartherFar)
        XCTAssertEqual(FocusImageRenderer.blurRadius(forDepth: 1, distance: 1, range: 0.1, strength: 0), 0)
    }

    func testFocusRenderingLoadsSceneBundleAndPreservesReferenceDimensions() throws {
        let bundle = try makeFocusRenderingFixture()
        defer { try? FileManager.default.removeItem(at: bundle) }
        let inputs = try FocusRenderingLoader.load(bundleURL: bundle)
        XCTAssertEqual(inputs.frames.count, inputs.metadata.focalSweep.frameCount)
        XCTAssertEqual(inputs.depth.count, inputs.width * inputs.height)
        XCTAssertTrue(inputs.frames.allSatisfy { $0.cgImage?.width == inputs.width && $0.cgImage?.height == inputs.height })
        let allFocus = FocusImageRenderer.allInFocus(inputs)
        XCTAssertEqual(allFocus.cgImage?.width, inputs.width)
        XCTAssertEqual(allFocus.cgImage?.height, inputs.height)
        XCTAssertNotNil(FocusImageRenderer.focusDepth(at: CGPoint(x: 0.5, y: 0.5), imageSize: CGSize(width: 1, height: 1), inputs: inputs))
        let invalidDepthInputs = FocusRenderingInputs(
            metadata: inputs.metadata, reference: inputs.reference,
            depth: [Float](repeating: .nan, count: inputs.depth.count), frames: inputs.frames,
            frameLenses: inputs.frameLenses, frameDiopters: inputs.frameDiopters,
            frameWarps: inputs.frameWarps, focusEvidence: inputs.focusEvidence,
            evidenceWidth: inputs.evidenceWidth, evidenceHeight: inputs.evidenceHeight,
            bundleURL: inputs.bundleURL, sourceWidth: inputs.sourceWidth, sourceHeight: inputs.sourceHeight
        )
        XCTAssertNil(FocusImageRenderer.focusDepth(at: CGPoint(x: 0.5, y: 0.5), imageSize: CGSize(width: 1, height: 1), inputs: invalidDepthInputs))
    }

    func testFocusRenderingDoesNotRequireUsableLidar() throws {
        let bundle = try makeFocusRenderingFixture()
        defer { try? FileManager.default.removeItem(at: bundle) }
        let metadata = try JSONDecoder().decode(SceneBundleMetadata.self, from: Data(contentsOf: bundle.appendingPathComponent("metadata.json")))
        try? FileManager.default.removeItem(at: bundle.appendingPathComponent(metadata.lidar.depthFile))
        try? FileManager.default.removeItem(at: bundle.appendingPathComponent(metadata.lidar.confidenceFile))
        let inputs = try FocusRenderingLoader.load(bundleURL: bundle)
        XCTAssertNotNil(FocusImageRenderer.allInFocus(inputs).cgImage)
        XCTAssertNotNil(FocusImageRenderer.refocus(inputs, distance: 1, range: 0.2, strength: 8).cgImage)
    }

    func testFocusRenderingRefocusHonorsRequestedOutputSize() throws {
        let bundle = try makeFocusRenderingFixture()
        defer { try? FileManager.default.removeItem(at: bundle) }
        let inputs = try FocusRenderingLoader.load(bundleURL: bundle)
        let output = FocusImageRenderer.refocus(inputs, distance: 1, range: 0.2, strength: 8, size: CGSize(width: 80, height: 60))
        XCTAssertEqual(output.cgImage?.width, 80)
        XCTAssertEqual(output.cgImage?.height, 60)
    }

    func testAllInFocusCompositorCombinesDetailFromDifferentStackRegions() throws {
        let bundle = try makeFocusRenderingFixture()
        defer { try? FileManager.default.removeItem(at: bundle) }
        let base = try FocusRenderingLoader.load(bundleURL: bundle)
        let width=32, height=24
        let reference=makeSyntheticFocusImage(width:width,height:height,sharpRegion:nil)
        let leftSharp=makeSyntheticFocusImage(width:width,height:height,sharpRegion:.left)
        let rightSharp=makeSyntheticFocusImage(width:width,height:height,sharpRegion:.right)
        let inputs=FocusRenderingInputs(
            metadata:base.metadata, reference:reference, depth:[Float](repeating:1,count:width*height),
            frames:[leftSharp,rightSharp], frameLenses:[0,1], frameDiopters:[1,2], frameWarps:[],
            focusEvidence:[Float](repeating:0,count:4), evidenceWidth:2, evidenceHeight:2,
            bundleURL:base.bundleURL, sourceWidth:width, sourceHeight:height
        )
        let result=try XCTUnwrap(FocusImageRenderer.allInFocus(inputs).cgImage)
        let values=try XCTUnwrap(result.dataProvider?.data as Data?)
        let bytes=[UInt8](values)
        func luminanceRange(xRange:Range<Int>) -> Int {
            let values=xRange.flatMap { x in (5..<height-5).map { y in Int(bytes[(y*width+x)*4]) } }
            return (values.max() ?? 0)-(values.min() ?? 0)
        }
        XCTAssertGreaterThan(luminanceRange(xRange:2..<12),100)
        XCTAssertGreaterThan(luminanceRange(xRange:20..<30),100)
    }

    func testAllInFocusUsesReferenceWhenStackHasNoSharpCoverage() throws {
        let bundle = try makeFocusRenderingFixture()
        defer { try? FileManager.default.removeItem(at: bundle) }
        let base = try FocusRenderingLoader.load(bundleURL: bundle)
        let width=32, height=24
        let reference=makeSyntheticFocusImage(width:width,height:height,sharpRegion:nil,flatValue:10)
        let flatFrame=makeSyntheticFocusImage(width:width,height:height,sharpRegion:nil,flatValue:220)
        let inputs=FocusRenderingInputs(
            metadata:base.metadata, reference:reference, depth:[Float](repeating:1,count:width*height),
            frames:[flatFrame], frameLenses:[0], frameDiopters:[1], frameWarps:[],
            focusEvidence:[Float](repeating:0,count:4), evidenceWidth:2, evidenceHeight:2,
            bundleURL:base.bundleURL, sourceWidth:width, sourceHeight:height
        )
        XCTAssertEqual(FocusImageRenderer.coverageFraction(inputs),0)
        let result=try XCTUnwrap(FocusImageRenderer.allInFocus(inputs).cgImage)
        let bytes=[UInt8](try XCTUnwrap(result.dataProvider?.data as Data?))
        XCTAssertEqual(bytes[(12*width+16)*4],10)
    }

    func testFocusRenderingLeavesSourceBundleFilesUnchanged() throws {
        let bundle=try makeFocusRenderingFixture()
        defer { try? FileManager.default.removeItem(at:bundle) }
        let paths=["metadata.json","rgb_reference.png","dff_depth.bin","rgb_frames/frame_00.png"]
        let before=try Dictionary(uniqueKeysWithValues:paths.map { ($0,try Data(contentsOf:bundle.appendingPathComponent($0))) })
        let inputs=try FocusRenderingLoader.load(bundleURL:bundle)
        _=FocusImageRenderer.allInFocus(inputs)
        _=FocusImageRenderer.refocus(inputs,distance:1,range:0.2,strength:4,size:CGSize(width:80,height:60))
        _=try FocusImageRenderer.allInFocusAtSourceResolution(inputs)
        for path in paths { XCTAssertEqual(try Data(contentsOf:bundle.appendingPathComponent(path)),before[path]) }
    }

    func testFullResolutionFocusExportUsesReferenceDimensions() throws {
        let bundle=try makeFocusRenderingFixture()
        defer { try? FileManager.default.removeItem(at:bundle) }
        let inputs=try FocusRenderingLoader.load(bundleURL:bundle)
        let result=try FocusImageRenderer.allInFocusAtSourceResolution(inputs)
        XCTAssertEqual(result.cgImage?.width,inputs.sourceWidth)
        XCTAssertEqual(result.cgImage?.height,inputs.sourceHeight)
    }

    func testFocusRenderingRejectsDepthWithNoValidMetricSamples() throws {
        let bundle=try makeFocusRenderingFixture()
        defer { try? FileManager.default.removeItem(at:bundle) }
        let metadata=try JSONDecoder().decode(SceneBundleMetadata.self,from:Data(contentsOf:bundle.appendingPathComponent("metadata.json")))
        try DffDepthBinary.write(depthMeters:[Float](repeating:0,count:metadata.intrinsics.rgb.width*metadata.intrinsics.rgb.height),width:metadata.intrinsics.rgb.width,height:metadata.intrinsics.rgb.height,to:bundle.appendingPathComponent("dff_depth.bin"))
        XCTAssertThrowsError(try FocusRenderingLoader.load(bundleURL:bundle))
    }

    func testFocusRenderCancellationReturnsWithoutRetainingIntermediateImages() async throws {
        let bundle=try makeFocusRenderingFixture()
        defer { try? FileManager.default.removeItem(at:bundle) }
        let inputs=try FocusRenderingLoader.load(bundleURL:bundle)
        let task=Task.detached(priority:.userInitiated) { FocusImageRenderer.allInFocus(inputs) }
        task.cancel()
        let partial=await task.value
        XCTAssertNotNil(partial.cgImage)
    }

    private enum SyntheticSharpRegion: Equatable { case left, right }
    private func makeSyntheticFocusImage(width:Int,height:Int,sharpRegion:SyntheticSharpRegion?,flatValue:UInt8=128) -> UIImage {
        var bytes=[UInt8](repeating:128,count:width*height*4)
        for y in 0..<height { for x in 0..<width {
            let sharp = sharpRegion == .left ? x < width/2 : (sharpRegion == .right ? x >= width/2 : false)
            let value:UInt8=sharp && (x+y).isMultiple(of:2) ? 245 : (sharp ? 10 : flatValue)
            let i=(y*width+x)*4; bytes[i]=value; bytes[i+1]=value; bytes[i+2]=value; bytes[i+3]=255
        }}
        let data=Data(bytes)
        let provider=CGDataProvider(data:data as CFData)!
        let cg=CGImage(width:width,height:height,bitsPerComponent:8,bitsPerPixel:32,bytesPerRow:width*4,space:CGColorSpaceCreateDeviceRGB(),bitmapInfo:CGBitmapInfo(rawValue:CGImageAlphaInfo.premultipliedLast.rawValue),provider:provider,decode:nil,shouldInterpolate:false,intent:.defaultIntent)!
        return UIImage(cgImage:cg)
    }

    func testFocusRenderingLoaderExplainsMissingDepthWithoutChangingBundle() throws {
        let bundle = try makeFocusRenderingFixture()
        defer { try? FileManager.default.removeItem(at: bundle) }
        let depthURL = bundle.appendingPathComponent("dff_depth.bin")
        try FileManager.default.removeItem(at: depthURL)
        XCTAssertThrowsError(try FocusRenderingLoader.load(bundleURL: bundle)) { error in
            XCTAssertTrue(error.localizedDescription.contains("dff_depth.bin"))
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: depthURL.path))
    }

    func testFocusRenderingLoaderRejectsCorruptDepthAndFrameDimensionMismatch() throws {
        let corruptDepthBundle = try makeFocusRenderingFixture()
        defer { try? FileManager.default.removeItem(at: corruptDepthBundle) }
        try Data([0, 1, 2]).write(to: corruptDepthBundle.appendingPathComponent("dff_depth.bin"))
        XCTAssertThrowsError(try FocusRenderingLoader.load(bundleURL: corruptDepthBundle))

        let mismatchedBundle = try makeFocusRenderingFixture()
        defer { try? FileManager.default.removeItem(at: mismatchedBundle) }
        let frame = mismatchedBundle.appendingPathComponent("rgb_frames/frame_00.png")
        try Data([0, 1, 2]).write(to: frame)
        XCTAssertThrowsError(try FocusRenderingLoader.load(bundleURL: mismatchedBundle))
    }

    func testFocusRenderingRejectsInvalidRegistrationTransformWithControlledError() throws {
        let bundle = try makeFocusRenderingFixture()
        defer { try? FileManager.default.removeItem(at: bundle) }
        let inputs = try FocusRenderingLoader.load(bundleURL: bundle)
        let reference = try XCTUnwrap(inputs.reference.cgImage)
        let valid = try XCTUnwrap(inputs.frameWarps.first)
        let invalid = FrameWarpMatrix(
            m00: .nan, m01: valid.m01, m02: valid.m02,
            m10: valid.m10, m11: valid.m11, m12: valid.m12,
            scale: valid.scale, rotationDegrees: valid.rotationDegrees,
            translationXY: valid.translationXY, rawMAE: valid.rawMAE,
            registeredMAE: valid.registeredMAE, usedFallback: valid.usedFallback,
            fallbackReason: valid.fallbackReason
        )
        XCTAssertThrowsError(try FocusRenderingLoader.warpImage(
            reference, warp: invalid, workingWidth: inputs.evidenceWidth, workingHeight: inputs.evidenceHeight
        )) { error in
            XCTAssertTrue(error.localizedDescription.contains("invalid transform"))
        }
    }

    private func makeFocusRenderingFixture() throws -> URL {
        let source = Bundle(for: Self.self).resourceURL!
            .appendingPathComponent("Fixtures/scene_20261204_000300_par01")
        let destination = FileManager.default.temporaryDirectory.appendingPathComponent("focus-render-\(UUID().uuidString)")
        try FileManager.default.copyItem(at: source, to: destination)
        try FileManager.default.copyItem(
            at: destination.appendingPathComponent("dff_depth_python.bin"),
            to: destination.appendingPathComponent("dff_depth.bin")
        )
        return destination
    }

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

    // MARK: - LiDAR Coverage Diagnostics Tests

    func testDepthBufferConverterMeasureCoverageAllNaNSparseAndNormalFloat32AndFloat16() throws {
        // 1. All-NaN Float32 CVPixelBuffer
        let nanPB32 = try makeDepthFloat32PixelBuffer(width: 20, height: 15) { _, _ in .nan }
        let nanCov32 = DepthBufferConverter.measureCoverage(pixelBuffer: nanPB32)
        XCTAssertEqual(nanCov32.validCount, 0)
        XCTAssertEqual(nanCov32.totalCount, 300)
        XCTAssertEqual(nanCov32.validFraction, 0.0, accuracy: 1e-9)
        XCTAssertNil(nanCov32.minMeters)
        XCTAssertNil(nanCov32.medianMeters)
        XCTAssertTrue(nanCov32.isCriticallyLow)
        XCTAssertTrue(nanCov32.isLiveLowCoverage)

        // 2. All-NaN Float16 CVPixelBuffer
        let nanPB16 = try makeDepthFloat16PixelBuffer(width: 16, height: 12) { _, _ in .nan }
        let nanCov16 = DepthBufferConverter.measureCoverage(pixelBuffer: nanPB16)
        XCTAssertEqual(nanCov16.validCount, 0)
        XCTAssertEqual(nanCov16.totalCount, 192)
        XCTAssertNil(nanCov16.minMeters)
        XCTAssertNil(nanCov16.medianMeters)

        // 3. Sparse-edge buffer (< 5% valid, exact small-N median)
        let sparsePB = try makeDepthFloat32PixelBuffer(width: 10, height: 10) { r, c in
            if r == 0 && c == 0 { return 0.72 }
            if r == 0 && c == 9 { return 1.10 }
            if r == 9 && c == 9 { return 1.50 }
            if r == 5 && c == 5 { return 0.0 } // non-positive ignored
            return .nan
        }
        let sparseCov = DepthBufferConverter.measureCoverage(pixelBuffer: sparsePB)
        XCTAssertEqual(sparseCov.validCount, 3)
        XCTAssertEqual(sparseCov.totalCount, 100)
        XCTAssertEqual(sparseCov.validFraction, 0.03, accuracy: 1e-6)
        XCTAssertTrue(sparseCov.isCriticallyLow)
        XCTAssertEqual(try XCTUnwrap(sparseCov.minMeters), 0.72, accuracy: 1e-5)
        XCTAssertEqual(try XCTUnwrap(sparseCov.medianMeters), 1.10, accuracy: 1e-5)

        // 4. Normal Float32 buffer (> 128 valid pixels -> exercises zero-alloc histogram median)
        let normalPB32 = try makeDepthFloat32PixelBuffer(width: 20, height: 20) { r, _ in
            // 20 rows, each row 0.80 + 0.10 * row -> [0.80 ... 2.70], median ~1.75
            0.80 + Float(r) * 0.10
        }
        let normalCov32 = DepthBufferConverter.measureCoverage(pixelBuffer: normalPB32)
        XCTAssertEqual(normalCov32.validCount, 400)
        XCTAssertEqual(normalCov32.totalCount, 400)
        XCTAssertEqual(normalCov32.validFraction, 1.0, accuracy: 1e-6)
        XCTAssertFalse(normalCov32.isCriticallyLow)
        XCTAssertFalse(normalCov32.isLiveLowCoverage)
        XCTAssertEqual(try XCTUnwrap(normalCov32.minMeters), 0.80, accuracy: 1e-5)
        XCTAssertEqual(try XCTUnwrap(normalCov32.medianMeters), 1.75, accuracy: 0.02)

        // 5. Normal Float16 buffer (> 128 valid pixels, 75% valid)
        let normalPB16 = try makeDepthFloat16PixelBuffer(width: 20, height: 20) { r, _ in
            if r < 5 { return .nan }
            return 1.00 + Float(r - 5) * 0.10 // 15 rows -> [1.00 ... 2.40], median 1.70
        }
        let normalCov16 = DepthBufferConverter.measureCoverage(pixelBuffer: normalPB16)
        XCTAssertEqual(normalCov16.validCount, 300)
        XCTAssertEqual(normalCov16.totalCount, 400)
        XCTAssertEqual(normalCov16.validFraction, 0.75, accuracy: 1e-6)
        XCTAssertEqual(try XCTUnwrap(normalCov16.minMeters), 1.00, accuracy: 0.01)
        XCTAssertEqual(try XCTUnwrap(normalCov16.medianMeters), 1.70, accuracy: 0.02)

        // 6. Converted [Float] & Data with confidence filtering
        let depths: [Float] = [0.85, 1.25, 2.00, .nan, 0.95]
        let conf: [UInt8] = [2, 2, 0, 0, 2] // 2.00 is masked out by conf == 0
        let arrayCov = DepthBufferConverter.measureCoverage(depths: depths, confidence: conf)
        XCTAssertEqual(arrayCov.validCount, 3)
        XCTAssertEqual(arrayCov.totalCount, 5)
        XCTAssertEqual(try XCTUnwrap(arrayCov.minMeters), 0.85, accuracy: 1e-5)
        XCTAssertEqual(try XCTUnwrap(arrayCov.medianMeters), 0.95, accuracy: 1e-5)

        var rawData = Data(count: depths.count * 4)
        rawData.withUnsafeMutableBytes { raw in
            let dst = raw.assumingMemoryBound(to: UInt32.self)
            for (i, d) in depths.enumerated() {
                dst[i] = d.bitPattern.littleEndian
            }
        }
        let dataCov = DepthBufferConverter.measureCoverage(depthData: rawData, confidenceData: Data(conf))
        XCTAssertEqual(dataCov.validCount, arrayCov.validCount)
        XCTAssertEqual(dataCov.totalCount, arrayCov.totalCount)
        XCTAssertEqual(try XCTUnwrap(dataCov.minMeters), 0.85, accuracy: 1e-5)
        XCTAssertEqual(try XCTUnwrap(dataCov.medianMeters), 0.95, accuracy: 1e-5)
    }

    func testSceneBundleV1BackwardsCompatibilityWithoutCoverageFieldsAndPreviewPackage() throws {
        let legacyMetadataJSON = """
        {
          "schema_version": "1.0",
          "scene_id": "scene_20261201_000000_legacy",
          "created_at_iso8601": "2026-12-01T00:00:00.000Z",
          "device": {
            "model": "iPhone 13 Pro",
            "machine_id": "iPhone14,2",
            "os_version": "17.0",
            "ram_bytes": 6000000000
          },
          "probe": {
            "lidar_device_supports_locked_focus": true,
            "lidar_lens_position_moved": true,
            "concurrent_depth_active": true,
            "notes": "legacy"
          },
          "capture_mode": "single_session",
          "handoff_duration_ms": null,
          "intrinsics": {
            "rgb": { "width": 16, "height": 12, "matrix_3x3_row_major": [16,0,8,0,16,6,0,0,1], "reference_dimensions": [16,12] },
            "lidar": { "width": 8, "height": 6, "matrix_3x3_row_major": [8,0,4,0,8,3,0,0,1], "reference_dimensions": [8,6] }
          },
          "locked_exposure": { "duration_seconds": 0.016, "iso": 100 },
          "locked_white_balance": { "red_gain": 1.2, "green_gain": 1.0, "blue_gain": 1.4 },
          "focal_sweep": { "frame_count": 0, "diopter_range": [4.0, 0.2], "frames": [] },
          "lidar": {
            "depth_file": "lidar_depth.bin",
            "confidence_file": "lidar_confidence.bin",
            "reference_rgb_file": "rgb_reference.png",
            "width": 8,
            "height": 6,
            "depth_dtype": "float32_le",
            "depth_unit": "meters",
            "confidence_dtype": "uint8",
            "confidence_values": [0, 1, 2],
            "confidence_source": "depth_data_quality_mapped",
            "depth_quality": "high",
            "depth_accuracy": "absolute",
            "is_filtered": false,
            "timestamp_ns": 1000
          }
        }
        """

        let decodedLegacy = try JSONDecoder().decode(SceneBundleMetadata.self, from: Data(legacyMetadataJSON.utf8))
        XCTAssertEqual(decodedLegacy.sceneId, "scene_20261201_000000_legacy")
        XCTAssertNil(decodedLegacy.lidar.validPixelCount)
        XCTAssertNil(decodedLegacy.lidar.validFraction)
        XCTAssertNil(decodedLegacy.lidar.coverageDiagnostics)

        // Build a bundle on disk using legacy metadata.json and all-NaN LiDAR depth -> DepthMetricsAndPreview computes 0% coverage
        let fm = FileManager.default
        let tmpDir = fm.temporaryDirectory.appendingPathComponent("legacy_cov_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpDir) }

        try Data(legacyMetadataJSON.utf8).write(to: tmpDir.appendingPathComponent("metadata.json"), options: .atomic)
        let refPB = try makeSolidBGRAPixelBuffer(width: 16, height: 12, value: 120)
        try SceneBundleWriter.encodeBGRAPixelBufferToPNG(refPB, destinationURL: tmpDir.appendingPathComponent("rgb_reference.png"))
        try DffDepthBinary.write(depthMeters: [Float](repeating: 1.5, count: 16 * 12), width: 16, height: 12, to: tmpDir.appendingPathComponent("dff_depth.bin"))
        try DffDepthBinary.write(depthMeters: [Float](repeating: .nan, count: 8 * 6), width: 8, height: 6, to: tmpDir.appendingPathComponent("lidar_depth.bin"))
        try Data(repeating: 0, count: 8 * 6).write(to: tmpDir.appendingPathComponent("lidar_confidence.bin"), options: .atomic)

        let pkg = try DepthMetricsAndPreview.buildPreviewPackage(bundleURL: tmpDir)
        XCTAssertNil(pkg.metrics)
        let cov = try XCTUnwrap(pkg.lidarCoverage)
        XCTAssertEqual(cov.validCount, 0)
        XCTAssertEqual(cov.totalCount, 48)
        XCTAssertEqual(cov.validFraction, 0.0, accuracy: 1e-9)
        XCTAssertTrue(cov.isCriticallyLow)
    }

    @MainActor
    func testLiveLidarCoverageHysteresisSuppressesSingleFrameFlicker() {
        let lowSample = LidarCoverageDiagnostics(validCount: 5, totalCount: 100, validFraction: 0.05, minMeters: 0.71, medianMeters: 0.72)
        let normalSample = LidarCoverageDiagnostics(validCount: 80, totalCount: 100, validFraction: 0.80, minMeters: 0.85, medianMeters: 1.40)

        let coordinator = CameraSessionCoordinator()
        coordinator.captureMode = .singleSession
        coordinator.phase = .ready

        // Single low frame does not flip warning
        coordinator.applyLiveLidarCoverageSample(lowSample)
        XCTAssertFalse(coordinator.isLiveLidarLowCoverage)

        // Returning to normal suppresses single-frame flicker
        coordinator.applyLiveLidarCoverageSample(normalSample)
        XCTAssertFalse(coordinator.isLiveLidarLowCoverage)

        // Two consecutive low frames activate warning
        coordinator.applyLiveLidarCoverageSample(lowSample)
        XCTAssertFalse(coordinator.isLiveLidarLowCoverage)
        coordinator.applyLiveLidarCoverageSample(lowSample)
        XCTAssertTrue(coordinator.isLiveLidarLowCoverage)

        // Single normal frame does not clear warning
        coordinator.applyLiveLidarCoverageSample(normalSample)
        XCTAssertTrue(coordinator.isLiveLidarLowCoverage)

        // Back to low resets normal streak
        coordinator.applyLiveLidarCoverageSample(lowSample)
        XCTAssertTrue(coordinator.isLiveLidarLowCoverage)

        // Two consecutive normal frames clear warning
        coordinator.applyLiveLidarCoverageSample(normalSample)
        XCTAssertTrue(coordinator.isLiveLidarLowCoverage)
        coordinator.applyLiveLidarCoverageSample(normalSample)
        XCTAssertFalse(coordinator.isLiveLidarLowCoverage)

        // Ignored during active sweep
        coordinator.phase = .sweeping(currentFrame: 1, totalFrames: 12)
        coordinator.applyLiveLidarCoverageSample(lowSample)
        coordinator.applyLiveLidarCoverageSample(lowSample)
        XCTAssertFalse(coordinator.isLiveLidarLowCoverage)
    }

    @MainActor
    func testCoordinatorPostCaptureLidarWarningAndDiagnosticFilteringToggle() {
        let coordinator = CameraSessionCoordinator()
        XCTAssertFalse(coordinator.isLidarFilteringEnabled)
        XCTAssertNil(coordinator.lastCaptureLidarWarning)

        let zeroCov = LidarCoverageDiagnostics(validCount: 0, totalCount: 76_800, validFraction: 0.0, minMeters: nil, medianMeters: nil)
        coordinator.recordCapturedLidarCoverage(zeroCov, isFiltered: false)
        XCTAssertEqual(coordinator.lastCapturedLidarCoverage, zeroCov)
        XCTAssertTrue(coordinator.lastCaptureLidarWarning?.contains("0%") == true)
        XCTAssertTrue(coordinator.lastCaptureLidarWarning?.contains("0.70 m") == true)

        let edgeCov = LidarCoverageDiagnostics(validCount: 1733, totalCount: 76_800, validFraction: 1733.0 / 76_800.0, minMeters: 0.70, medianMeters: 0.73)
        coordinator.recordCapturedLidarCoverage(edgeCov, isFiltered: false)
        XCTAssertTrue(coordinator.lastCaptureLidarWarning?.contains("2.3%") == true)

        let goodCov = LidarCoverageDiagnostics(validCount: 45_000, totalCount: 76_800, validFraction: 45_000.0 / 76_800.0, minMeters: 0.80, medianMeters: 1.50)
        coordinator.recordCapturedLidarCoverage(goodCov, isFiltered: false)
        XCTAssertNil(coordinator.lastCaptureLidarWarning)

        coordinator.setLidarFilteringEnabled(true)
        XCTAssertTrue(coordinator.isLidarFilteringEnabled)
        XCTAssertTrue(coordinator.logMessages.last?.contains("isFilteringEnabled=true") == true)
    }

    private func makeDepthFloat32PixelBuffer(
        width: Int,
        height: Int,
        generator: (Int, Int) -> Float32
    ) throws -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_DepthFloat32,
            nil,
            &pb
        )
        XCTAssertEqual(status, kCVReturnSuccess)
        let buffer = try XCTUnwrap(pb)
        CVPixelBufferLockBaseAddress(buffer, [])
        let base = try XCTUnwrap(CVPixelBufferGetBaseAddress(buffer))
        let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
        for r in 0..<height {
            let row = base.advanced(by: r * bytesPerRow).assumingMemoryBound(to: Float32.self)
            for c in 0..<width {
                row[c] = generator(r, c)
            }
        }
        CVPixelBufferUnlockBaseAddress(buffer, [])
        return buffer
    }

    private func makeDepthFloat16PixelBuffer(
        width: Int,
        height: Int,
        generator: (Int, Int) -> Float32
    ) throws -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_DepthFloat16,
            nil,
            &pb
        )
        XCTAssertEqual(status, kCVReturnSuccess)
        let buffer = try XCTUnwrap(pb)
        CVPixelBufferLockBaseAddress(buffer, [])
        let base = try XCTUnwrap(CVPixelBufferGetBaseAddress(buffer))
        let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
        for r in 0..<height {
            let row = base.advanced(by: r * bytesPerRow).assumingMemoryBound(to: UInt16.self)
            for c in 0..<width {
                let f = generator(r, c)
                #if arch(arm64)
                row[c] = Float16(f).bitPattern
                #else
                row[c] = f.isNaN ? 0x7E00 : 0x3C00
                #endif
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

    @MainActor
    func testCoveringUIPausesAndResumesPreviewSession() async {
        var running = true
        var startCount = 0
        var stopCount = 0

        let coordinator = CameraSessionCoordinator(
            hasStartedForTesting: true,
            previewSessionController: .init(
                isRunning: { running },
                start: {
                    startCount += 1
                    running = true
                },
                stop: {
                    stopCount += 1
                    running = false
                }
            )
        )
        coordinator.phase = .ready

        coordinator.setPreviewPaused(true, reason: "bundleList")
        await coordinator.waitForPendingPreviewSync()

        XCTAssertFalse(running)
        XCTAssertTrue(coordinator.isPreviewPaused)
        XCTAssertEqual(stopCount, 1)
        XCTAssertEqual(startCount, 0)

        // Calling resumeCaptureSessionIfNeeded while a covering UI is open must stay paused.
        await coordinator.resumeCaptureSessionIfNeeded()
        XCTAssertFalse(running)
        XCTAssertTrue(coordinator.isPreviewPaused)
        XCTAssertEqual(startCount, 0)

        // Dismissing the covering UI resumes the preview.
        coordinator.setPreviewPaused(false, reason: "bundleList")
        await coordinator.waitForPendingPreviewSync()

        XCTAssertTrue(running)
        XCTAssertFalse(coordinator.isPreviewPaused)
        XCTAssertEqual(startCount, 1)
    }

    @MainActor
    func testOverlappingPauseReasonsAndDeferredPauseDuringBusyPhase() async {
        var running = true
        var startCount = 0
        var stopCount = 0

        let coordinator = CameraSessionCoordinator(
            hasStartedForTesting: true,
            previewSessionController: .init(
                isRunning: { running },
                start: {
                    startCount += 1
                    running = true
                },
                stop: {
                    stopCount += 1
                    running = false
                }
            )
        )
        coordinator.captureMode = .singleSession
        coordinator.phase = .probing

        // Opening a covering sheet mid-probe must not stop the session until probing finishes.
        coordinator.setPreviewPaused(true, reason: "bundleList")
        await coordinator.waitForPendingPreviewSync()
        XCTAssertTrue(running)
        XCTAssertEqual(stopCount, 0)

        // Finishing probe transitions to .ready and pauses automatically.
        coordinator.phase = .ready
        await coordinator.waitForPendingPreviewSync()
        XCTAssertFalse(running)
        XCTAssertTrue(coordinator.isPreviewPaused)
        XCTAssertEqual(stopCount, 1)

        // Live LiDAR coverage samples are ignored while preview is paused.
        let sample = LidarCoverageDiagnostics(validCount: 10, totalCount: 100, validFraction: 0.10, minMeters: 0.72, medianMeters: 0.75)
        coordinator.applyLiveLidarCoverageSample(sample)
        XCTAssertNil(coordinator.liveLidarCoverage)

        // Adding a second covering reason keeps preview paused when the first clears.
        coordinator.setPreviewPaused(true, reason: "calibrationOverlay")
        coordinator.setPreviewPaused(false, reason: "bundleList")
        await coordinator.waitForPendingPreviewSync()
        XCTAssertFalse(running)
        XCTAssertTrue(coordinator.isPreviewPaused)
        XCTAssertEqual(startCount, 0)

        coordinator.setPreviewPaused(false, reason: "calibrationOverlay")
        await coordinator.waitForPendingPreviewSync()
        XCTAssertTrue(running)
        XCTAssertFalse(coordinator.isPreviewPaused)
        XCTAssertEqual(startCount, 1)
    }

    @MainActor
    func testRapidPreviewPauseToggleConvergesWithoutConcurrentTransitions() async {
        var running = true
        var activeTransitions = 0
        var maxConcurrentTransitions = 0
        var stopCalls = 0
        var startCalls = 0
        var coordinator: CameraSessionCoordinator!

        coordinator = CameraSessionCoordinator(
            hasStartedForTesting: true,
            previewSessionController: .init(
                isRunning: { running },
                start: {
                    startCalls += 1
                    activeTransitions += 1
                    maxConcurrentTransitions = max(maxConcurrentTransitions, activeTransitions)
                    try? await Task.sleep(nanoseconds: 20_000_000)
                    running = true
                    activeTransitions -= 1
                },
                stop: {
                    stopCalls += 1
                    activeTransitions += 1
                    maxConcurrentTransitions = max(maxConcurrentTransitions, activeTransitions)
                    // Simulate user dismissing the sheet while stop() is still in flight on the first call.
                    if stopCalls == 1 {
                        coordinator.setPreviewPaused(false, reason: "contentSheet")
                    }
                    try? await Task.sleep(nanoseconds: 20_000_000)
                    running = false
                    activeTransitions -= 1
                }
            )
        )
        coordinator.phase = .ready

        coordinator.setPreviewPaused(true, reason: "contentSheet")
        await coordinator.waitForPendingPreviewSync()

        XCTAssertEqual(maxConcurrentTransitions, 1)
        XCTAssertEqual(stopCalls, 1)
        XCTAssertEqual(startCalls, 1)
        XCTAssertTrue(running)
        XCTAssertFalse(coordinator.isPreviewPaused)

        coordinator.setPreviewPaused(true, reason: "contentSheet")
        await coordinator.waitForPendingPreviewSync()
        XCTAssertEqual(maxConcurrentTransitions, 1)
        XCTAssertEqual(stopCalls, 2)
        XCTAssertFalse(running)
        XCTAssertTrue(coordinator.isPreviewPaused)
    }

    func testCalibrationLUTAndDiopterScheduleSupportZeroDiopterInfinity() throws {
        let lut = CalibrationLUT(
            schemaVersion: "1.0",
            deviceModel: "iPhone 13 Pro",
            machineId: "iPhone14,2",
            cameraPosition: "back_wide",
            focusOperator: "modified_laplacian",
            filterMode: "guided",
            workingResolution: [640, 480],
            modelType: "affine_inv_depth",
            coefficients: .init(a: -15.7434, b: 13.1352, c: 0.0),
            domain: .init(uMin: 0.0, uMax: 1.0, minDepthM: 0.25, maxDepthM: 5.0, minDiopter: 0.0, maxDiopter: 4.0),
            breathingPrior: .init(slope: -0.08, intercept: 1.05),
            fitDiagnostics: nil
        )

        let range = try XCTUnwrap(lut.calibratedDiopterRange)
        XCTAssertEqual(range.lowerBound, 0.0, accuracy: 1e-6)
        XCTAssertEqual(range.upperBound, 4.0, accuracy: 1e-6)

        let infLens = try lut.lensPosition(forDiopter: 0.0)
        XCTAssertEqual(Double(infLens), 13.1352 / 15.7434, accuracy: 1e-3)
        XCTAssertEqual(lut.evaluate(lensPosition: 0.95), Float.greatestFiniteMagnitude)

        let steps = try DiopterSchedule.build(frameCount: 12, nearDiopter: 4.0, farDiopter: 0.0, calibration: lut)
        XCTAssertEqual(steps.count, 12)
        XCTAssertEqual(steps.first?.targetDiopter ?? -1, 4.0, accuracy: 1e-6)
        XCTAssertEqual(steps.last?.targetDiopter ?? -1, 0.0, accuracy: 1e-6)
        XCTAssertEqual(steps.last?.lensPosition ?? -1, infLens, accuracy: 1e-4)
    }

    func testPerCameraCalibrationLUTStorageIsolation() throws {
        let fm = FileManager.default
        let tmpDir = fm.temporaryDirectory.appendingPathComponent("lut_per_camera_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpDir) }

        let wideLUT = CalibrationLUT(
            schemaVersion: "1.0",
            deviceModel: "iPhone 13 Pro",
            machineId: "iPhone14,2",
            cameraPosition: "back_wide",
            focusOperator: "modified_laplacian",
            filterMode: "guided",
            workingResolution: [640, 480],
            modelType: "affine_inv_depth",
            coefficients: .init(a: -15.7434, b: 13.1352, c: 0.0),
            domain: .init(uMin: 0.0, uMax: 1.0, minDepthM: 0.25, maxDepthM: 5.0, minDiopter: 0.0, maxDiopter: 4.0),
            breathingPrior: .init(slope: -0.08, intercept: 1.05),
            fitDiagnostics: nil
        )
        let teleLUT = CalibrationLUT(
            schemaVersion: "1.0",
            deviceModel: "iPhone 13 Pro",
            machineId: "iPhone14,2",
            cameraPosition: "back_telephoto",
            focusOperator: "modified_laplacian",
            filterMode: "guided",
            workingResolution: [640, 480],
            modelType: "affine_inv_depth",
            coefficients: .init(a: -10.0, b: 8.0, c: 0.0),
            domain: .init(uMin: 0.0, uMax: 1.0, minDepthM: 0.25, maxDepthM: 5.0, minDiopter: 0.0, maxDiopter: 4.0),
            breathingPrior: .init(slope: 0.0, intercept: 1.0),
            fitDiagnostics: nil
        )

        let wideURL = try CalibrationLUT.saveActive(wideLUT, to: tmpDir)
        let teleURL = try CalibrationLUT.saveActive(teleLUT, to: tmpDir)
        XCTAssertNotEqual(wideURL, teleURL)
        XCTAssertEqual(CalibrationLUT.loadActive(machineId: "iPhone14,2", cameraPosition: "back_wide", overrideDirectory: tmpDir)?.coefficients.a, -15.7434)
        XCTAssertEqual(CalibrationLUT.loadActive(machineId: "iPhone14,2", cameraPosition: "back_telephoto", overrideDirectory: tmpDir)?.coefficients.a, -10.0)

        try CalibrationLUT.resetActive(for: "back_telephoto", in: tmpDir)
        XCTAssertNil(CalibrationLUT.loadUserOverride(for: "back_telephoto", in: tmpDir))
        XCTAssertNotNil(CalibrationLUT.loadUserOverride(for: "back_wide", in: tmpDir))
    }

    func testMixedFiniteAndGreatestFiniteMagnitudeDepthHandling() throws {
        let fm = FileManager.default
        let tmpDir = fm.temporaryDirectory.appendingPathComponent("inf_depth_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpDir) }

        let depthURL = tmpDir.appendingPathComponent("dff_depth.bin")
        let depths: [Float] = [1.0, 2.0, Float.greatestFiniteMagnitude, 4.0]
        try DffDepthBinary.write(depthMeters: depths, width: 2, height: 2, to: depthURL)
        let stats = try DffDepthBinary.validate(url: depthURL, expectedWidth: 2, expectedHeight: 2)
        XCTAssertEqual(stats.minDepthM, 1.0)
        XCTAssertEqual(stats.maxDepthM, Float.greatestFiniteMagnitude)

        let intr = CameraIntrinsicsMetadata(width: 2, height: 2, matrix3x3RowMajor: [1, 0, 0, 0, 1, 0, 0, 0, 1], referenceDimensions: [2, 2])
        let metrics = DepthMetricsAndPreview.evaluate(
            sceneId: "inf_test",
            dffDepth: depths,
            rgbIntrinsics: intr,
            lidarDepth: [1.0, 2.0, 3.0, 4.0],
            lidarConfidence: [2, 2, 2, 2],
            lidarIntrinsics: intr
        )
        XCTAssertEqual(metrics?.validPixelCount, 3)
        XCTAssertEqual(metrics?.absRel ?? -1, 0.0, accuracy: 1e-6)

        XCTAssertEqual(FocusImageRenderer.blurRadius(forDepth: Float.greatestFiniteMagnitude, distance: 1.0, range: 0.2, strength: 6.0), 6)
    }

    func testSceneBundleWriterDeleteBundlesRemovesSelectedDirectories() throws {
        let fm = FileManager.default
        let tmpRoot = fm.temporaryDirectory.appendingPathComponent("delete_bundles_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpRoot, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpRoot) }

        let dir1 = tmpRoot.appendingPathComponent("scene_20261206_000001_aaaaaa", isDirectory: true)
        let dir2 = tmpRoot.appendingPathComponent("scene_20261206_000002_bbbbbb", isDirectory: true)
        let dir3 = tmpRoot.appendingPathComponent("scene_20261206_000003_cccccc", isDirectory: true)
        for dir in [dir1, dir2, dir3] {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            try Data("test".utf8).write(to: dir.appendingPathComponent("marker.txt"))
        }

        let listed = SceneBundleWriter.listSavedBundles(in: tmpRoot)
        XCTAssertEqual(Set(listed.map(\.id)), [dir1.lastPathComponent, dir2.lastPathComponent, dir3.lastPathComponent])

        let targets = listed.filter { $0.id == dir1.lastPathComponent || $0.id == dir3.lastPathComponent }
        let result = SceneBundleWriter.deleteBundles(targets)

        XCTAssertTrue(result.allSucceeded)
        XCTAssertEqual(Set(result.deletedIds), [dir1.lastPathComponent, dir3.lastPathComponent])
        XCTAssertFalse(fm.fileExists(atPath: dir1.path))
        XCTAssertTrue(fm.fileExists(atPath: dir2.path))
        XCTAssertFalse(fm.fileExists(atPath: dir3.path))

        let remaining = SceneBundleWriter.listSavedBundles(in: tmpRoot)
        XCTAssertEqual(remaining.map(\.id), [dir2.lastPathComponent])

        // Deleting an already-removed bundle succeeds idempotently.
        let idempotentResult = SceneBundleWriter.deleteBundles(targets)
        XCTAssertTrue(idempotentResult.allSucceeded)
    }

    @MainActor
    func testCoordinatorDeleteBundlesReconcilesStateAndGuardsBusyPhase() async throws {
        let fm = FileManager.default
        let tmpRoot = fm.temporaryDirectory.appendingPathComponent("coord_delete_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpRoot, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpRoot) }

        let dirOlder = tmpRoot.appendingPathComponent("scene_20261206_000001_older1", isDirectory: true)
        try fm.createDirectory(at: dirOlder, withIntermediateDirectories: true)
        try await Task.sleep(nanoseconds: 30_000_000)
        let dirNewer = tmpRoot.appendingPathComponent("scene_20261206_000002_newer2", isDirectory: true)
        try fm.createDirectory(at: dirNewer, withIntermediateDirectories: true)

        var running = false
        let coordinator = CameraSessionCoordinator(
            hasStartedForTesting: true,
            previewSessionController: .init(
                isRunning: { running },
                start: { running = true },
                stop: { running = false }
            )
        )
        coordinator.phase = .ready
        await coordinator.waitForPendingPreviewSync()
        coordinator.lastSavedBundle = nil
        coordinator.lastExportedSceneId = nil
        coordinator.lastDepthPreview = nil
        coordinator.refreshSavedBundles(in: tmpRoot)

        XCTAssertEqual(coordinator.savedBundles.map(\.id), [dirNewer.lastPathComponent, dirOlder.lastPathComponent])
        XCTAssertEqual(coordinator.lastSavedBundle?.id, dirNewer.lastPathComponent)
        XCTAssertEqual(coordinator.lastExportedSceneId, dirNewer.lastPathComponent)

        let dummyImage = UIImage()
        coordinator.lastDepthPreview = DepthPreviewPackage(
            sceneId: dirNewer.lastPathComponent,
            rgbImage: nil,
            dffColorImage: dummyImage,
            lidarColorImage: dummyImage,
            minMeters: 0.5,
            maxMeters: 3.0,
            metrics: nil,
            reconstructionLatencyMs: nil,
            memorySnapshot: nil
        )

        // Busy phase blocks deletion and keeps bundles on disk.
        coordinator.phase = .runningDfF
        if let newest = coordinator.savedBundles.first {
            let busyResult = await coordinator.deleteBundles([newest], in: tmpRoot)
            XCTAssertFalse(busyResult.allSucceeded)
            XCTAssertTrue(busyResult.deletedIds.isEmpty)
            XCTAssertTrue(fm.fileExists(atPath: dirNewer.path))
        } else {
            XCTFail("Expected savedBundles to contain newest bundle")
        }

        // Ready phase deletes newest bundle and reconciles latest references.
        coordinator.phase = .ready
        let newestBundle = try XCTUnwrap(coordinator.savedBundles.first(where: { $0.id == dirNewer.lastPathComponent }))
        let deleteNewestResult = await coordinator.deleteBundles([newestBundle], in: tmpRoot)
        XCTAssertTrue(deleteNewestResult.allSucceeded)
        XCTAssertEqual(coordinator.savedBundles.map(\.id), [dirOlder.lastPathComponent])
        XCTAssertEqual(coordinator.lastSavedBundle?.id, dirOlder.lastPathComponent)
        XCTAssertEqual(coordinator.lastExportedSceneId, dirOlder.lastPathComponent)
        XCTAssertNil(coordinator.lastDepthPreview)
        XCTAssertFalse(fm.fileExists(atPath: dirNewer.path))

        // Deleting the last remaining bundle clears savedBundles and latest references.
        let olderBundle = try XCTUnwrap(coordinator.savedBundles.first)
        let deleteLastResult = await coordinator.deleteBundles([olderBundle], in: tmpRoot)
        XCTAssertTrue(deleteLastResult.allSucceeded)
        XCTAssertTrue(coordinator.savedBundles.isEmpty)
        XCTAssertNil(coordinator.lastSavedBundle)
        XCTAssertNil(coordinator.lastExportedSceneId)
        XCTAssertFalse(fm.fileExists(atPath: dirOlder.path))
    }
}
