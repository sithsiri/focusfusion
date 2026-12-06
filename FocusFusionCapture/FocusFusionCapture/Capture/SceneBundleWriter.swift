import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
import UIKit
import UniformTypeIdentifiers
import simd

enum DeviceHardwareInfo {
    static func current() -> DeviceMetadata {
        let machineId = readMachineIdentifier()
        let modelName = humanReadableModel(for: machineId)
        let osVersion = ProcessInfo.processInfo.operatingSystemVersionString
        let ramBytes = ProcessInfo.processInfo.physicalMemory
        return DeviceMetadata(
            model: modelName,
            machineId: machineId,
            osVersion: osVersion,
            ramBytes: ramBytes
        )
    }

    static func readMachineIdentifier() -> String {
        var systemInfo = utsname()
        uname(&systemInfo)
        let mirror = Mirror(reflecting: systemInfo.machine)
        let bytes = mirror.children.compactMap { child -> UInt8? in
            guard let value = child.value as? Int8, value != 0 else { return nil }
            return UInt8(bitPattern: value)
        }
        return String(bytes: bytes, encoding: .utf8) ?? "Unknown"
    }

    static func humanReadableModel(for machineId: String) -> String {
        switch machineId {
        case "iPhone14,2":
            return "iPhone 13 Pro"
        case "iPhone14,3":
            return "iPhone 13 Pro Max"
        case "iPhone15,2":
            return "iPhone 14 Pro"
        case "iPhone15,3":
            return "iPhone 14 Pro Max"
        case "iPhone16,1":
            return "iPhone 15 Pro"
        case "iPhone16,2":
            return "iPhone 15 Pro Max"
        default:
            return UIDevice.current.model
        }
    }
}

struct SceneBundleWriteInput {
    let sceneId: String?
    let createdAt: Date
    let device: DeviceMetadata
    let probe: ProbeMetadata
    let captureMode: CaptureMode
    let handoffDurationMs: Double?
    let diopterRange: [Double]
    let lockedExposure: LockedExposureMetadata
    let lockedWhiteBalance: LockedWhiteBalanceMetadata
    let frames: [CapturedRGBFrame]
    let lidarSnapshot: CapturedLidarSnapshot
}

enum SceneBundleWriter {
    static func documentsDirectory() -> URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }

    static func makeSceneId(date: Date = Date()) -> String {
        let formatter = DateFormatter()
        formatter.calendar = Calendar(identifier: .gregorian)
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "yyyyMMdd_HHmmss"
        let timestampPart = formatter.string(from: date)
        let shortId = String(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(6)).lowercased()
        return "scene_\(timestampPart)_\(shortId)"
    }

    static func makeISO8601String(date: Date) -> String {
        let formatter = ISO8601DateFormatter()
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return formatter.string(from: date)
    }

    /// Incremental staging session that writes PNG frames directly to disk so raw `CVPixelBuffer`s can be released immediately.
    final class StagingSession {
        let sceneId: String
        let createdAt: Date
        let stagingURL: URL
        let rgbFramesStagingURL: URL
        let finalURL: URL

        private let fm = FileManager.default
        private var frameMetadataList: [FocalSweepFrameMetadata] = []
        private var rgbWidth = 0
        private var rgbHeight = 0
        private var rgbIntrinsicsMatrix: simd_float3x3?
        private var movedToFinal = false

        init(
            sceneId: String? = nil,
            createdAt: Date = Date(),
            destinationRoot: URL = SceneBundleWriter.documentsDirectory(),
            temporaryRoot: URL = FileManager.default.temporaryDirectory
        ) throws {
            try fm.createDirectory(at: destinationRoot, withIntermediateDirectories: true)
            let resolvedId = sceneId ?? SceneBundleWriter.makeSceneId(date: createdAt)
            self.sceneId = resolvedId
            self.createdAt = createdAt
            self.stagingURL = temporaryRoot.appendingPathComponent("staging_\(resolvedId)_\(UUID().uuidString.prefix(4))", isDirectory: true)
            self.rgbFramesStagingURL = stagingURL.appendingPathComponent("rgb_frames", isDirectory: true)
            self.finalURL = destinationRoot.appendingPathComponent(resolvedId, isDirectory: true)
            try fm.createDirectory(at: rgbFramesStagingURL, withIntermediateDirectories: true)
        }

        deinit {
            cleanupIfNotFinalized()
        }

        func cleanupIfNotFinalized() {
            if !movedToFinal {
                try? fm.removeItem(at: stagingURL)
            }
        }

        func appendFrame(_ frame: CapturedRGBFrame) throws {
            let filename = String(format: "frame_%02d.png", frame.frameIndex)
            let relativePath = "rgb_frames/\(filename)"
            let fileURL = rgbFramesStagingURL.appendingPathComponent(filename)

            let dims = try SceneBundleWriter.encodeBGRAPixelBufferToPNG(frame.pixelBuffer, destinationURL: fileURL)
            if rgbWidth == 0 {
                rgbWidth = dims.width
                rgbHeight = dims.height
            }
            if rgbIntrinsicsMatrix == nil {
                rgbIntrinsicsMatrix = frame.intrinsics
            }

            frameMetadataList.append(
                FocalSweepFrameMetadata(
                    frameIndex: frame.frameIndex,
                    file: relativePath,
                    lensPosition: frame.lensPosition,
                    actualLensPosition: frame.actualLensPosition,
                    targetDiopter: frame.targetDiopter,
                    timestampNs: frame.timestampNs,
                    exposureDurationSeconds: frame.exposureDurationSeconds,
                    iso: frame.iso,
                    whiteBalanceGains: frame.whiteBalanceGains
                )
            )
        }

        func finalize(
            device: DeviceMetadata,
            probe: ProbeMetadata,
            captureMode: CaptureMode,
            handoffDurationMs: Double?,
            diopterRange: [Double],
            lockedExposure: LockedExposureMetadata,
            lockedWhiteBalance: LockedWhiteBalanceMetadata,
            lidarSnapshot: CapturedLidarSnapshot
        ) throws -> SavedSceneBundle {
            let refRGBURL = stagingURL.appendingPathComponent("rgb_reference.png")
            let refDims = try SceneBundleWriter.encodeBGRAPixelBufferToPNG(lidarSnapshot.referencePixelBuffer, destinationURL: refRGBURL)
            if rgbWidth == 0 {
                rgbWidth = refDims.width
                rgbHeight = refDims.height
            }
            if rgbIntrinsicsMatrix == nil {
                rgbIntrinsicsMatrix = lidarSnapshot.referenceIntrinsics
            }

            let resolvedRGBMatrix = rgbIntrinsicsMatrix ?? lidarSnapshot.referenceIntrinsics ?? SceneBundleWriter.fallbackIntrinsics(width: rgbWidth, height: rgbHeight)
            let resolvedLidarMatrix = lidarSnapshot.lidarIntrinsics ?? resolvedRGBMatrix
            let lidarRefDims = lidarSnapshot.lidarReferenceDimensions.count == 2
                ? lidarSnapshot.lidarReferenceDimensions
                : [rgbWidth, rgbHeight]

            let lidarDepthURL = stagingURL.appendingPathComponent("lidar_depth.bin")
            let lidarConfURL = stagingURL.appendingPathComponent("lidar_confidence.bin")
            try lidarSnapshot.depthData.write(to: lidarDepthURL, options: .atomic)
            try lidarSnapshot.confidenceData.write(to: lidarConfURL, options: .atomic)

            let metadata = SceneBundleMetadata(
                schemaVersion: "1.0",
                sceneId: sceneId,
                createdAtIso8601: SceneBundleWriter.makeISO8601String(date: createdAt),
                device: device,
                probe: probe,
                captureMode: captureMode,
                handoffDurationMs: handoffDurationMs,
                intrinsics: IntrinsicsPairMetadata(
                    rgb: CameraIntrinsicsMetadata(
                        width: rgbWidth,
                        height: rgbHeight,
                        matrix3x3RowMajor: CameraIntrinsicsMetadata.rowMajorArray(from: resolvedRGBMatrix),
                        referenceDimensions: [rgbWidth, rgbHeight]
                    ),
                    lidar: CameraIntrinsicsMetadata(
                        width: lidarSnapshot.width,
                        height: lidarSnapshot.height,
                        matrix3x3RowMajor: CameraIntrinsicsMetadata.rowMajorArray(from: resolvedLidarMatrix),
                        referenceDimensions: lidarRefDims
                    )
                ),
                lockedExposure: lockedExposure,
                lockedWhiteBalance: lockedWhiteBalance,
                focalSweep: FocalSweepMetadata(
                    frameCount: frameMetadataList.count,
                    diopterRange: diopterRange,
                    frames: frameMetadataList
                ),
                lidar: LidarMetadata(
                    depthFile: "lidar_depth.bin",
                    confidenceFile: "lidar_confidence.bin",
                    referenceRgbFile: "rgb_reference.png",
                    width: lidarSnapshot.width,
                    height: lidarSnapshot.height,
                    depthDtype: "float32_le",
                    depthUnit: "meters",
                    confidenceDtype: "uint8",
                    confidenceValues: [0, 1, 2],
                    confidenceSource: lidarSnapshot.confidenceSource,
                    depthQuality: lidarSnapshot.depthQuality,
                    depthAccuracy: lidarSnapshot.depthAccuracy,
                    isFiltered: lidarSnapshot.isFiltered,
                    timestampNs: lidarSnapshot.timestampNs,
                    validPixelCount: lidarSnapshot.coverage.validCount,
                    totalPixelCount: lidarSnapshot.coverage.totalCount,
                    validFraction: lidarSnapshot.coverage.validFraction,
                    minDepthMeters: lidarSnapshot.coverage.minMeters,
                    medianDepthMeters: lidarSnapshot.coverage.medianMeters
                )
            )

            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let metadataData = try encoder.encode(metadata)
            let metadataURL = stagingURL.appendingPathComponent("metadata.json")
            try metadataData.write(to: metadataURL, options: .atomic)

            if fm.fileExists(atPath: finalURL.path) {
                try fm.removeItem(at: finalURL)
            }
            try fm.moveItem(at: stagingURL, to: finalURL)
            movedToFinal = true

            return SavedSceneBundle(
                id: sceneId,
                url: finalURL,
                createdAt: createdAt,
                captureMode: captureMode,
                frameCount: frameMetadataList.count
            )
        }
    }

    /// Writes a complete Scene Bundle v1 into a temporary staging folder and atomically moves it to `destinationRoot/scene_<YYYYMMDD_HHMMSS>_<id>/`.
    static func writeBundle(
        _ input: SceneBundleWriteInput,
        destinationRoot: URL = documentsDirectory(),
        temporaryRoot: URL = FileManager.default.temporaryDirectory
    ) throws -> SavedSceneBundle {
        let staging = try StagingSession(
            sceneId: input.sceneId,
            createdAt: input.createdAt,
            destinationRoot: destinationRoot,
            temporaryRoot: temporaryRoot
        )
        defer { staging.cleanupIfNotFinalized() }

        for frame in input.frames {
            try staging.appendFrame(frame)
        }

        return try staging.finalize(
            device: input.device,
            probe: input.probe,
            captureMode: input.captureMode,
            handoffDurationMs: input.handoffDurationMs,
            diopterRange: input.diopterRange,
            lockedExposure: input.lockedExposure,
            lockedWhiteBalance: input.lockedWhiteBalance,
            lidarSnapshot: input.lidarSnapshot
        )
    }

    static func listSavedBundles(in root: URL = documentsDirectory()) -> [SavedSceneBundle] {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(
            at: root,
            includingPropertiesForKeys: [.creationDateKey, .isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }

        let decoder = JSONDecoder()
        let bundles: [SavedSceneBundle] = entries.compactMap { url in
            guard url.lastPathComponent.hasPrefix("scene_") else { return nil }
            let resourceValues = try? url.resourceValues(forKeys: [.creationDateKey, .isDirectoryKey])
            guard resourceValues?.isDirectory == true else { return nil }

            let metadataURL = url.appendingPathComponent("metadata.json")
            var captureMode: CaptureMode?
            var frameCount: Int?
            if let data = try? Data(contentsOf: metadataURL),
               let meta = try? decoder.decode(SceneBundleMetadata.self, from: data) {
                captureMode = meta.captureMode
                frameCount = meta.focalSweep.frameCount
            }

            return SavedSceneBundle(
                id: url.lastPathComponent,
                url: url,
                createdAt: resourceValues?.creationDate ?? Date.distantPast,
                captureMode: captureMode,
                frameCount: frameCount
            )
        }

        return bundles.sorted { $0.createdAt > $1.createdAt }
    }

    @discardableResult
    static func encodeBGRAPixelBufferToPNG(
        _ pixelBuffer: CVPixelBuffer,
        destinationURL: URL
    ) throws -> (width: Int, height: Int) {
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard width > 0, height > 0 else {
            throw CaptureError.pngEncodingFailed("Invalid pixel buffer dimensions \(width)x\(height)")
        }

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            throw CaptureError.pngEncodingFailed("Missing pixel buffer base address")
        }

        var encodeError: Error?
        autoreleasepool {
            guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) else {
                encodeError = CaptureError.pngEncodingFailed("Failed to create sRGB colorspace")
                return
            }

            let byteCount = bytesPerRow * height
            guard let provider = CGDataProvider(
                dataInfo: nil,
                data: baseAddress,
                size: byteCount,
                releaseData: { _, _, _ in }
            ) else {
                encodeError = CaptureError.pngEncodingFailed("Failed to create CGDataProvider")
                return
            }

            let bitmapInfo = CGBitmapInfo(
                rawValue: CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.noneSkipFirst.rawValue
            )

            guard let cgImage = CGImage(
                width: width,
                height: height,
                bitsPerComponent: 8,
                bitsPerPixel: 32,
                bytesPerRow: bytesPerRow,
                space: colorSpace,
                bitmapInfo: bitmapInfo,
                provider: provider,
                decode: nil,
                shouldInterpolate: false,
                intent: .defaultIntent
            ) else {
                encodeError = CaptureError.pngEncodingFailed("Failed to create CGImage")
                return
            }

            guard let destination = CGImageDestinationCreateWithURL(
                destinationURL as CFURL,
                UTType.png.identifier as CFString,
                1,
                nil
            ) else {
                encodeError = CaptureError.pngEncodingFailed("Failed to create CGImageDestination")
                return
            }

            CGImageDestinationAddImage(destination, cgImage, nil)
            if !CGImageDestinationFinalize(destination) {
                encodeError = CaptureError.pngEncodingFailed("CGImageDestinationFinalize returned false")
            }
        }

        if let encodeError {
            throw encodeError
        }
        return (width, height)
    }

    private static func fallbackIntrinsics(width: Int, height: Int) -> simd_float3x3 {
        let f = Float(max(width, height))
        let cx = Float(width) * 0.5
        let cy = Float(height) * 0.5
        return simd_float3x3(columns: (
            SIMD3<Float>(f, 0, 0),
            SIMD3<Float>(0, f, 0),
            SIMD3<Float>(cx, cy, 1)
        ))
    }
}
