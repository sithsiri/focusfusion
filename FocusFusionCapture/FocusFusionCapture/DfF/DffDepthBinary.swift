import Foundation

struct DffDepthValidationStats: Sendable, Equatable {
    let width: Int
    let height: Int
    let byteCount: Int
    let minDepthM: Float
    let maxDepthM: Float
    let medianDepthM: Float
}

enum DffPipelineError: LocalizedError {
    case unsupportedCalibrationSchema(String)
    case invalidCalibrationDomain
    case calibrationUnavailableForCamera(String)
    case invalidDepthDimensions(width: Int, height: Int, count: Int)
    case invalidBinaryByteCount(expected: Int, actual: Int)
    case nonFiniteDepthValues(count: Int)
    case nonPositiveDepthValues(count: Int)
    case metalUnavailable(String)
    case registrationFailed(String)
    case invalidInputFrames(String)

    var errorDescription: String? {
        switch self {
        case .unsupportedCalibrationSchema(let version):
            return "Unsupported calibration_lut.json schema_version '\(version)'"
        case .invalidCalibrationDomain:
            return "Invalid calibration_lut.json diopter domain"
        case .calibrationUnavailableForCamera(let cameraPosition):
            return "No compatible calibration LUT for camera '\(cameraPosition)'. Calibrate this camera first before running DfF."
        case .invalidDepthDimensions(let width, let height, let count):
            return "Depth array count \(count) does not match \(width)x\(height)"
        case .invalidBinaryByteCount(let expected, let actual):
            return "dff_depth.bin byte count \(actual) != expected \(expected)"
        case .nonFiniteDepthValues(let count):
            return "dff_depth.bin contains \(count) non-finite float values"
        case .nonPositiveDepthValues(let count):
            return "dff_depth.bin contains \(count) non-positive depth values"
        case .metalUnavailable(let detail):
            return "Metal compute unavailable: \(detail)"
        case .registrationFailed(let detail):
            return "Focal stack registration failed: \(detail)"
        case .invalidInputFrames(let detail):
            return "Invalid DfF input frames: \(detail)"
        }
    }
}

enum DffDepthBinary {
    /// Atomically writes row-major little-endian IEEE-754 Float32 depth values in meters.
    static func write(depthMeters: [Float], width: Int, height: Int, to url: URL) throws {
        guard width > 0, height > 0, depthMeters.count == width * height else {
            throw DffPipelineError.invalidDepthDimensions(width: width, height: height, count: depthMeters.count)
        }

        var data = Data(count: depthMeters.count * MemoryLayout<Float32>.size)
        data.withUnsafeMutableBytes { raw in
            guard let dst = raw.baseAddress?.assumingMemoryBound(to: UInt32.self) else { return }
            for i in 0..<depthMeters.count {
                dst[i] = depthMeters[i].bitPattern.littleEndian
            }
        }

        let parent = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
    }

    static func read(from url: URL, width: Int, height: Int) throws -> [Float] {
        guard width > 0, height > 0 else {
            throw DffPipelineError.invalidDepthDimensions(width: width, height: height, count: 0)
        }
        let data = try Data(contentsOf: url)
        let expectedBytes = width * height * MemoryLayout<Float32>.size
        guard data.count == expectedBytes else {
            throw DffPipelineError.invalidBinaryByteCount(expected: expectedBytes, actual: data.count)
        }

        var values = [Float](repeating: 0, count: width * height)
        data.withUnsafeBytes { raw in
            let src = raw.bindMemory(to: UInt32.self)
            for i in 0..<values.count {
                values[i] = Float(bitPattern: UInt32(littleEndian: src[i]))
            }
        }
        return values
    }

    static func validate(url: URL, expectedWidth: Int, expectedHeight: Int) throws -> DffDepthValidationStats {
        let values = try read(from: url, width: expectedWidth, height: expectedHeight)
        var nonFinite = 0
        var nonPositive = 0
        var finitePositive: [Float] = []
        finitePositive.reserveCapacity(values.count)

        for v in values {
            if !v.isFinite {
                nonFinite += 1
            } else if v <= 0 {
                nonPositive += 1
            } else {
                finitePositive.append(v)
            }
        }
        if nonFinite > 0 {
            throw DffPipelineError.nonFiniteDepthValues(count: nonFinite)
        }
        if nonPositive > 0 {
            throw DffPipelineError.nonPositiveDepthValues(count: nonPositive)
        }

        let sorted = finitePositive.sorted()
        let median = sorted.isEmpty ? 0 : sorted[sorted.count / 2]
        return DffDepthValidationStats(
            width: expectedWidth,
            height: expectedHeight,
            byteCount: values.count * MemoryLayout<Float32>.size,
            minDepthM: sorted.first ?? 0,
            maxDepthM: sorted.last ?? 0,
            medianDepthM: median
        )
    }
}
