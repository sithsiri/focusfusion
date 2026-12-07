import Foundation
import simd

enum CaptureMode: String, Codable, Sendable {
    case singleSession = "single_session"
    case sequentialHandoff = "sequential_handoff"
}

enum ConfidenceSource: String, Codable, Sendable {
    case perPixel = "per_pixel"
    case depthDataQualityMapped = "depth_data_quality_mapped"
}

struct DeviceMetadata: Codable, Sendable, Equatable {
    let model: String
    let machineId: String
    let osVersion: String
    let ramBytes: UInt64
    let cameraPosition: String?

    init(
        model: String,
        machineId: String,
        osVersion: String,
        ramBytes: UInt64,
        cameraPosition: String? = nil
    ) {
        self.model = model
        self.machineId = machineId
        self.osVersion = osVersion
        self.ramBytes = ramBytes
        self.cameraPosition = cameraPosition
    }

    enum CodingKeys: String, CodingKey {
        case model
        case machineId = "machine_id"
        case osVersion = "os_version"
        case ramBytes = "ram_bytes"
        case cameraPosition = "camera_position"
    }
}

struct ProbeMetadata: Codable, Sendable, Equatable {
    let lidarDeviceSupportsLockedFocus: Bool
    let lidarLensPositionMoved: Bool
    let concurrentDepthActive: Bool
    let notes: String

    enum CodingKeys: String, CodingKey {
        case lidarDeviceSupportsLockedFocus = "lidar_device_supports_locked_focus"
        case lidarLensPositionMoved = "lidar_lens_position_moved"
        case concurrentDepthActive = "concurrent_depth_active"
        case notes
    }
}

struct CameraIntrinsicsMetadata: Codable, Sendable, Equatable {
    let width: Int
    let height: Int
    let matrix3x3RowMajor: [Float]
    let referenceDimensions: [Int]

    enum CodingKeys: String, CodingKey {
        case width
        case height
        case matrix3x3RowMajor = "matrix_3x3_row_major"
        case referenceDimensions = "reference_dimensions"
    }

    static func rowMajorArray(from matrix: simd_float3x3) -> [Float] {
        [
            matrix.columns.0.x, matrix.columns.1.x, matrix.columns.2.x,
            matrix.columns.0.y, matrix.columns.1.y, matrix.columns.2.y,
            matrix.columns.0.z, matrix.columns.1.z, matrix.columns.2.z
        ]
    }
}

struct IntrinsicsPairMetadata: Codable, Sendable, Equatable {
    let rgb: CameraIntrinsicsMetadata
    let lidar: CameraIntrinsicsMetadata
}

struct LockedExposureMetadata: Codable, Sendable, Equatable {
    let durationSeconds: Double
    let iso: Double

    enum CodingKeys: String, CodingKey {
        case durationSeconds = "duration_seconds"
        case iso
    }
}

enum SweepExposurePolicyError: LocalizedError {
    case invalidExposureRange

    var errorDescription: String? {
        "Camera exposure limits are invalid for a focal sweep."
    }
}

enum SweepExposurePolicy {
    static let maximumDurationSeconds = 1.0 / 30.0

    static func limited(
        durationSeconds: Double,
        iso: Double,
        minimumDurationSeconds: Double,
        maximumSupportedDurationSeconds: Double,
        minimumISO: Double,
        maximumISO: Double
    ) throws -> LockedExposureMetadata {
        guard durationSeconds.isFinite,
              durationSeconds > 0,
              iso.isFinite,
              iso > 0,
              minimumDurationSeconds.isFinite,
              maximumSupportedDurationSeconds.isFinite,
              minimumDurationSeconds > 0,
              maximumSupportedDurationSeconds >= minimumDurationSeconds,
              minimumISO.isFinite,
              maximumISO.isFinite,
              minimumISO > 0,
              maximumISO >= minimumISO else {
            throw SweepExposurePolicyError.invalidExposureRange
        }

        let supportedDuration = min(max(durationSeconds, minimumDurationSeconds), maximumSupportedDurationSeconds)
        let durationLimit = max(minimumDurationSeconds, min(maximumSupportedDurationSeconds, maximumDurationSeconds))
        let limitedDuration = min(supportedDuration, durationLimit)
        let compensatedISO = iso * supportedDuration / limitedDuration
        let limitedISO = min(max(compensatedISO, minimumISO), maximumISO)
        return LockedExposureMetadata(durationSeconds: limitedDuration, iso: limitedISO)
    }
}

struct LockedWhiteBalanceMetadata: Codable, Sendable, Equatable {
    let redGain: Float
    let greenGain: Float
    let blueGain: Float

    enum CodingKeys: String, CodingKey {
        case redGain = "red_gain"
        case greenGain = "green_gain"
        case blueGain = "blue_gain"
    }
}

struct FocalSweepFrameMetadata: Codable, Sendable, Equatable {
    let frameIndex: Int
    let file: String
    let lensPosition: Float
    let actualLensPosition: Float
    let targetDiopter: Double
    let timestampNs: Int64
    let exposureDurationSeconds: Double
    let iso: Double
    let whiteBalanceGains: LockedWhiteBalanceMetadata

    enum CodingKeys: String, CodingKey {
        case frameIndex = "frame_index"
        case file
        case lensPosition = "lens_position"
        case actualLensPosition = "actual_lens_position"
        case targetDiopter = "target_diopter"
        case timestampNs = "timestamp_ns"
        case exposureDurationSeconds = "exposure_duration_seconds"
        case iso
        case whiteBalanceGains = "white_balance_gains"
    }
}

struct FocalSweepMetadata: Codable, Sendable, Equatable {
    let frameCount: Int
    let diopterRange: [Double]
    let frames: [FocalSweepFrameMetadata]

    enum CodingKeys: String, CodingKey {
        case frameCount = "frame_count"
        case diopterRange = "diopter_range"
        case frames
    }
}

struct LidarCoverageDiagnostics: Codable, Sendable, Equatable {
    let validCount: Int
    let totalCount: Int
    let validFraction: Double
    let minMeters: Float?
    let medianMeters: Float?

    var validPercentage: Double {
        validFraction * 100.0
    }

    var isCriticallyLow: Bool {
        validFraction < 0.05
    }

    var isLiveLowCoverage: Bool {
        validFraction < 0.15
    }

    static let empty = LidarCoverageDiagnostics(
        validCount: 0,
        totalCount: 0,
        validFraction: 0.0,
        minMeters: nil,
        medianMeters: nil
    )

    enum CodingKeys: String, CodingKey {
        case validCount = "valid_count"
        case totalCount = "total_count"
        case validFraction = "valid_fraction"
        case minMeters = "min_meters"
        case medianMeters = "median_meters"
    }
}

struct LidarMetadata: Codable, Sendable, Equatable {
    let depthFile: String
    let confidenceFile: String
    let referenceRgbFile: String
    let width: Int
    let height: Int
    let depthDtype: String
    let depthUnit: String
    let confidenceDtype: String
    let confidenceValues: [Int]
    let confidenceSource: ConfidenceSource
    let depthQuality: String
    let depthAccuracy: String
    let isFiltered: Bool
    let timestampNs: Int64
    let validPixelCount: Int?
    let totalPixelCount: Int?
    let validFraction: Double?
    let minDepthMeters: Float?
    let medianDepthMeters: Float?

    init(
        depthFile: String,
        confidenceFile: String,
        referenceRgbFile: String,
        width: Int,
        height: Int,
        depthDtype: String,
        depthUnit: String,
        confidenceDtype: String,
        confidenceValues: [Int],
        confidenceSource: ConfidenceSource,
        depthQuality: String,
        depthAccuracy: String,
        isFiltered: Bool,
        timestampNs: Int64,
        validPixelCount: Int? = nil,
        totalPixelCount: Int? = nil,
        validFraction: Double? = nil,
        minDepthMeters: Float? = nil,
        medianDepthMeters: Float? = nil
    ) {
        self.depthFile = depthFile
        self.confidenceFile = confidenceFile
        self.referenceRgbFile = referenceRgbFile
        self.width = width
        self.height = height
        self.depthDtype = depthDtype
        self.depthUnit = depthUnit
        self.confidenceDtype = confidenceDtype
        self.confidenceValues = confidenceValues
        self.confidenceSource = confidenceSource
        self.depthQuality = depthQuality
        self.depthAccuracy = depthAccuracy
        self.isFiltered = isFiltered
        self.timestampNs = timestampNs
        self.validPixelCount = validPixelCount
        self.totalPixelCount = totalPixelCount
        self.validFraction = validFraction
        self.minDepthMeters = minDepthMeters
        self.medianDepthMeters = medianDepthMeters
    }

    var coverageDiagnostics: LidarCoverageDiagnostics? {
        guard let validPixelCount, let totalPixelCount, let validFraction else {
            return nil
        }
        return LidarCoverageDiagnostics(
            validCount: validPixelCount,
            totalCount: totalPixelCount,
            validFraction: validFraction,
            minMeters: minDepthMeters,
            medianMeters: medianDepthMeters
        )
    }

    enum CodingKeys: String, CodingKey {
        case depthFile = "depth_file"
        case confidenceFile = "confidence_file"
        case referenceRgbFile = "reference_rgb_file"
        case width
        case height
        case depthDtype = "depth_dtype"
        case depthUnit = "depth_unit"
        case confidenceDtype = "confidence_dtype"
        case confidenceValues = "confidence_values"
        case confidenceSource = "confidence_source"
        case depthQuality = "depth_quality"
        case depthAccuracy = "depth_accuracy"
        case isFiltered = "is_filtered"
        case timestampNs = "timestamp_ns"
        case validPixelCount = "valid_pixel_count"
        case totalPixelCount = "total_pixel_count"
        case validFraction = "valid_fraction"
        case minDepthMeters = "min_depth_meters"
        case medianDepthMeters = "median_depth_meters"
    }
}

struct SceneBundleMetadata: Codable, Sendable, Equatable {
    let schemaVersion: String
    let sceneId: String
    let createdAtIso8601: String
    let device: DeviceMetadata
    let probe: ProbeMetadata
    let captureMode: CaptureMode
    let handoffDurationMs: Double?
    let intrinsics: IntrinsicsPairMetadata
    let lockedExposure: LockedExposureMetadata
    let lockedWhiteBalance: LockedWhiteBalanceMetadata
    let focalSweep: FocalSweepMetadata
    let lidar: LidarMetadata

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case sceneId = "scene_id"
        case createdAtIso8601 = "created_at_iso8601"
        case device
        case probe
        case captureMode = "capture_mode"
        case handoffDurationMs = "handoff_duration_ms"
        case intrinsics
        case lockedExposure = "locked_exposure"
        case lockedWhiteBalance = "locked_white_balance"
        case focalSweep = "focal_sweep"
        case lidar
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(schemaVersion, forKey: .schemaVersion)
        try container.encode(sceneId, forKey: .sceneId)
        try container.encode(createdAtIso8601, forKey: .createdAtIso8601)
        try container.encode(device, forKey: .device)
        try container.encode(probe, forKey: .probe)
        try container.encode(captureMode, forKey: .captureMode)
        // Always emit explicit null when nil to match Scene Bundle v1 schema.
        try container.encode(handoffDurationMs, forKey: .handoffDurationMs)
        try container.encode(intrinsics, forKey: .intrinsics)
        try container.encode(lockedExposure, forKey: .lockedExposure)
        try container.encode(lockedWhiteBalance, forKey: .lockedWhiteBalance)
        try container.encode(focalSweep, forKey: .focalSweep)
        try container.encode(lidar, forKey: .lidar)
    }
}
