import CoreVideo
import Foundation
import simd

enum CapturePipelinePhase: Equatable, Sendable {
    case idle
    case probing
    case ready
    case lockingAEAWB
    case sweeping(currentFrame: Int, totalFrames: Int)
    case handoffToLidar
    case capturingLidar
    case writingBundle
    case runningDfF
    case failed(String)

    var statusLabel: String {
        switch self {
        case .idle:
            return "Initializing"
        case .probing:
            return "Probing LiDAR focus lock..."
        case .ready:
            return "Ready"
        case .lockingAEAWB:
            return "Locking AE / AWB..."
        case .sweeping(let current, let total):
            return "Sweeping \(current)/\(total)"
        case .handoffToLidar:
            return "Switching to LiDAR..."
        case .capturingLidar:
            return "Capturing LiDAR + Ref..."
        case .writingBundle:
            return "Writing Scene Bundle v1..."
        case .runningDfF:
            return "Reconstructing DfF (Metal)..."
        case .failed(let message):
            return "Error: \(message)"
        }
    }

    var isBusy: Bool {
        switch self {
        case .probing, .lockingAEAWB, .sweeping, .handoffToLidar, .capturingLidar, .writingBundle, .runningDfF:
            return true
        case .idle, .ready, .failed:
            return false
        }
    }
}

struct ProbeDiagnostics: Equatable, Sendable {
    let supportsLockedMode: Bool
    let supportsCustomLensPosition: Bool
    let probeTargets: [Float]
    let observedLensPositions: [Float]
    let depthCallbacksObserved: Int
    let lidarDeviceSupportsLockedFocus: Bool
    let lidarLensPositionMoved: Bool
    let concurrentDepthActive: Bool
    let selectedMode: CaptureMode
    let notes: String

    var metadata: ProbeMetadata {
        ProbeMetadata(
            lidarDeviceSupportsLockedFocus: lidarDeviceSupportsLockedFocus,
            lidarLensPositionMoved: lidarLensPositionMoved,
            concurrentDepthActive: concurrentDepthActive,
            notes: notes
        )
    }
}

struct CapturedRGBFrame {
    let frameIndex: Int
    let lensPosition: Float
    let actualLensPosition: Float
    let targetDiopter: Double
    let timestampNs: Int64
    let exposureDurationSeconds: Double
    let iso: Double
    let whiteBalanceGains: LockedWhiteBalanceMetadata
    let pixelBuffer: CVPixelBuffer
    let intrinsics: simd_float3x3?
}

struct CapturedLidarSnapshot {
    let depthData: Data
    let confidenceData: Data
    let width: Int
    let height: Int
    let confidenceSource: ConfidenceSource
    let depthQuality: String
    let depthAccuracy: String
    let isFiltered: Bool
    let timestampNs: Int64
    let lidarIntrinsics: simd_float3x3?
    let lidarReferenceDimensions: [Int]
    let referencePixelBuffer: CVPixelBuffer
    let referenceTimestampNs: Int64
    let referenceIntrinsics: simd_float3x3?
    let coverage: LidarCoverageDiagnostics

    init(
        depthData: Data,
        confidenceData: Data,
        width: Int,
        height: Int,
        confidenceSource: ConfidenceSource,
        depthQuality: String,
        depthAccuracy: String,
        isFiltered: Bool,
        timestampNs: Int64,
        lidarIntrinsics: simd_float3x3?,
        lidarReferenceDimensions: [Int],
        referencePixelBuffer: CVPixelBuffer,
        referenceTimestampNs: Int64,
        referenceIntrinsics: simd_float3x3?,
        coverage: LidarCoverageDiagnostics? = nil
    ) {
        self.depthData = depthData
        self.confidenceData = confidenceData
        self.width = width
        self.height = height
        self.confidenceSource = confidenceSource
        self.depthQuality = depthQuality
        self.depthAccuracy = depthAccuracy
        self.isFiltered = isFiltered
        self.timestampNs = timestampNs
        self.lidarIntrinsics = lidarIntrinsics
        self.lidarReferenceDimensions = lidarReferenceDimensions
        self.referencePixelBuffer = referencePixelBuffer
        self.referenceTimestampNs = referenceTimestampNs
        self.referenceIntrinsics = referenceIntrinsics
        self.coverage = coverage ?? DepthBufferConverter.measureCoverage(
            depthData: depthData,
            confidenceData: confidenceData
        )
    }
}

struct SavedSceneBundle: Identifiable, Equatable, Sendable {
    let id: String
    let url: URL
    let createdAt: Date
    let captureMode: CaptureMode?
    let frameCount: Int?
}

struct BundleDeletionFailure: Identifiable, Equatable, Sendable {
    var id: String { bundleId }
    let bundleId: String
    let message: String
}

struct BundleDeletionResult: Equatable, Sendable {
    let deletedIds: [String]
    let failures: [BundleDeletionFailure]

    var allSucceeded: Bool { failures.isEmpty }
}

struct BatchDffProgress: Sendable, Equatable {
    let completed: Int
    let total: Int
    let currentSceneId: String?
    let isCancelling: Bool
}

struct BatchDffBundleOutcome: Identifiable, Sendable {
    var id: String { sceneId }
    let sceneId: String
    let bundleURL: URL
    let metrics: DepthComparisonMetrics?
    let latencyMs: Double?
    let memorySnapshot: MemorySnapshot?
    let errorMessage: String?

    var succeeded: Bool { errorMessage == nil }
}

struct BatchDffSummary: Identifiable, Sendable {
    let id = UUID()
    let totalRequested: Int
    let outcomes: [BatchDffBundleOutcome]
    let wasCancelled: Bool

    var succeededCount: Int { outcomes.filter(\.succeeded).count }
    var failedCount: Int { outcomes.filter { !$0.succeeded }.count }
    var cancelledCount: Int { max(0, totalRequested - outcomes.count) }
}

enum CaptureError: LocalizedError {
    case cameraPermissionDenied
    case missingBackWideCamera
    case missingLidarDepthCamera
    case sessionConfigurationFailed(String)
    case captureInProgress
    case frameCaptureTimedOut(String)
    case focusCalibrationUnavailable(String)
    case depthConversionFailed
    case pngEncodingFailed(String)
    case missingIntrinsics

    var errorDescription: String? {
        switch self {
        case .cameraPermissionDenied:
            return "Camera access was denied. Enable it in Settings to capture scenes."
        case .missingBackWideCamera:
            return "Back wide-angle camera (builtInWideAngleCamera) is unavailable."
        case .missingLidarDepthCamera:
            return "Back LiDAR depth camera (builtInLiDARDepthCamera) is unavailable on this device."
        case .sessionConfigurationFailed(let detail):
            return "AVCaptureSession configuration failed: \(detail)"
        case .captureInProgress:
            return "A capture or probe is already in progress."
        case .frameCaptureTimedOut(let detail):
            return "Timed out waiting for capture frame: \(detail)"
        case .focusCalibrationUnavailable(let detail):
            return "Focus calibration unavailable: \(detail)"
        case .depthConversionFailed:
            return "Failed to convert AVDepthData to kCVPixelFormatType_DepthFloat32."
        case .pngEncodingFailed(let detail):
            return "Failed to encode PNG image: \(detail)"
        case .missingIntrinsics:
            return "Camera intrinsics were unavailable for the captured frame."
        }
    }
}
