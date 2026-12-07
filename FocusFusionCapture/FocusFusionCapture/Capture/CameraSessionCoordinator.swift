@preconcurrency import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import os
import simd
import UIKit

struct LiveLidarCoverageTracker: Sendable, Equatable {
    let lowCoverageThreshold: Double
    let requiredConsecutiveSamples: Int
    private(set) var isLowCoverage: Bool = false
    private var consecutiveLowCount: Int = 0
    private var consecutiveNormalCount: Int = 0

    init(lowCoverageThreshold: Double = 0.15, requiredConsecutiveSamples: Int = 2) {
        self.lowCoverageThreshold = lowCoverageThreshold
        self.requiredConsecutiveSamples = max(1, requiredConsecutiveSamples)
    }

    mutating func reset() {
        isLowCoverage = false
        consecutiveLowCount = 0
        consecutiveNormalCount = 0
    }

    @discardableResult
    mutating func update(with coverage: LidarCoverageDiagnostics) -> Bool {
        if coverage.validFraction < lowCoverageThreshold {
            consecutiveLowCount += 1
            consecutiveNormalCount = 0
            if consecutiveLowCount >= requiredConsecutiveSamples {
                isLowCoverage = true
            }
        } else {
            consecutiveNormalCount += 1
            consecutiveLowCount = 0
            if consecutiveNormalCount >= requiredConsecutiveSamples {
                isLowCoverage = false
            }
        }
        return isLowCoverage
    }
}

struct SelectableCamera: Identifiable, Equatable, Sendable {
    let id: String
    let cameraPosition: String
    let displayName: String
    let supportsLiDAR: Bool
}

@MainActor
final class CameraSessionCoordinator: NSObject, ObservableObject {
    @Published var phase: CapturePipelinePhase = .idle {
        didSet {
            updateLiveCoverageSamplingState()
            if hasStarted && !phase.isBusy && !isBatchDffRunning && !isBatchVQARunning {
                schedulePreviewSync()
            }
        }
    }
    @Published var probeDiagnostics: ProbeDiagnostics?
    @Published var captureMode: CaptureMode = .sequentialHandoff {
        didSet { updateLiveCoverageSamplingState() }
    }
    @Published var isAEAWBLocked: Bool = false
    @Published var lockedExposure: LockedExposureMetadata?
    @Published var lockedWhiteBalance: LockedWhiteBalanceMetadata?
    @Published var frameCount: Int = DiopterSchedule.defaultFrameCount
    @Published var nearDiopter: Double = DiopterSchedule.defaultNearDiopter
    @Published var farDiopter: Double = DiopterSchedule.defaultFarDiopter
    @Published var lastExportedSceneId: String?
    @Published var lastSavedBundle: SavedSceneBundle?
    @Published var lastDepthPreview: DepthPreviewPackage?
    @Published var savedBundles: [SavedSceneBundle] = []
    @Published var logMessages: [String] = []
    @Published var activeCalibrationSource: CalibrationSource = .none
    @Published var activeCalibrationLUT: CalibrationLUT?
    @Published var availableCameras: [SelectableCamera] = []
    @Published var selectedCameraId: String = ""
    @Published var batchDffProgress: BatchDffProgress?
    @Published var lastBatchDffSummary: BatchDffSummary?
    @Published var batchVQAProgress: BatchVQAProgress?
    @Published var lastBatchVQASummary: BatchVQASummary?
    @Published var liveLidarCoverage: LidarCoverageDiagnostics?
    @Published var isLiveLidarLowCoverage: Bool = false
    @Published var lastCapturedLidarCoverage: LidarCoverageDiagnostics?
    @Published var lastCaptureLidarWarning: String?
    @Published var isLidarFilteringEnabled: Bool = false
    @Published private(set) var isPreviewPaused: Bool = false

    let session = AVCaptureSession()

    private let logger = Logger(subsystem: "com.focusfusion.capture", category: "SessionCoordinator")
    private let captureQueue = DispatchQueue(label: "com.focusfusion.capture.session", qos: .userInitiated)
    private let videoOutput = AVCaptureVideoDataOutput()
    private let depthOutput = AVCaptureDepthDataOutput()
    private let streamBuffer = StreamSyncState()
    private var liveCoverageTracker = LiveLidarCoverageTracker()
    private var cachedMetalDffPipeline: MetalDffPipeline?
    private var batchDffTask: Task<BatchDffSummary, Never>?
    private var batchDffCancelRequested = false
    private var batchVQATask: Task<BatchVQASummary, Never>?
    private var batchVQACancelRequested = false
    private(set) var previewPauseReasons: Set<String> = []
    private var previewSyncTask: Task<Void, Never>?
    private let previewSessionControllerOverride: PreviewSessionController?

    struct PreviewSessionController {
        var isRunning: @MainActor () -> Bool
        var start: @MainActor () async throws -> Void
        var stop: @MainActor () async -> Void
    }

    var isBatchDffRunning: Bool {
        batchDffTask != nil
    }

    var isBatchVQARunning: Bool {
        batchVQATask != nil
    }

    private func getOrCreateMetalDffPipeline() -> MetalDffPipeline? {
        if cachedMetalDffPipeline == nil {
            cachedMetalDffPipeline = try? MetalDffPipeline()
        }
        return cachedMetalDffPipeline
    }

    private var activeDevice: AVCaptureDevice?
    private var wideDevice: AVCaptureDevice?
    private var lidarDevice: AVCaptureDevice?
    private var discoveredDevicesById: [String: AVCaptureDevice] = [:]
    private var hasStarted = false
    private var hasInstalledSessionObservers = false
    private var lastSessionRuntimeError: String?
    private var lastInterruptionReason: String?

    private enum SessionConfigurationMode {
        case deviceOnly(AVCaptureDevice)
        case lidarWithDepth
    }

    var selectedCamera: SelectableCamera? {
        availableCameras.first(where: { $0.id == selectedCameraId }) ?? availableCameras.first
    }

    var activeCameraPosition: String {
        selectedCamera?.cameraPosition ?? "back_wide"
    }

    var calibratedDiopterRange: ClosedRange<Double>? {
        activeCalibrationLUT?.calibratedDiopterRange
    }

    override init() {
        self.previewSessionControllerOverride = nil
        super.init()
        refreshSavedBundles()
        refreshActiveCalibrationStatus()
    }

    init(hasStartedForTesting: Bool, previewSessionController: PreviewSessionController) {
        self.previewSessionControllerOverride = previewSessionController
        super.init()
        self.hasStarted = hasStartedForTesting
        refreshSavedBundles()
        refreshActiveCalibrationStatus()
    }

    func refreshActiveCalibrationStatus() {
        let machineId = DeviceHardwareInfo.readMachineIdentifier()
        let cameraPosition = activeCameraPosition
        activeCalibrationSource = CalibrationLUT.activeSource(
            machineId: machineId,
            cameraPosition: cameraPosition
        )
        activeCalibrationLUT = CalibrationLUT.loadActive(
            machineId: machineId,
            cameraPosition: cameraPosition
        )
    }

    func refreshSavedBundles(in root: URL = SceneBundleWriter.documentsDirectory()) {
        savedBundles = SceneBundleWriter.listSavedBundles(in: root)
        let savedIds = Set(savedBundles.map(\.id))

        if let currentLast = lastSavedBundle, !savedIds.contains(currentLast.id) {
            lastSavedBundle = savedBundles.first
            lastExportedSceneId = savedBundles.first?.id
        } else if lastSavedBundle == nil {
            lastSavedBundle = savedBundles.first
            lastExportedSceneId = savedBundles.first?.id
        } else if let currentLastId = lastExportedSceneId, !savedIds.contains(currentLastId) {
            lastExportedSceneId = savedBundles.first?.id
        }

        if let preview = lastDepthPreview, !savedIds.contains(preview.sceneId) {
            lastDepthPreview = nil
        }
    }

    /// Deletes the given scene bundles from disk and reconciles coordinator bundle state.
    @discardableResult
    func deleteBundles(
        _ bundles: [SavedSceneBundle],
        in root: URL = SceneBundleWriter.documentsDirectory()
    ) async -> BundleDeletionResult {
        guard !bundles.isEmpty else {
            return BundleDeletionResult(deletedIds: [], failures: [])
        }
        guard !phase.isBusy && !isBatchDffRunning && !isBatchVQARunning else {
            let busyMessage = CaptureError.captureInProgress.localizedDescription
            let failures = bundles.map {
                BundleDeletionFailure(bundleId: $0.id, message: busyMessage)
            }
            return BundleDeletionResult(deletedIds: [], failures: failures)
        }

        let result = await Task.detached(priority: .userInitiated) {
            SceneBundleWriter.deleteBundles(bundles)
        }.value

        refreshSavedBundles(in: root)

        if !result.deletedIds.isEmpty {
            appendLog("Deleted \(result.deletedIds.count) scene bundle(s).")
        }
        if !result.failures.isEmpty {
            appendLog("Failed to delete \(result.failures.count) scene bundle(s).")
        }

        return result
    }

    func start() async {
        guard !hasStarted else { return }
        hasStarted = true

        appendLog("Checking camera authorization...")
        let authorized = await requestCameraAuthorization()
        guard authorized else {
            phase = .failed(CaptureError.cameraPermissionDenied.localizedDescription)
            appendLog("Camera permission denied.")
            return
        }

        let wide = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
        let lidar = AVCaptureDevice.default(.builtInLiDARDepthCamera, for: .video, position: .back)
        self.wideDevice = wide
        self.lidarDevice = lidar
        discoverNonFixedFocusCameras()

        guard let lidar else {
            let msg = CaptureError.missingLidarDepthCamera.localizedDescription
            phase = .failed(msg)
            appendLog(msg)
            return
        }

        phase = .probing
        appendLog("Starting hardware capability probe on builtInLiDARDepthCamera...")

        do {
            try await configureSessionOnQueue(mode: .lidarWithDepth)
            try await startSessionRunningOnQueue()

            let diagnostics = await CapabilityProbe.runProbe(device: lidar) { [streamBuffer] in
                streamBuffer.getDepthCallbackCount()
            }

            self.probeDiagnostics = diagnostics
            self.captureMode = diagnostics.selectedMode
            appendLog("Probe finished: mode=\(diagnostics.selectedMode.rawValue), moved=\(diagnostics.lidarLensPositionMoved), depthActive=\(diagnostics.concurrentDepthActive)")
            appendLog("Probe notes: \(diagnostics.notes)")

            if diagnostics.selectedMode == .sequentialHandoff {
                guard let wide else {
                    phase = .failed(CaptureError.missingBackWideCamera.localizedDescription)
                    appendLog("Fallback failed: builtInWideAngleCamera unavailable.")
                    return
                }
                appendLog("Switching live preview session to builtInWideAngleCamera for sequential_handoff...")
                try await configureSessionOnQueue(mode: .deviceOnly(wide))
            }

            phase = .ready
            appendLog("Pipeline ready (\(captureMode.rawValue)).")
        } catch {
            phase = .failed(error.localizedDescription)
            appendLog("Startup failed: \(error.localizedDescription)")
        }
    }

    private func discoverNonFixedFocusCameras() {
        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [
                .builtInLiDARDepthCamera,
                .builtInWideAngleCamera,
                .builtInTelephotoCamera,
                .builtInUltraWideCamera,
                .builtInTrueDepthCamera
            ],
            mediaType: .video,
            position: .unspecified
        )

        var cameras: [SelectableCamera] = []
        var devicesById: [String: AVCaptureDevice] = [:]
        var seenPositions: Set<String> = []

        // Prefer builtInLiDARDepthCamera for back_wide when available.
        let orderedDevices = discovery.devices.sorted { lhs, rhs in
            if lhs.deviceType == .builtInLiDARDepthCamera && rhs.deviceType != .builtInLiDARDepthCamera {
                return true
            }
            if rhs.deviceType == .builtInLiDARDepthCamera && lhs.deviceType != .builtInLiDARDepthCamera {
                return false
            }
            return lhs.localizedName < rhs.localizedName
        }

        for device in orderedDevices {
            guard device.isFocusModeSupported(.locked),
                  device.isLockingFocusWithCustomLensPositionSupported else {
                continue
            }
            let camPos = Self.calibrationCameraPosition(for: device.deviceType, position: device.position)
            guard !seenPositions.contains(camPos) else { continue }
            seenPositions.insert(camPos)

            let supportsLiDAR = (device.deviceType == .builtInLiDARDepthCamera)
            let displayName: String
            switch camPos {
            case "back_wide":
                displayName = supportsLiDAR ? "Back Wide (LiDAR)" : "Back Wide"
            case "back_telephoto":
                displayName = "Back Telephoto"
            case "back_ultrawide":
                displayName = "Back Ultra Wide"
            case "front_wide":
                displayName = "Front Camera"
            default:
                displayName = device.localizedName
            }

            cameras.append(
                SelectableCamera(
                    id: device.uniqueID,
                    cameraPosition: camPos,
                    displayName: displayName,
                    supportsLiDAR: supportsLiDAR
                )
            )
            devicesById[device.uniqueID] = device
        }

        self.availableCameras = cameras
        self.discoveredDevicesById = devicesById
        if selectedCameraId.isEmpty || !cameras.contains(where: { $0.id == selectedCameraId }) {
            selectedCameraId = cameras.first(where: { $0.cameraPosition == "back_wide" })?.id ?? cameras.first?.id ?? ""
        }
        refreshActiveCalibrationStatus()
        appendLog("Discovered \(cameras.count) non-fixed-focus camera(s): \(cameras.map(\.cameraPosition).joined(separator: ", "))")
    }

    func selectCamera(id: String) {
        guard !phase.isBusy && !isBatchDffRunning && !isBatchVQARunning,
              id != selectedCameraId,
              let target = availableCameras.first(where: { $0.id == id }),
              let targetDevice = discoveredDevicesById[id] else {
            return
        }
        selectedCameraId = id
        refreshActiveCalibrationStatus()
        Task {
            do {
                if target.supportsLiDAR && captureMode == .singleSession {
                    try await configureSessionOnQueue(mode: .lidarWithDepth)
                } else if target.supportsLiDAR, let wideDevice {
                    try await configureSessionOnQueue(mode: .deviceOnly(wideDevice))
                } else {
                    try await configureSessionOnQueue(mode: .deviceOnly(targetDevice))
                }
                if !session.isRunning {
                    try await startSessionRunningOnQueue()
                }
                appendLog("Switched active camera to \(target.displayName) (\(target.cameraPosition)).")
            } catch {
                appendLog("Camera switch failed: \(error.localizedDescription)")
            }
        }
    }

    func triggerCapture() {
        guard !phase.isBusy && !isBatchDffRunning && !isBatchVQARunning else { return }
        Task {
            await executeCapturePipeline()
        }
    }

    func computeDepthPreview(
        for bundle: SavedSceneBundle,
        forceRerun: Bool = false,
        overrideDirectory: URL = SceneBundleWriter.documentsDirectory()
    ) async throws -> DepthPreviewPackage {
        let dffURL = bundle.url.appendingPathComponent("dff_depth.bin")
        let needsMetalRun = forceRerun || !FileManager.default.fileExists(atPath: dffURL.path)

        if needsMetalRun {
            guard !phase.isBusy && !isBatchDffRunning && !isBatchVQARunning else {
                throw CaptureError.captureInProgress
            }
            guard let pipeline = getOrCreateMetalDffPipeline() else {
                throw DffPipelineError.metalUnavailable("Metal pipeline unavailable")
            }

            let previousPhase = phase
            phase = .runningDfF
            defer {
                phase = hasStarted ? .ready : previousPhase
            }

            let pkg = try await Task.detached(priority: .userInitiated) {
                try Self.runSingleSceneDfFAndBuildPreview(
                    bundleURL: bundle.url,
                    pipeline: pipeline,
                    overrideDirectory: overrideDirectory
                )
            }.value

            self.lastDepthPreview = pkg
            if forceRerun {
                if let m = pkg.metrics {
                    appendLog(
                        String(
                            format: "Reran DfF for %@ in %.1f ms | AbsRel=%.3f RMSE=%.3fm",
                            bundle.id,
                            pkg.reconstructionLatencyMs ?? 0,
                            m.absRel,
                            m.rmseMeters
                        )
                    )
                } else {
                    appendLog("Reran DfF for \(bundle.id)")
                }
            }
            return pkg
        }

        let pkg = try await Task.detached(priority: .userInitiated) {
            try DepthMetricsAndPreview.buildPreviewPackage(bundleURL: bundle.url)
        }.value
        self.lastDepthPreview = pkg
        return pkg
    }

    func cancelBatchDff() {
        batchDffCancelRequested = true
        if let current = batchDffProgress {
            batchDffProgress = BatchDffProgress(
                completed: current.completed,
                total: current.total,
                currentSceneId: current.currentSceneId,
                isCancelling: true
            )
        }
    }

    @discardableResult
    func rerunDffBatch(
        for bundles: [SavedSceneBundle],
        overrideDirectory: URL = SceneBundleWriter.documentsDirectory()
    ) async -> BatchDffSummary {
        guard !bundles.isEmpty else {
            let empty = BatchDffSummary(totalRequested: 0, outcomes: [], wasCancelled: false)
            lastBatchDffSummary = empty
            return empty
        }
        guard !phase.isBusy && batchDffTask == nil && batchVQATask == nil else {
            return BatchDffSummary(totalRequested: bundles.count, outcomes: [], wasCancelled: true)
        }
        guard let pipeline = getOrCreateMetalDffPipeline() else {
            let outcomes = bundles.map {
                BatchDffBundleOutcome(
                    sceneId: $0.id,
                    bundleURL: $0.url,
                    metrics: nil,
                    latencyMs: nil,
                    memorySnapshot: nil,
                    errorMessage: DffPipelineError.metalUnavailable("Metal pipeline unavailable").localizedDescription
                )
            }
            let summary = BatchDffSummary(totalRequested: bundles.count, outcomes: outcomes, wasCancelled: false)
            lastBatchDffSummary = summary
            return summary
        }

        batchDffCancelRequested = false
        lastBatchDffSummary = nil
        let previousPhase = phase
        let shouldResumeCapture = isPreviewSessionRunning()
        phase = .runningDfF
        await waitForPendingPreviewSync()

        if isPreviewSessionRunning() {
            await stopPreviewSession()
        }

        let task = Task<BatchDffSummary, Never> { @MainActor [weak self] in
            guard let self else {
                return BatchDffSummary(totalRequested: bundles.count, outcomes: [], wasCancelled: true)
            }
            var outcomes: [BatchDffBundleOutcome] = []
            outcomes.reserveCapacity(bundles.count)

            for (idx, bundle) in bundles.enumerated() {
                if self.batchDffCancelRequested || Task.isCancelled {
                    break
                }
                self.batchDffProgress = BatchDffProgress(
                    completed: idx,
                    total: bundles.count,
                    currentSceneId: bundle.id,
                    isCancelling: self.batchDffCancelRequested
                )

                let shouldRefreshPreview = (bundle.id == self.lastSavedBundle?.id || bundle.id == self.lastDepthPreview?.sceneId)

                let (outcome, refreshedPreview) = await Task.detached(priority: .userInitiated) {
                    autoreleasepool {
                        do {
                            if shouldRefreshPreview {
                                let pkg = try Self.runSingleSceneDfFAndBuildPreview(
                                    bundleURL: bundle.url,
                                    pipeline: pipeline,
                                    overrideDirectory: overrideDirectory
                                )
                                let outcome = BatchDffBundleOutcome(
                                    sceneId: bundle.id,
                                    bundleURL: bundle.url,
                                    metrics: pkg.metrics,
                                    latencyMs: pkg.reconstructionLatencyMs,
                                    memorySnapshot: pkg.memorySnapshot,
                                    errorMessage: nil
                                )
                                return (outcome, pkg as DepthPreviewPackage?)
                            } else {
                                let runMeta = try Self.runSingleSceneDfFMetricsOnly(
                                    bundleURL: bundle.url,
                                    pipeline: pipeline,
                                    overrideDirectory: overrideDirectory
                                )
                                let outcome = BatchDffBundleOutcome(
                                    sceneId: bundle.id,
                                    bundleURL: bundle.url,
                                    metrics: runMeta.lidarMetrics,
                                    latencyMs: runMeta.latencyMs,
                                    memorySnapshot: runMeta.memorySnapshot,
                                    errorMessage: nil
                                )
                                return (outcome, nil as DepthPreviewPackage?)
                            }
                        } catch {
                            let outcome = BatchDffBundleOutcome(
                                sceneId: bundle.id,
                                bundleURL: bundle.url,
                                metrics: nil,
                                latencyMs: nil,
                                memorySnapshot: nil,
                                errorMessage: error.localizedDescription
                            )
                            return (outcome, nil as DepthPreviewPackage?)
                        }
                    }
                }.value

                if let refreshedPreview {
                    self.lastDepthPreview = refreshedPreview
                }
                outcomes.append(outcome)
                self.batchDffProgress = BatchDffProgress(
                    completed: idx + 1,
                    total: bundles.count,
                    currentSceneId: nil,
                    isCancelling: self.batchDffCancelRequested
                )
            }

            let cancelled = self.batchDffCancelRequested || Task.isCancelled
            let summary = BatchDffSummary(
                totalRequested: bundles.count,
                outcomes: outcomes,
                wasCancelled: cancelled
            )
            return summary
        }

        batchDffTask = task
        let summary = await task.value
        batchDffTask = nil
        batchDffProgress = nil
        batchDffCancelRequested = false
        cachedMetalDffPipeline = nil
        lastBatchDffSummary = summary
        phase = hasStarted ? .ready : previousPhase

        if shouldResumeCapture {
            await resumeCaptureSessionIfNeeded()
        }

        appendLog(
            "Batch DfF finished: \(summary.succeededCount)/\(summary.totalRequested) succeeded, \(summary.failedCount) failed, \(summary.cancelledCount) cancelled."
        )
        return summary
    }

    func cancelBatchVQA() {
        batchVQACancelRequested = true
        if let current = batchVQAProgress {
            batchVQAProgress = BatchVQAProgress(
                completedScenes: current.completedScenes,
                totalScenes: current.totalScenes,
                currentSceneId: current.currentSceneId,
                currentSceneRunIndex: current.currentSceneRunIndex,
                currentSceneRunTotal: current.currentSceneRunTotal,
                currentTaskLabel: current.currentTaskLabel,
                completedRuns: current.completedRuns,
                skippedRuns: current.skippedRuns,
                failedRuns: current.failedRuns,
                isCancelling: true
            )
        }
    }

    @discardableResult
    func runVQABatch(
        for bundles: [SavedSceneBundle],
        preset: VLMModelPreset = .primary,
        pairs: [EvaluationConditionPair] = EvaluationConditionPair.allFive,
        generationConfig: VLMGenerationConfig = VLMGenerationConfig(maxTokens: 128, temperature: 0.0),
        runnerFactory: @escaping @Sendable (String) -> any OnDeviceVLMRunner = { VLMRunnerFactory.makeRunner(forModelId: $0) },
        sampler: any SystemResourceSampling = LiveSystemResourceSampler(),
        onSceneFinished: (@MainActor @Sendable (BatchVQABundleOutcome) -> Void)? = nil
    ) async -> BatchVQASummary {
        guard !bundles.isEmpty else {
            let empty = BatchVQASummary(totalRequested: 0, outcomes: [], wasCancelled: false, abortedForMemory: false)
            lastBatchVQASummary = empty
            return empty
        }
        guard !phase.isBusy && batchDffTask == nil && batchVQATask == nil else {
            return BatchVQASummary(totalRequested: bundles.count, outcomes: [], wasCancelled: true, abortedForMemory: false)
        }

        batchVQACancelRequested = false
        lastBatchVQASummary = nil
        let shouldResumeCapture = isPreviewSessionRunning()
        await releaseResourcesForVLM()

        let previousIdleTimer = UIApplication.shared.isIdleTimerDisabled
        UIApplication.shared.isIdleTimerDisabled = true
        defer {
            UIApplication.shared.isIdleTimerDisabled = previousIdleTimer
        }

        let task = Task<BatchVQASummary, Never> { @MainActor [weak self] in
            guard let self else {
                return BatchVQASummary(totalRequested: bundles.count, outcomes: [], wasCancelled: true, abortedForMemory: false)
            }
            return await BatchVQAExecutor.runBatch(
                bundles: bundles,
                preset: preset,
                pairs: pairs,
                generationConfig: generationConfig,
                resourceReleaser: self,
                runnerFactory: runnerFactory,
                sampler: sampler,
                isCancelled: { [weak self] in
                    self?.batchVQACancelRequested ?? true
                },
                onProgress: { [weak self] progress in
                    self?.batchVQAProgress = progress
                },
                onSceneFinished: onSceneFinished
            )
        }

        batchVQATask = task
        let summary = await task.value
        batchVQATask = nil
        batchVQAProgress = nil
        batchVQACancelRequested = false
        lastBatchVQASummary = summary

        if shouldResumeCapture {
            await resumeCaptureSessionIfNeeded()
        }

        appendLog(
            "Batch VQA finished: \(summary.succeededCount)/\(summary.totalRequested) scenes OK, runs completed=\(summary.totalRunsCompleted), skipped=\(summary.totalRunsSkipped), failed=\(summary.totalRunsFailed)."
        )
        return summary
    }

    private nonisolated static func validateActiveLUT(
        forBundleAt bundleURL: URL,
        cameraPosition: String = "back_wide",
        overrideDirectory: URL
    ) throws -> (metadata: SceneBundleMetadata, lut: CalibrationLUT, source: CalibrationSource) {
        let metaURL = bundleURL.appendingPathComponent("metadata.json")
        let metaData = try Data(contentsOf: metaURL)
        let metadata = try JSONDecoder().decode(SceneBundleMetadata.self, from: metaData)
        let resolvedCameraPosition = metadata.device.cameraPosition ?? cameraPosition
        guard let activeLUT = CalibrationLUT.loadActive(
            machineId: metadata.device.machineId,
            cameraPosition: resolvedCameraPosition,
            overrideDirectory: overrideDirectory
        ) else {
            throw CaptureError.focusCalibrationUnavailable(
                "No compatible calibration LUT for \(metadata.device.machineId) \(resolvedCameraPosition). Calibrate this camera first before running DfF."
            )
        }
        let source = CalibrationLUT.activeSource(
            machineId: metadata.device.machineId,
            cameraPosition: resolvedCameraPosition,
            overrideDirectory: overrideDirectory
        )
        return (metadata, activeLUT, source)
    }

    private nonisolated static func runSingleSceneDfFAndBuildPreview(
        bundleURL: URL,
        pipeline: MetalDffPipeline,
        overrideDirectory: URL
    ) throws -> DepthPreviewPackage {
        let (_, activeLUT, calSource) = try validateActiveLUT(
            forBundleAt: bundleURL,
            overrideDirectory: overrideDirectory
        )
        let dffResult = try pipeline.processSceneBundle(
            at: bundleURL,
            lut: activeLUT,
            overrideDirectory: overrideDirectory
        )
        let previewBase = try DepthMetricsAndPreview.buildPreviewPackage(
            bundleURL: bundleURL,
            reconstructionResult: dffResult
        )
        let runMeta = DffRunMetadata.make(
            result: dffResult,
            lut: activeLUT,
            calibrationSource: calSource,
            metrics: previewBase.metrics
        )
        try DffRunMetadataStore.save(runMeta, to: bundleURL)
        return DepthPreviewPackage(
            sceneId: previewBase.sceneId,
            rgbImage: previewBase.rgbImage,
            dffColorImage: previewBase.dffColorImage,
            lidarColorImage: previewBase.lidarColorImage,
            minMeters: previewBase.minMeters,
            maxMeters: previewBase.maxMeters,
            metrics: previewBase.metrics,
            lidarCoverage: previewBase.lidarCoverage,
            reconstructionLatencyMs: previewBase.reconstructionLatencyMs,
            memorySnapshot: previewBase.memorySnapshot,
            dffRunMetadata: runMeta
        )
    }

    private nonisolated static func runSingleSceneDfFMetricsOnly(
        bundleURL: URL,
        pipeline: MetalDffPipeline,
        overrideDirectory: URL
    ) throws -> DffRunMetadata {
        let (meta, activeLUT, calSource) = try validateActiveLUT(
            forBundleAt: bundleURL,
            overrideDirectory: overrideDirectory
        )
        let dffResult = try pipeline.processSceneBundle(
            at: bundleURL,
            lut: activeLUT,
            overrideDirectory: overrideDirectory
        )

        let metrics: DepthComparisonMetrics?
        let lidarDepthURL = bundleURL.appendingPathComponent(meta.lidar.depthFile)
        let lidarConfURL = bundleURL.appendingPathComponent(meta.lidar.confidenceFile)
        if FileManager.default.fileExists(atPath: lidarDepthURL.path),
           FileManager.default.fileExists(atPath: lidarConfURL.path) {
            let dffDepth = try DffDepthBinary.read(
                from: dffResult.dffDepthURL,
                width: meta.intrinsics.rgb.width,
                height: meta.intrinsics.rgb.height
            )
            let lidarDepth = try DffDepthBinary.read(
                from: lidarDepthURL,
                width: meta.lidar.width,
                height: meta.lidar.height
            )
            let lidarConf = [UInt8](try Data(contentsOf: lidarConfURL))
            metrics = DepthMetricsAndPreview.evaluate(
                sceneId: meta.sceneId,
                dffDepth: dffDepth,
                rgbIntrinsics: meta.intrinsics.rgb,
                lidarDepth: lidarDepth,
                lidarConfidence: lidarConf,
                lidarIntrinsics: meta.intrinsics.lidar
            )
        } else {
            metrics = nil
        }

        let runMeta = DffRunMetadata.make(
            result: dffResult,
            lut: activeLUT,
            calibrationSource: calSource,
            metrics: metrics
        )
        try DffRunMetadataStore.save(runMeta, to: bundleURL)
        return runMeta
    }

    private func stopCaptureSessionForProcessing() async {
        let captureSession = self.session
        let queue = self.captureQueue
        let buffer = self.streamBuffer
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            queue.async {
                if captureSession.isRunning {
                    captureSession.stopRunning()
                }
                buffer.setRetainLatestRGB(false)
                buffer.resetBuffers()
                continuation.resume()
            }
        }
    }

    /// Evaluates a candidate `CalibrationLUT` on a saved bundle into a temporary binary without overwriting
    /// `Documents/calibration_lut.json` or the bundle's stored `dff_depth.bin`.
    func previewDepth(for bundle: SavedSceneBundle, usingCandidateLUT lut: CalibrationLUT) async throws -> DepthPreviewPackage {
        guard let pipeline = getOrCreateMetalDffPipeline() else {
            throw DffPipelineError.metalUnavailable("Metal pipeline unavailable")
        }
        let tempDepthURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("candidate_preview_\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: tempDepthURL) }

        let reconstructionResult = try await Task.detached(priority: .userInitiated) {
            try pipeline.processSceneBundle(
                at: bundle.url,
                lut: lut,
                destinationURL: tempDepthURL
            )
        }.value

        return try await Task.detached(priority: .userInitiated) {
            try DepthMetricsAndPreview.buildPreviewPackage(
                bundleURL: bundle.url,
                reconstructionResult: reconstructionResult
            )
        }.value
    }

    nonisolated static func calibrationCameraPosition(
        for deviceType: AVCaptureDevice.DeviceType,
        position: AVCaptureDevice.Position = .back
    ) -> String {
        if position == .front {
            return "front_wide"
        }
        switch deviceType {
        case .builtInWideAngleCamera, .builtInLiDARDepthCamera:
            return "back_wide"
        case .builtInTelephotoCamera:
            return "back_telephoto"
        case .builtInUltraWideCamera:
            return "back_ultrawide"
        default:
            return "other"
        }
    }

    private struct SweepBundleCaptureResult {
        let saved: SavedSceneBundle
        let refWidth: Int
        let refHeight: Int
        let dffWorkWidth: Int
        let dffWorkHeight: Int
        let refLuma: [Float]
        var sweepLumas: [[Float]]
        var sweepLumasU8: [[UInt8]]
        let sweepFocusSize: (width: Int, height: Int)?
        var sweepActualLens: [Float]
    }

    /// Captures a uniform `[0.0, 1.0]` lens-position focal sweep paired with LiDAR + reference RGB
    /// and saves a `Scene Bundle v1` without requiring an existing `CalibrationLUT`.
    func captureCalibrationBundle(
        frameCount: Int = DiopterSchedule.defaultFrameCount
    ) async throws -> SavedSceneBundle {
        guard !phase.isBusy else {
            throw CaptureError.captureInProgress
        }
        let resolvedCount = min(max(frameCount, DiopterSchedule.minFrameCount), DiopterSchedule.maxFrameCount)
        let machineId = DeviceHardwareInfo.readMachineIdentifier()
        let nominalLUT = CalibrationLUT.loadActive(machineId: machineId, cameraPosition: "back_wide")
        let schedule = try DiopterSchedule.buildCalibrationSweep(
            frameCount: resolvedCount,
            uMin: 0.0,
            uMax: 1.0,
            nominalCalibration: nominalLUT
        )
        let diopterRange: [Double]
        if let first = schedule.first, let last = schedule.last, first.targetDiopter > 0, last.targetDiopter > 0 {
            diopterRange = [first.targetDiopter, last.targetDiopter]
        } else {
            diopterRange = [DiopterSchedule.defaultNearDiopter, DiopterSchedule.defaultFarDiopter]
        }

        let selectedMode = captureMode
        do {
            let result = try await performSweepAndSaveBundle(
                schedule: schedule,
                activeLUT: nil,
                diopterRange: diopterRange,
                retainLumaForDfF: false
            )
            await restoreReadyPreviewState(mode: selectedMode, wideDevice: wideDevice, lidarDevice: lidarDevice)
            phase = .ready
            return result.saved
        } catch {
            await restoreReadyPreviewState(mode: selectedMode, wideDevice: wideDevice, lidarDevice: lidarDevice)
            phase = .failed(error.localizedDescription)
            throw error
        }
    }

    private func executeCapturePipeline() async {
        let currentFrameCount = min(max(frameCount, DiopterSchedule.minFrameCount), DiopterSchedule.maxFrameCount)
        let currentNearDiopter = nearDiopter
        let currentFarDiopter = farDiopter
        let selectedMode = captureMode
        let targetCamera = selectedCamera
        let isBackWide = (targetCamera?.cameraPosition ?? "back_wide") == "back_wide"

        let sweepDevice: AVCaptureDevice
        let captureLidar: Bool
        if isBackWide {
            guard let lidarDevice else {
                phase = .failed(CaptureError.missingLidarDepthCamera.localizedDescription)
                return
            }
            if selectedMode == .singleSession {
                sweepDevice = lidarDevice
            } else {
                guard let wideDevice else {
                    phase = .failed(CaptureError.missingBackWideCamera.localizedDescription)
                    return
                }
                sweepDevice = wideDevice
            }
            captureLidar = true
        } else {
            guard let targetId = targetCamera?.id, let dev = discoveredDevicesById[targetId] else {
                phase = .failed(CaptureError.missingBackWideCamera.localizedDescription)
                return
            }
            sweepDevice = dev
            captureLidar = false
        }

        do {
            let cameraPosition = targetCamera?.cameraPosition
                ?? Self.calibrationCameraPosition(for: sweepDevice.deviceType, position: sweepDevice.position)
            let machineId = DeviceHardwareInfo.readMachineIdentifier()
            let activeLUT = CalibrationLUT.loadActive(
                machineId: machineId,
                cameraPosition: cameraPosition
            )

            let schedule: [DiopterStep]
            let retainLumaForDfF: Bool
            if let activeLUT {
                schedule = try DiopterSchedule.build(
                    frameCount: currentFrameCount,
                    nearDiopter: currentNearDiopter,
                    farDiopter: currentFarDiopter,
                    calibration: activeLUT
                )
                retainLumaForDfF = true
                if let first = schedule.first, let last = schedule.last,
                   first.targetDiopter != currentNearDiopter || last.targetDiopter != currentFarDiopter {
                    appendLog(
                        String(
                            format: "Clamped focal sweep to calibration coverage: %.2f–%.2f D",
                            first.targetDiopter,
                            last.targetDiopter
                        )
                    )
                }
            } else {
                schedule = try DiopterSchedule.buildCalibrationSweep(
                    frameCount: currentFrameCount,
                    uMin: 0.0,
                    uMax: 1.0,
                    nominalCalibration: nil
                )
                retainLumaForDfF = false
                appendLog("No calibration LUT for \(cameraPosition); capturing uniform lensPosition stack (DfF gated until calibrated).")
            }

            let diopterRange = [
                schedule.first?.targetDiopter ?? currentNearDiopter,
                schedule.last?.targetDiopter ?? currentFarDiopter
            ]

            var sweepResult = try await performSweepAndSaveBundle(
                schedule: schedule,
                activeLUT: activeLUT,
                diopterRange: diopterRange,
                retainLumaForDfF: retainLumaForDfF,
                sweepDeviceOverride: sweepDevice,
                cameraPositionOverride: cameraPosition,
                captureLidar: captureLidar
            )

            // 4b. Run On-Device Classical DfF in Metal/Accelerate, export dff_depth.bin, and immediately drop stack buffers.
            if retainLumaForDfF, let activeLUT, let pipeline = getOrCreateMetalDffPipeline() {
                phase = .runningDfF
                let saved = sweepResult.saved
                let refLuma = sweepResult.refLuma
                let dffWorkW = sweepResult.dffWorkWidth
                let dffWorkH = sweepResult.dffWorkHeight
                let refWidth = sweepResult.refWidth
                let refHeight = sweepResult.refHeight
                var capturedLumas = sweepResult.sweepLumas
                var capturedLumasU8 = sweepResult.sweepLumasU8
                let capturedFocusSize = sweepResult.sweepFocusSize
                let capturedLens = sweepResult.sweepActualLens
                sweepResult.sweepLumas.removeAll(keepingCapacity: false)
                sweepResult.sweepLumasU8.removeAll(keepingCapacity: false)
                sweepResult.sweepActualLens.removeAll(keepingCapacity: false)

                do {
                    let dffURL = saved.url.appendingPathComponent("dff_depth.bin")
                    let dffResult: DffReconstructionResult
                    if !capturedLumasU8.isEmpty,
                       let focusSize = capturedFocusSize,
                       focusSize.width >= dffWorkW,
                       focusSize.height >= dffWorkH {
                        let u8Stack = capturedLumasU8
                        capturedLumasU8.removeAll(keepingCapacity: false)
                        dffResult = try await Task.detached(priority: .userInitiated) {
                            try pipeline.reconstructFromHighResU8Frames(
                                sceneId: saved.id,
                                referenceLuma: refLuma,
                                frameLumasU8: u8Stack,
                                focusWidth: focusSize.width,
                                focusHeight: focusSize.height,
                                lensPositions: capturedLens,
                                workingWidth: dffWorkW,
                                workingHeight: dffWorkH,
                                outputWidth: refWidth,
                                outputHeight: refHeight,
                                lut: activeLUT,
                                destinationURL: dffURL
                            )
                        }.value
                    } else {
                        let fStack = capturedLumas
                        capturedLumas.removeAll(keepingCapacity: false)
                        dffResult = try await Task.detached(priority: .userInitiated) {
                            try pipeline.reconstructFromLumaFrames(
                                sceneId: saved.id,
                                referenceLuma: refLuma,
                                frameLumas: fStack,
                                lensPositions: capturedLens,
                                workingWidth: dffWorkW,
                                workingHeight: dffWorkH,
                                outputWidth: refWidth,
                                outputHeight: refHeight,
                                lut: activeLUT,
                                destinationURL: dffURL
                            )
                        }.value
                    }

                    let calSource = CalibrationLUT.activeSource(
                        machineId: machineId,
                        cameraPosition: cameraPosition
                    )
                    let previewBase = try await Task.detached(priority: .userInitiated) {
                        try DepthMetricsAndPreview.buildPreviewPackage(
                            bundleURL: saved.url,
                            reconstructionResult: dffResult
                        )
                    }.value
                    let runMeta = DffRunMetadata.make(
                        result: dffResult,
                        lut: activeLUT,
                        calibrationSource: calSource,
                        metrics: previewBase.metrics
                    )
                    try? DffRunMetadataStore.save(runMeta, to: saved.url)
                    let previewPkg = DepthPreviewPackage(
                        sceneId: previewBase.sceneId,
                        rgbImage: previewBase.rgbImage,
                        dffColorImage: previewBase.dffColorImage,
                        lidarColorImage: previewBase.lidarColorImage,
                        minMeters: previewBase.minMeters,
                        maxMeters: previewBase.maxMeters,
                        metrics: previewBase.metrics,
                        lidarCoverage: previewBase.lidarCoverage,
                        reconstructionLatencyMs: previewBase.reconstructionLatencyMs,
                        memorySnapshot: previewBase.memorySnapshot,
                        dffRunMetadata: runMeta
                    )

                    lastDepthPreview = previewPkg
                    if let m = previewPkg.metrics {
                        appendLog(
                            String(
                                format: "DfF done in %.1f ms | AbsRel=%.3f RMSE=%.3fm | RAM pre=%.1f peak=%.1f post=%.1f MB",
                                dffResult.latencyMs,
                                m.absRel,
                                m.rmseMeters,
                                dffResult.memorySnapshot.preMB,
                                dffResult.memorySnapshot.peakMB,
                                dffResult.memorySnapshot.postMB
                            )
                        )
                    } else {
                        appendLog(String(format: "DfF done in %.1f ms", dffResult.latencyMs))
                    }
                } catch {
                    capturedLumas.removeAll(keepingCapacity: false)
                    capturedLumasU8.removeAll(keepingCapacity: false)
                    appendLog("DfF reconstruction failed: \(error.localizedDescription)")
                }
            } else {
                sweepResult.sweepLumas.removeAll(keepingCapacity: false)
                sweepResult.sweepLumasU8.removeAll(keepingCapacity: false)
                sweepResult.sweepActualLens.removeAll(keepingCapacity: false)
                appendLog("Skipped DfF: Metal device unavailable")
            }

            // 5. Restore preview state for next capture.
            await restoreReadyPreviewState(mode: selectedMode, wideDevice: wideDevice, lidarDevice: lidarDevice)
            phase = .ready
        } catch {
            appendLog("Capture failed: \(error.localizedDescription)")
            await restoreReadyPreviewState(mode: selectedMode, wideDevice: wideDevice, lidarDevice: lidarDevice)
            phase = .failed(error.localizedDescription)
        }
    }

    private func performSweepAndSaveBundle(
        schedule: [DiopterStep],
        activeLUT: CalibrationLUT?,
        diopterRange: [Double],
        retainLumaForDfF: Bool,
        sweepDeviceOverride: AVCaptureDevice? = nil,
        cameraPositionOverride: String? = nil,
        captureLidar: Bool = true
    ) async throws -> SweepBundleCaptureResult {
        let selectedMode = captureMode
        lastCaptureLidarWarning = nil
        let sweepDevice: AVCaptureDevice
        if let sweepDeviceOverride {
            sweepDevice = sweepDeviceOverride
        } else {
            guard let lidarDevice else {
                throw CaptureError.missingLidarDepthCamera
            }
            if selectedMode == .singleSession {
                sweepDevice = lidarDevice
            } else {
                guard let wideDevice else {
                    throw CaptureError.missingBackWideCamera
                }
                sweepDevice = wideDevice
            }
        }
        let resolvedCameraPosition = cameraPositionOverride
            ?? Self.calibrationCameraPosition(for: sweepDevice.deviceType, position: sweepDevice.position)

        var stagingSession: SceneBundleWriter.StagingSession?
        var lidarSnapshot: CapturedLidarSnapshot?
        var aeWbConstant = true
        var capturedCount = 0
        var sweepLumas: [[Float]] = []
        var sweepLumasU8: [[UInt8]] = []
        var sweepFocusSize: (width: Int, height: Int)?
        var sweepActualLens: [Float] = []
        if retainLumaForDfF {
            sweepLumas.reserveCapacity(schedule.count)
            sweepLumasU8.reserveCapacity(schedule.count)
        }
        sweepActualLens.reserveCapacity(schedule.count)

        do {
            var workW = activeLUT?.workingWidth ?? 640
            var workH = activeLUT?.workingHeight ?? 480

            let staging = try SceneBundleWriter.StagingSession()
            stagingSession = staging

            phase = .lockingAEAWB
            await waitForPendingPreviewSync()

            // Ensure session starts on the right camera for the chosen mode.
            if captureLidar, selectedMode == .singleSession, let lidarDevice {
                if activeDevice?.uniqueID != lidarDevice.uniqueID {
                    try await configureSessionOnQueue(mode: .lidarWithDepth)
                }
            } else if activeDevice?.uniqueID != sweepDevice.uniqueID {
                try await configureSessionOnQueue(mode: .deviceOnly(sweepDevice))
            }
            if !session.isRunning {
                try await startSessionRunningOnQueue()
            }

            // 1. Wait briefly for AE/AWB settle and lock before sweep.
            appendLog("Waiting for AE/AWB settle and locking...")
            await waitForAEAWBSettle(device: sweepDevice, timeoutNs: 450_000_000)
            let (lockedExp, lockedWB) = try await lockAEAndAWB(on: sweepDevice, limitSweepExposure: true)
            self.lockedExposure = lockedExp
            self.lockedWhiteBalance = lockedWB
            self.isAEAWBLocked = true
            appendLog(
                String(
                    format: "Locked AE(%.4fs, ISO %.0f) WB(R:%.2f G:%.2f B:%.2f)",
                    lockedExp.durationSeconds,
                    lockedExp.iso,
                    lockedWB.redGain,
                    lockedWB.greenGain,
                    lockedWB.blueGain
                )
            )

            // 2. Focal sweep.
            streamBuffer.setRetainLatestRGB(false)
            let preSweepStats = streamBuffer.stats()
            appendLog("Pre-sweep stream: rgbCount=\(preSweepStats.rgbCount) lastRgbNs=\(preSweepStats.lastRgbNs) depthCount=\(preSweepStats.depthCount) lastDepthNs=\(preSweepStats.lastDepthNs) syncClockNs=\(currentSessionClockNs()) hostClockNs=\(currentHostClockNs())")

            for step in schedule {
                phase = .sweeping(currentFrame: step.frameIndex + 1, totalFrames: schedule.count)

                try await setFocusLocked(device: sweepDevice, lensPosition: step.lensPosition)
                let actualLens = await waitForLensSettle(device: sweepDevice, target: step.lensPosition, timeoutNs: 160_000_000)

                // Small optical flush margin so the captured frame was exposed after lens settle.
                try await Task.sleep(nanoseconds: 15_000_000)
                let minTimestampNs = currentSessionClockNs()

                let rgbSample = try await waitForNextRGBFrame(afterTimestampNs: minTimestampNs, timeoutSeconds: 1.5)
                let frameW = CVPixelBufferGetWidth(rgbSample.pixelBuffer)
                let frameH = CVPixelBufferGetHeight(rgbSample.pixelBuffer)
                if let activeLUT {
                    let orientedWork = activeLUT.orientedWorkingResolution(forWidth: frameW, height: frameH)
                    workW = orientedWork.width
                    workH = orientedWork.height
                }

                let frameExpDuration = CMTimeGetSeconds(sweepDevice.exposureDuration)
                let frameISO = Double(sweepDevice.iso)
                let wb = sweepDevice.deviceWhiteBalanceGains
                let frameWB = LockedWhiteBalanceMetadata(
                    redGain: wb.redGain,
                    greenGain: wb.greenGain,
                    blueGain: wb.blueGain
                )

                if !isFrameAEAWBConstant(
                    exposureDurationSeconds: frameExpDuration,
                    iso: frameISO,
                    wb: frameWB,
                    lockedExp: lockedExp,
                    lockedWB: lockedWB
                ) {
                    aeWbConstant = false
                }

                let frame = CapturedRGBFrame(
                    frameIndex: step.frameIndex,
                    lensPosition: step.lensPosition,
                    actualLensPosition: actualLens,
                    targetDiopter: step.targetDiopter,
                    timestampNs: rgbSample.timestampNs,
                    exposureDurationSeconds: frameExpDuration,
                    iso: frameISO,
                    whiteBalanceGains: frameWB,
                    pixelBuffer: rgbSample.pixelBuffer,
                    intrinsics: rgbSample.intrinsics
                )

                if retainLumaForDfF {
                    // Encode PNG and downsample luma immediately so CVPixelBuffer returns to AVFoundation's pool right away.
                    let useHighResFocus = (frameW >= workW * 2 && frameH >= workH * 2) && sweepLumas.isEmpty
                    if useHighResFocus,
                       (sweepFocusSize.map { $0.width == workW * 2 && $0.height == workH * 2 } ?? true) {
                        let focusW = workW * 2
                        let focusH = workH * 2
                        sweepFocusSize = (focusW, focusH)
                        let frameLumaU8 = try await Task.detached(priority: .userInitiated) {
                            try autoreleasepool {
                                try staging.appendFrame(frame)
                                return try FocalStackRegistration.downsampleBGRAPixelBufferToLumaU8(
                                    frame.pixelBuffer,
                                    targetWidth: focusW,
                                    targetHeight: focusH
                                )
                            }
                        }.value
                        sweepLumasU8.append(frameLumaU8)
                    } else {
                        if !sweepLumasU8.isEmpty, let prevFocus = sweepFocusSize {
                            sweepLumas = sweepLumasU8.map {
                                FocalStackRegistration.downsampleU8ToPlanarF(
                                    $0,
                                    srcWidth: prevFocus.width,
                                    srcHeight: prevFocus.height,
                                    dstWidth: workW,
                                    dstHeight: workH
                                )
                            }
                            sweepLumasU8.removeAll(keepingCapacity: false)
                            sweepFocusSize = nil
                        }
                        let frameLuma = try await Task.detached(priority: .userInitiated) {
                            try autoreleasepool {
                                try staging.appendFrame(frame)
                                return try FocalStackRegistration.downsampleBGRAPixelBufferToLuma(
                                    frame.pixelBuffer,
                                    targetWidth: workW,
                                    targetHeight: workH
                                )
                            }
                        }.value
                        sweepLumas.append(frameLuma)
                    }
                } else {
                    try await Task.detached(priority: .userInitiated) {
                        try autoreleasepool {
                            try staging.appendFrame(frame)
                        }
                    }.value
                }
                sweepActualLens.append(actualLens)
                capturedCount += 1
            }

            appendLog("Sweep captured \(capturedCount) frames; AE/AWB constant=\(aeWbConstant)")

            // 3. Paired LiDAR + Reference RGB acquisition (or Reference RGB only on non-LiDAR cameras).
            streamBuffer.setRetainLatestRGB(true)
            var handoffDurationMs: Double?
            var fallbackRefSample: (pixelBuffer: CVPixelBuffer, intrinsics: simd_float3x3?, timestampNs: Int64)?

            if captureLidar, let lidarDevice {
                if selectedMode == .sequentialHandoff {
                    phase = .handoffToLidar
                    let handoffStart = DispatchTime.now().uptimeNanoseconds
                    try await configureSessionOnQueue(mode: .lidarWithDepth)
                    _ = try await lockAEAndAWB(
                        on: lidarDevice,
                        targetExposure: lockedExp,
                        targetWB: lockedWB
                    )
                    try await unlockFocusToContinuousAutoFocus(device: lidarDevice)
                    try await Task.sleep(nanoseconds: 120_000_000)

                    phase = .capturingLidar
                    let minDepthTs = currentSessionClockNs()
                    let snapshot = try await capturePairedLidarAndReference(afterTimestampNs: minDepthTs)
                    let handoffEnd = DispatchTime.now().uptimeNanoseconds
                    handoffDurationMs = Double(handoffEnd - handoffStart) / 1_000_000.0
                    lidarSnapshot = snapshot
                    appendLog(String(format: "Sequential handoff completed in %.1f ms", handoffDurationMs ?? 0))
                } else {
                    phase = .capturingLidar
                    try await unlockFocusToContinuousAutoFocus(device: lidarDevice)
                    try await Task.sleep(nanoseconds: 120_000_000)
                    let minDepthTs = currentSessionClockNs()
                    let snapshot = try await capturePairedLidarAndReference(afterTimestampNs: minDepthTs)
                    lidarSnapshot = snapshot
                    appendLog("Single-session LiDAR snapshot captured (\(snapshot.width)x\(snapshot.height))")
                }
            } else {
                try await unlockFocusToContinuousAutoFocus(device: sweepDevice)
                try await Task.sleep(nanoseconds: 120_000_000)
                let minRgbTs = currentSessionClockNs()
                let rgbSample = try await waitForNextRGBFrame(afterTimestampNs: minRgbTs, timeoutSeconds: 1.5)
                fallbackRefSample = (rgbSample.pixelBuffer, rgbSample.intrinsics, rgbSample.timestampNs)
                appendLog("Captured reference RGB frame for non-LiDAR camera \(resolvedCameraPosition)")
            }
            streamBuffer.setRetainLatestRGB(false)

            if let resolvedLidar = lidarSnapshot {
                recordCapturedLidarCoverage(resolvedLidar.coverage, isFiltered: resolvedLidar.isFiltered)
            } else if captureLidar {
                throw CaptureError.frameCaptureTimedOut("Missing LiDAR snapshot")
            }

            // 4. Finalize Scene Bundle v1 atomically in background, then immediately release reference pixel buffer.
            phase = .writingBundle
            let probeMeta = probeDiagnostics?.metadata ?? ProbeMetadata(
                lidarDeviceSupportsLockedFocus: false,
                lidarLensPositionMoved: false,
                concurrentDepthActive: false,
                notes: "Probe metadata unavailable"
            )
            let deviceMeta = DeviceHardwareInfo.current(cameraPosition: resolvedCameraPosition)

            let capturedLidar = lidarSnapshot
            lidarSnapshot = nil
            guard let refPixelBuffer = capturedLidar?.referencePixelBuffer ?? fallbackRefSample?.pixelBuffer else {
                throw CaptureError.frameCaptureTimedOut("Missing reference RGB frame")
            }
            let refWidth = CVPixelBufferGetWidth(refPixelBuffer)
            let refHeight = CVPixelBufferGetHeight(refPixelBuffer)
            let refWork = activeLUT?.orientedWorkingResolution(forWidth: refWidth, height: refHeight)
                ?? (refHeight > refWidth ? (width: 480, height: 640) : (width: 640, height: 480))
            let dffWorkW = refWork.width
            let dffWorkH = refWork.height

            let (saved, refLuma) = try await Task.detached(priority: .userInitiated) {
                try autoreleasepool {
                    let refLuma: [Float]
                    if retainLumaForDfF {
                        refLuma = try FocalStackRegistration.downsampleBGRAPixelBufferToLuma(
                            refPixelBuffer,
                            targetWidth: dffWorkW,
                            targetHeight: dffWorkH
                        )
                    } else {
                        refLuma = []
                    }
                    let saved = try staging.finalize(
                        device: deviceMeta,
                        probe: probeMeta,
                        captureMode: selectedMode,
                        handoffDurationMs: handoffDurationMs,
                        diopterRange: diopterRange,
                        lockedExposure: lockedExp,
                        lockedWhiteBalance: lockedWB,
                        lidarSnapshot: capturedLidar,
                        fallbackReferencePixelBuffer: fallbackRefSample?.pixelBuffer,
                        fallbackReferenceIntrinsics: fallbackRefSample?.intrinsics,
                        fallbackTimestampNs: fallbackRefSample?.timestampNs ?? 0
                    )
                    return (saved, refLuma)
                }
            }.value

            lastSavedBundle = saved
            lastExportedSceneId = saved.id
            refreshSavedBundles()
            appendLog("Exported \(saved.id) (\(saved.frameCount ?? 0) frames)")

            return SweepBundleCaptureResult(
                saved: saved,
                refWidth: refWidth,
                refHeight: refHeight,
                dffWorkWidth: dffWorkW,
                dffWorkHeight: dffWorkH,
                refLuma: refLuma,
                sweepLumas: sweepLumas,
                sweepLumasU8: sweepLumasU8,
                sweepFocusSize: sweepFocusSize,
                sweepActualLens: sweepActualLens
            )
        } catch {
            sweepLumas.removeAll(keepingCapacity: false)
            sweepLumasU8.removeAll(keepingCapacity: false)
            sweepActualLens.removeAll(keepingCapacity: false)
            streamBuffer.setRetainLatestRGB(false)
            let errStats = streamBuffer.stats()
            appendLog("Post-error stream: rgbCount=\(errStats.rgbCount) lastRgbNs=\(errStats.lastRgbNs) depthCount=\(errStats.depthCount) lastDepthNs=\(errStats.lastDepthNs) dropped=\(streamBuffer.getDroppedCount()) dropReason=\(streamBuffer.getLastDropReason() ?? "none") running=\(session.isRunning) interrupted=\(session.isInterrupted) syncClockNs=\(currentSessionClockNs())")
            stagingSession?.cleanupIfNotFinalized()
            lidarSnapshot = nil
            throw error
        }
    }

    private func restoreReadyPreviewState(
        mode: CaptureMode,
        wideDevice: AVCaptureDevice?,
        lidarDevice: AVCaptureDevice?
    ) async {
        if let target = selectedCamera, !target.supportsLiDAR, let dev = discoveredDevicesById[target.id] {
            try? await configureSessionOnQueue(mode: .deviceOnly(dev))
        } else if mode == .sequentialHandoff, let wideDevice {
            try? await configureSessionOnQueue(mode: .deviceOnly(wideDevice))
        } else if mode == .singleSession, let lidarDevice, activeDevice?.uniqueID != lidarDevice.uniqueID {
            try? await configureSessionOnQueue(mode: .lidarWithDepth)
        }
        if let active = activeDevice {
            try? await unlockAllControls(device: active)
        } else if let fallback = wideDevice ?? lidarDevice {
            try? await unlockAllControls(device: fallback)
        }
        isAEAWBLocked = false
    }

    // MARK: - Session Configuration

    private func configureSessionOnQueue(mode: SessionConfigurationMode) async throws {
        let targetDevice: AVCaptureDevice
        switch mode {
        case .deviceOnly(let device):
            targetDevice = device
        case .lidarWithDepth:
            guard let lidar = lidarDevice else { throw CaptureError.missingLidarDepthCamera }
            targetDevice = lidar
        }

        let session = self.session
        let videoOutput = self.videoOutput
        let depthOutput = self.depthOutput
        let queue = self.captureQueue
        let filteringEnabled = self.isLidarFilteringEnabled

        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            queue.async { [weak self] in
                guard let self else {
                    continuation.resume(throwing: CaptureError.sessionConfigurationFailed("Coordinator deallocated"))
                    return
                }
                do {
                    session.beginConfiguration()
                    if session.canSetSessionPreset(.photo) {
                        session.sessionPreset = .photo
                    }

                    for input in session.inputs {
                        session.removeInput(input)
                    }

                    let input = try AVCaptureDeviceInput(device: targetDevice)
                    guard session.canAddInput(input) else {
                        session.commitConfiguration()
                        throw CaptureError.sessionConfigurationFailed("Cannot add input for \(targetDevice.localizedName)")
                    }
                    session.addInput(input)

                    if !session.outputs.contains(videoOutput) {
                        videoOutput.videoSettings = [
                            kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA)
                        ]
                        videoOutput.alwaysDiscardsLateVideoFrames = true
                        videoOutput.setSampleBufferDelegate(self, queue: queue)
                        guard session.canAddOutput(videoOutput) else {
                            session.commitConfiguration()
                            throw CaptureError.sessionConfigurationFailed("Cannot add AVCaptureVideoDataOutput")
                        }
                        session.addOutput(videoOutput)
                    }

                    if let videoConn = videoOutput.connection(with: .video) {
                        videoConn.applyPortraitOrientation()
                        if videoConn.isCameraIntrinsicMatrixDeliverySupported {
                            videoConn.isCameraIntrinsicMatrixDeliveryEnabled = true
                        }
                    }

                    switch mode {
                    case .deviceOnly:
                        if session.outputs.contains(depthOutput) {
                            session.removeOutput(depthOutput)
                        }
                    case .lidarWithDepth:
                        if !session.outputs.contains(depthOutput) {
                            depthOutput.alwaysDiscardsLateDepthData = true
                            depthOutput.setDelegate(self, callbackQueue: queue)
                            guard session.canAddOutput(depthOutput) else {
                                session.commitConfiguration()
                                throw CaptureError.sessionConfigurationFailed("Cannot add AVCaptureDepthDataOutput")
                            }
                            session.addOutput(depthOutput)
                        }
                        depthOutput.isFilteringEnabled = filteringEnabled
                        if let depthConn = depthOutput.connection(with: .depthData) {
                            depthConn.isEnabled = true
                            depthConn.applyPortraitOrientation()
                        }
                    }

                    session.commitConfiguration()
                    self.streamBuffer.resetBuffers()
                    Task { @MainActor in
                        self.activeDevice = targetDevice
                    }
                    continuation.resume()
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    private func installSessionObserversIfNeeded() {
        guard !hasInstalledSessionObservers else { return }
        hasInstalledSessionObservers = true

        let nc = NotificationCenter.default
        nc.addObserver(self, selector: #selector(handleSessionWasInterrupted(_:)), name: .AVCaptureSessionWasInterrupted, object: session)
        nc.addObserver(self, selector: #selector(handleSessionInterruptionEnded(_:)), name: .AVCaptureSessionInterruptionEnded, object: session)
        nc.addObserver(self, selector: #selector(handleSessionRuntimeError(_:)), name: .AVCaptureSessionRuntimeError, object: session)
    }

    @objc private nonisolated func handleSessionWasInterrupted(_ notification: Notification) {
        let reasonValue = (notification.userInfo?[AVCaptureSessionInterruptionReasonKey] as? NSNumber)?.intValue
        Task { @MainActor [weak self] in
            guard let self else { return }
            let desc = Self.describeInterruptionReason(reasonValue)
            self.lastInterruptionReason = desc
            self.appendLog("AVCaptureSession interrupted: \(desc)")
        }
    }

    @objc private nonisolated func handleSessionInterruptionEnded(_ notification: Notification) {
        Task { @MainActor [weak self] in
            guard let self else { return }
            self.lastInterruptionReason = nil
            self.appendLog("AVCaptureSession interruption ended")
        }
    }

    @objc private nonisolated func handleSessionRuntimeError(_ notification: Notification) {
        let nsError = notification.userInfo?[AVCaptureSessionErrorKey] as? NSError
        let message = nsError.map { "\($0.domain) (\($0.code)): \($0.localizedDescription)" } ?? "unknown runtime error"
        Task { @MainActor [weak self] in
            guard let self else { return }
            self.lastSessionRuntimeError = message
            self.appendLog("AVCaptureSession runtime error: \(message)")
        }
    }

    private nonisolated static func describeInterruptionReason(_ rawValue: Int?) -> String {
        guard let rawValue, let reason = AVCaptureSession.InterruptionReason(rawValue: rawValue) else {
            return rawValue.map { "unknown(\($0))" } ?? "unknown"
        }
        switch reason {
        case .videoDeviceNotAvailableInBackground:
            return "videoDeviceNotAvailableInBackground (app backgrounded or device locked)"
        case .audioDeviceInUseByAnotherClient:
            return "audioDeviceInUseByAnotherClient"
        case .videoDeviceInUseByAnotherClient:
            return "videoDeviceInUseByAnotherClient"
        case .videoDeviceNotAvailableWithMultipleForegroundApps:
            return "videoDeviceNotAvailableWithMultipleForegroundApps"
        case .videoDeviceNotAvailableDueToSystemPressure:
            return "videoDeviceNotAvailableDueToSystemPressure"
        @unknown default:
            return "reason(\(rawValue))"
        }
    }

    private func startSessionRunningOnQueue() async throws {
        installSessionObserversIfNeeded()
        lastSessionRuntimeError = nil
        lastInterruptionReason = nil

        // Wait briefly in case the app is transitioning out of background launch state.
        let foregroundDeadline = DispatchTime.now().uptimeNanoseconds + 2_000_000_000
        while UIApplication.shared.applicationState == .background &&
              DispatchTime.now().uptimeNanoseconds < foregroundDeadline {
            try? await Task.sleep(nanoseconds: 100_000_000)
        }
        if UIApplication.shared.applicationState == .background {
            throw CaptureError.sessionConfigurationFailed(
                "App is running in background (state=.background); unlock the device and keep FocusFusionCapture in the foreground."
            )
        }

        let session = self.session
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            captureQueue.async {
                if !session.isRunning {
                    session.startRunning()
                }
                continuation.resume()
            }
        }

        // Allow transient startup interruption/bring-up to settle before declaring failure.
        let runningDeadline = DispatchTime.now().uptimeNanoseconds + 1_000_000_000
        while (!session.isRunning || session.isInterrupted) &&
              DispatchTime.now().uptimeNanoseconds < runningDeadline {
            try? await Task.sleep(nanoseconds: 100_000_000)
        }

        if !session.isRunning || session.isInterrupted {
            let reason = lastInterruptionReason ?? lastSessionRuntimeError ?? "session not running"
            throw CaptureError.sessionConfigurationFailed(
                "AVCaptureSession did not enter active running state (running=\(session.isRunning), interrupted=\(session.isInterrupted), detail=\(reason))."
            )
        }
    }

    // MARK: - Device Focus / Exposure / WB Controls

    private func waitForAEAWBSettle(device: AVCaptureDevice, timeoutNs: UInt64) async {
        let start = DispatchTime.now().uptimeNanoseconds
        while DispatchTime.now().uptimeNanoseconds - start < timeoutNs {
            if !device.isAdjustingExposure && !device.isAdjustingWhiteBalance {
                return
            }
            try? await Task.sleep(nanoseconds: 30_000_000)
        }
    }

    private func lockAEAndAWB(
        on device: AVCaptureDevice,
        targetExposure: LockedExposureMetadata? = nil,
        targetWB: LockedWhiteBalanceMetadata? = nil,
        limitSweepExposure: Bool = false
    ) async throws -> (LockedExposureMetadata, LockedWhiteBalanceMetadata) {
        let format = device.activeFormat
        let rawDuration: CMTime
        let rawISO: Float
        if let targetExposure {
            rawDuration = CMTimeMakeWithSeconds(targetExposure.durationSeconds, preferredTimescale: 1_000_000_000)
            rawISO = Float(targetExposure.iso)
        } else {
            rawDuration = device.exposureDuration
            rawISO = device.iso
        }

        let clampedDuration: CMTime
        let clampedISO: Float
        if limitSweepExposure {
            guard device.isExposureModeSupported(.custom) else {
                throw CaptureError.sessionConfigurationFailed("Custom exposure locking is required for focal sweeps.")
            }
            let exposure = try SweepExposurePolicy.limited(
                durationSeconds: CMTimeGetSeconds(rawDuration),
                iso: Double(rawISO),
                minimumDurationSeconds: CMTimeGetSeconds(format.minExposureDuration),
                maximumSupportedDurationSeconds: CMTimeGetSeconds(format.maxExposureDuration),
                minimumISO: Double(format.minISO),
                maximumISO: Double(format.maxISO)
            )
            clampedDuration = CMTimeMakeWithSeconds(exposure.durationSeconds, preferredTimescale: 1_000_000_000)
            clampedISO = Float(exposure.iso)
        } else {
            clampedDuration = CMTimeClampToRange(
                rawDuration,
                range: CMTimeRange(start: format.minExposureDuration, end: format.maxExposureDuration)
            )
            clampedISO = min(max(rawISO, format.minISO), format.maxISO)
        }

        let rawGains: AVCaptureDevice.WhiteBalanceGains
        if let targetWB {
            rawGains = AVCaptureDevice.WhiteBalanceGains(
                redGain: targetWB.redGain,
                greenGain: targetWB.greenGain,
                blueGain: targetWB.blueGain
            )
        } else {
            rawGains = device.deviceWhiteBalanceGains
        }

        let maxGain = max(1.0, device.maxWhiteBalanceGain)
        let clampedGains = AVCaptureDevice.WhiteBalanceGains(
            redGain: min(max(rawGains.redGain, 1.0), maxGain),
            greenGain: min(max(rawGains.greenGain, 1.0), maxGain),
            blueGain: min(max(rawGains.blueGain, 1.0), maxGain)
        )

        if device.isExposureModeSupported(.custom) {
            try await CapabilityProbe.runTimedDeviceCallback(operation: "setExposureModeCustom") { completion in
                try device.lockForConfiguration()
                defer { device.unlockForConfiguration() }
                device.setExposureModeCustom(duration: clampedDuration, iso: clampedISO) { _ in
                    completion()
                }
            }
        }

        if device.isWhiteBalanceModeSupported(.locked) {
            try await CapabilityProbe.runTimedDeviceCallback(operation: "setWhiteBalanceModeLocked") { completion in
                try device.lockForConfiguration()
                defer { device.unlockForConfiguration() }
                device.setWhiteBalanceModeLocked(with: clampedGains) { _ in
                    completion()
                }
            }
        }

        let actualExp = LockedExposureMetadata(
            durationSeconds: CMTimeGetSeconds(device.exposureDuration),
            iso: Double(device.iso)
        )
        let finalWB = device.deviceWhiteBalanceGains
        let actualWB = LockedWhiteBalanceMetadata(
            redGain: finalWB.redGain,
            greenGain: finalWB.greenGain,
            blueGain: finalWB.blueGain
        )
        return (actualExp, actualWB)
    }

    private func setFocusLocked(device: AVCaptureDevice, lensPosition: Float) async throws {
        guard device.isFocusModeSupported(.locked) && device.isLockingFocusWithCustomLensPositionSupported else {
            throw CaptureError.sessionConfigurationFailed("Locked focus with custom lensPosition is unsupported on \(device.localizedName)")
        }
        let clamped = min(max(lensPosition, 0.0), 1.0)
        try await CapabilityProbe.runTimedDeviceCallback(operation: "setFocusModeLocked") { completion in
            try device.lockForConfiguration()
            defer { device.unlockForConfiguration() }
            device.setFocusModeLocked(lensPosition: clamped) { _ in
                completion()
            }
        }
    }

    private func waitForLensSettle(device: AVCaptureDevice, target: Float, timeoutNs: UInt64) async -> Float {
        let start = DispatchTime.now().uptimeNanoseconds
        while DispatchTime.now().uptimeNanoseconds - start < timeoutNs {
            let actual = device.lensPosition
            if abs(actual - target) < 0.006 {
                return actual
            }
            try? await Task.sleep(nanoseconds: 10_000_000)
        }
        return device.lensPosition
    }

    private func unlockFocusToContinuousAutoFocus(device: AVCaptureDevice) async throws {
        try device.lockForConfiguration()
        if device.isFocusModeSupported(.continuousAutoFocus) {
            device.focusMode = .continuousAutoFocus
        }
        device.unlockForConfiguration()
    }

    private func unlockAllControls(device: AVCaptureDevice) async throws {
        try device.lockForConfiguration()
        if device.isFocusModeSupported(.continuousAutoFocus) {
            device.focusMode = .continuousAutoFocus
        }
        if device.isExposureModeSupported(.continuousAutoExposure) {
            device.exposureMode = .continuousAutoExposure
        }
        if device.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) {
            device.whiteBalanceMode = .continuousAutoWhiteBalance
        }
        device.unlockForConfiguration()
    }

    private func isFrameAEAWBConstant(
        exposureDurationSeconds: Double,
        iso: Double,
        wb: LockedWhiteBalanceMetadata,
        lockedExp: LockedExposureMetadata,
        lockedWB: LockedWhiteBalanceMetadata
    ) -> Bool {
        if abs(exposureDurationSeconds - lockedExp.durationSeconds) > 1e-4 {
            return false
        }
        if abs(iso - lockedExp.iso) > 1.0 {
            return false
        }
        if abs(wb.redGain - lockedWB.redGain) > 0.02 ||
           abs(wb.greenGain - lockedWB.greenGain) > 0.02 ||
           abs(wb.blueGain - lockedWB.blueGain) > 0.02 {
            return false
        }
        return true
    }

    // MARK: - Frame & Depth Acquisition Waiters

    private func waitForNextRGBFrame(afterTimestampNs: Int64, timeoutSeconds: Double) async throws -> BufferedRGBSample {
        try await withCheckedThrowingContinuation { continuation in
            let waiterId = UUID()
            streamBuffer.setRGBWaiter(id: waiterId, minTimestampNs: afterTimestampNs, continuation: continuation)

            captureQueue.asyncAfter(deadline: .now() + timeoutSeconds) { [streamBuffer] in
                streamBuffer.timeoutRGBWaiter(id: waiterId)
            }
        }
    }

    private func waitForNextDepthFrame(afterTimestampNs: Int64, timeoutSeconds: Double) async throws -> BufferedDepthSample {
        try await withCheckedThrowingContinuation { continuation in
            let waiterId = UUID()
            streamBuffer.setDepthWaiter(id: waiterId, minTimestampNs: afterTimestampNs, continuation: continuation)

            captureQueue.asyncAfter(deadline: .now() + timeoutSeconds) { [streamBuffer] in
                streamBuffer.timeoutDepthWaiter(id: waiterId)
            }
        }
    }

    private func capturePairedLidarAndReference(afterTimestampNs: Int64) async throws -> CapturedLidarSnapshot {
        let depthSample = try await waitForNextDepthFrame(afterTimestampNs: afterTimestampNs, timeoutSeconds: 2.5)
        var converted = try DepthBufferConverter.convert(depthSample.depthData)

        let matchedRGB: BufferedRGBSample
        if let nearest = streamBuffer.nearestRGBSample(to: depthSample.timestampNs) {
            matchedRGB = nearest
        } else {
            matchedRGB = try await waitForNextRGBFrame(afterTimestampNs: afterTimestampNs, timeoutSeconds: 1.5)
        }

        let rgbW = CVPixelBufferGetWidth(matchedRGB.pixelBuffer)
        let rgbH = CVPixelBufferGetHeight(matchedRGB.pixelBuffer)
        let rgbIsPortrait = rgbH > rgbW
        let depthIsPortrait = converted.height > converted.width
        if rgbIsPortrait && !depthIsPortrait {
            converted = DepthBufferConverter.rotate90Clockwise(converted)
        }

        var lidarIntrinsics = depthSample.depthData.cameraCalibrationData?.intrinsicMatrix
        var lidarRefDims: [Int]
        if let refSize = depthSample.depthData.cameraCalibrationData?.intrinsicMatrixReferenceDimensions {
            let refW = Int(refSize.width.rounded())
            let refH = Int(refSize.height.rounded())
            if converted.height > converted.width && refW > refH {
                if let matrix = lidarIntrinsics {
                    lidarIntrinsics = DepthBufferConverter.rotateIntrinsics90Clockwise(
                        matrix,
                        referenceWidth: refW,
                        referenceHeight: refH
                    )
                }
                lidarRefDims = [refH, refW]
            } else {
                lidarRefDims = [refW, refH]
            }
        } else {
            lidarRefDims = []
        }

        let coverage = DepthBufferConverter.measureCoverage(converted)

        return CapturedLidarSnapshot(
            depthData: converted.depthData,
            confidenceData: converted.confidenceData,
            width: converted.width,
            height: converted.height,
            confidenceSource: converted.confidenceSource,
            depthQuality: converted.depthQuality,
            depthAccuracy: converted.depthAccuracy,
            isFiltered: converted.isFiltered,
            timestampNs: depthSample.timestampNs,
            lidarIntrinsics: lidarIntrinsics,
            lidarReferenceDimensions: lidarRefDims,
            referencePixelBuffer: matchedRGB.pixelBuffer,
            referenceTimestampNs: matchedRGB.timestampNs,
            referenceIntrinsics: matchedRGB.intrinsics,
            coverage: coverage
        )
    }

    // MARK: - LiDAR Coverage & Diagnostic Controls

    func setLidarFilteringEnabled(_ enabled: Bool) {
        guard isLidarFilteringEnabled != enabled else { return }
        isLidarFilteringEnabled = enabled
        appendLog("Diagnostic LiDAR filtering toggled: isFilteringEnabled=\(enabled)")
        let session = self.session
        let depthOutput = self.depthOutput
        captureQueue.async {
            if session.outputs.contains(depthOutput) {
                session.beginConfiguration()
                depthOutput.isFilteringEnabled = enabled
                session.commitConfiguration()
            } else {
                depthOutput.isFilteringEnabled = enabled
            }
        }
    }

    func applyLiveLidarCoverageSample(_ coverage: LidarCoverageDiagnostics) {
        guard captureMode == .singleSession, phase == .ready, previewPauseReasons.isEmpty else { return }
        liveLidarCoverage = coverage
        isLiveLidarLowCoverage = liveCoverageTracker.update(with: coverage)
    }

    func recordCapturedLidarCoverage(_ coverage: LidarCoverageDiagnostics, isFiltered: Bool) {
        lastCapturedLidarCoverage = coverage
        if let minM = coverage.minMeters, let medM = coverage.medianMeters {
            appendLog(
                String(
                    format: "LiDAR coverage: %d/%d valid (%.1f%%) | min=%.2fm median=%.2fm | filtered=%@",
                    coverage.validCount,
                    coverage.totalCount,
                    coverage.validPercentage,
                    minM,
                    medM,
                    isFiltered ? "Y" : "N"
                )
            )
        } else {
            appendLog(
                String(
                    format: "LiDAR coverage: %d/%d valid (%.1f%%) | filtered=%@",
                    coverage.validCount,
                    coverage.totalCount,
                    coverage.validPercentage,
                    isFiltered ? "Y" : "N"
                )
            )
        }

        if coverage.isCriticallyLow {
            let warning: String
            if coverage.validCount == 0 {
                warning = "Captured 0% valid LiDAR pixels (0/\(coverage.totalCount)). Targets closer than ~0.70 m or an obstructed LiDAR sensor return NaN depth. RGB stack & DfF still saved."
            } else {
                warning = String(
                    format: "Low LiDAR coverage: %.1f%% (%d/%d valid px). Targets < ~0.70 m or specular/occluded surfaces return sparse edge depth only.",
                    coverage.validPercentage,
                    coverage.validCount,
                    coverage.totalCount
                )
            }
            lastCaptureLidarWarning = warning
            appendLog("WARNING: \(warning)")
        } else {
            lastCaptureLidarWarning = nil
        }
    }

    func dismissLastCaptureLidarWarning() {
        lastCaptureLidarWarning = nil
    }

    private func updateLiveCoverageSamplingState() {
        let shouldSample = (captureMode == .singleSession) && (phase == .ready) && previewPauseReasons.isEmpty
        streamBuffer.setLiveCoverageSamplingEnabled(shouldSample)
        if captureMode != .singleSession {
            liveCoverageTracker.reset()
            liveLidarCoverage = nil
            isLiveLidarLowCoverage = false
        }
    }

    // MARK: - Preview Power-Saving Pause/Resume

    /// Pauses or resumes the background camera preview for a named covering UI reason.
    /// The session stays paused whenever at least one covering reason is active.
    func setPreviewPaused(_ paused: Bool, reason: String) {
        let changed: Bool
        if paused {
            changed = previewPauseReasons.insert(reason).inserted
        } else {
            changed = previewPauseReasons.remove(reason) != nil
        }
        guard changed else { return }
        updateLiveCoverageSamplingState()
        schedulePreviewSync()
    }

    func waitForPendingPreviewSync() async {
        await previewSyncTask?.value
    }

    private func isPreviewSessionRunning() -> Bool {
        previewSessionControllerOverride?.isRunning() ?? session.isRunning
    }

    private func startPreviewSession() async throws {
        if let override = previewSessionControllerOverride {
            try await override.start()
        } else {
            try await startSessionRunningOnQueue()
        }
    }

    private func stopPreviewSession() async {
        if let override = previewSessionControllerOverride {
            await override.stop()
        } else {
            await stopCaptureSessionForProcessing()
        }
    }

    private func schedulePreviewSync() {
        guard previewSyncTask == nil else { return }
        previewSyncTask = Task { @MainActor [weak self] in
            guard let self else { return }
            defer { self.previewSyncTask = nil }

            while true {
                guard self.hasStarted, !self.phase.isBusy, !self.isBatchDffRunning, !self.isBatchVQARunning else {
                    return
                }
                let shouldRun = self.previewPauseReasons.isEmpty
                let currentlyRunning = self.isPreviewSessionRunning()

                if shouldRun {
                    if currentlyRunning {
                        if self.isPreviewPaused {
                            self.isPreviewPaused = false
                        }
                        return
                    }
                    do {
                        try await self.startPreviewSession()
                        if self.previewPauseReasons.isEmpty {
                            self.isPreviewPaused = false
                            self.appendLog("Resumed AVCaptureSession preview.")
                        }
                    } catch {
                        self.appendLog("Failed to resume AVCaptureSession preview: \(error.localizedDescription)")
                        if self.previewPauseReasons.isEmpty {
                            return
                        }
                    }
                } else {
                    if !currentlyRunning {
                        if !self.isPreviewPaused {
                            self.isPreviewPaused = true
                        }
                        return
                    }
                    await self.stopPreviewSession()
                    self.isPreviewPaused = true
                    self.appendLog("Paused AVCaptureSession preview (covering UI active).")
                }
            }
        }
    }

    // MARK: - Helpers

    private func requestCameraAuthorization() async -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            return true
        case .notDetermined:
            return await AVCaptureDevice.requestAccess(for: .video)
        case .denied, .restricted:
            return false
        @unknown default:
            return false
        }
    }

    private func currentSessionClockNs() -> Int64 {
        let clock = session.synchronizationClock ?? CMClockGetHostTimeClock()
        let now = CMClockGetTime(clock)
        return CMTimeConvertScale(now, timescale: 1_000_000_000, method: .default).value
    }

    private func currentHostClockNs() -> Int64 {
        let now = CMClockGetTime(CMClockGetHostTimeClock())
        return CMTimeConvertScale(now, timescale: 1_000_000_000, method: .default).value
    }

    private func appendLog(_ message: String) {
        logger.info("\(message, privacy: .public)")
        logMessages.append(message)
        if logMessages.count > 40 {
            logMessages.removeFirst(logMessages.count - 40)
        }
    }
}

// MARK: - Staged VLM Memory Handoff

extension CameraSessionCoordinator: CaptureBufferReleasing {
    var areCaptureAndDffBuffersReleased: Bool {
        !isPreviewSessionRunning() && cachedMetalDffPipeline == nil && lastDepthPreview == nil && streamBuffer.isBufferEmpty && !isBatchDffRunning
    }

    func releaseResourcesForVLM() async {
        if let activeBatch = batchDffTask {
            cancelBatchDff()
            _ = await activeBatch.value
        }
        await waitForPendingPreviewSync()
        await stopPreviewSession()

        cachedMetalDffPipeline = nil
        lastDepthPreview = nil
        isPreviewPaused = true
        appendLog("Released AVCaptureSession and DfF buffers for VLM execution.")
    }

    func resumeCaptureSessionIfNeeded() async {
        guard hasStarted, !phase.isBusy, !isBatchDffRunning, !isBatchVQARunning, previewPauseReasons.isEmpty else { return }
        schedulePreviewSync()
        await waitForPendingPreviewSync()
    }
}

// MARK: - AVFoundation Delegates

extension CameraSessionCoordinator: AVCaptureVideoDataOutputSampleBufferDelegate, AVCaptureDepthDataOutputDelegate {
    nonisolated func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        let timestampNs = CMTimeConvertScale(pts, timescale: 1_000_000_000, method: .default).value
        let intrinsics = Self.extractIntrinsics(from: sampleBuffer)

        let sample = BufferedRGBSample(
            pixelBuffer: pixelBuffer,
            timestampNs: timestampNs,
            intrinsics: intrinsics
        )
        streamBuffer.pushRGBSample(sample)
    }

    nonisolated func captureOutput(
        _ output: AVCaptureOutput,
        didDrop sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        let reason = CMGetAttachment(
            sampleBuffer,
            key: kCMSampleBufferAttachmentKey_DroppedFrameReason,
            attachmentModeOut: nil
        ) as? String ?? "unknown"
        streamBuffer.recordDroppedRGB(reason: reason)
    }

    nonisolated func depthDataOutput(
        _ output: AVCaptureDepthDataOutput,
        didOutput depthData: AVDepthData,
        timestamp: CMTime,
        connection: AVCaptureConnection
    ) {
        let timestampNs = CMTimeConvertScale(timestamp, timescale: 1_000_000_000, method: .default).value
        let sample = BufferedDepthSample(depthData: depthData, timestampNs: timestampNs)
        streamBuffer.pushDepthSample(sample)

        let nowUptimeNs = DispatchTime.now().uptimeNanoseconds
        if streamBuffer.shouldSampleLiveCoverage(nowUptimeNs: nowUptimeNs, minIntervalNs: 500_000_000) {
            let coverage = DepthBufferConverter.measureCoverage(depthData)
            Task { @MainActor [weak self] in
                self?.applyLiveLidarCoverageSample(coverage)
            }
        }
    }

    private nonisolated static func extractIntrinsics(from sampleBuffer: CMSampleBuffer) -> simd_float3x3? {
        guard let attachment = CMGetAttachment(
            sampleBuffer,
            key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix,
            attachmentModeOut: nil
        ) as? Data,
        attachment.count == MemoryLayout<simd_float3x3>.size else {
            return nil
        }

        var matrix = simd_float3x3()
        _ = withUnsafeMutableBytes(of: &matrix) { dst in
            attachment.copyBytes(to: dst)
        }
        return matrix
    }
}

// MARK: - Thread-Safe Stream Sync Buffer

private struct BufferedRGBSample {
    let pixelBuffer: CVPixelBuffer
    let timestampNs: Int64
    let intrinsics: simd_float3x3?
}

private struct BufferedDepthSample {
    let depthData: AVDepthData
    let timestampNs: Int64
}

private final class StreamSyncState: @unchecked Sendable {
    private let lock = NSLock()
    private var rgbCallbackCount: Int = 0
    private var depthCallbackCount: Int = 0
    private var droppedRGBCount: Int = 0
    private var lastDropReason: String?
    private var lastRGBTimestampNs: Int64 = 0
    private var lastDepthTimestampNs: Int64 = 0
    private var retainLatestRGB: Bool = false
    private var recentRGB: [BufferedRGBSample] = []
    private var liveCoverageSamplingEnabled: Bool = false
    private var lastLiveCoverageSampleUptimeNs: UInt64 = 0

    private var rgbWaiter: (id: UUID, minTimestampNs: Int64, continuation: CheckedContinuation<BufferedRGBSample, Error>)?
    private var depthWaiter: (id: UUID, minTimestampNs: Int64, continuation: CheckedContinuation<BufferedDepthSample, Error>)?

    func setLiveCoverageSamplingEnabled(_ enabled: Bool) {
        lock.lock()
        liveCoverageSamplingEnabled = enabled
        lock.unlock()
    }

    func shouldSampleLiveCoverage(nowUptimeNs: UInt64, minIntervalNs: UInt64) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard liveCoverageSamplingEnabled else { return false }
        if lastLiveCoverageSampleUptimeNs == 0 || nowUptimeNs &- lastLiveCoverageSampleUptimeNs >= minIntervalNs {
            lastLiveCoverageSampleUptimeNs = nowUptimeNs
            return true
        }
        return false
    }

    var isBufferEmpty: Bool {
        lock.lock()
        let empty = !retainLatestRGB && recentRGB.isEmpty
        lock.unlock()
        return empty
    }

    func resetBuffers() {
        lock.lock()
        recentRGB.removeAll()
        lock.unlock()
    }

    func setRetainLatestRGB(_ enabled: Bool) {
        lock.lock()
        retainLatestRGB = enabled
        if !enabled {
            recentRGB.removeAll()
        }
        lock.unlock()
    }

    func recordDroppedRGB(reason: String) {
        lock.lock()
        droppedRGBCount += 1
        lastDropReason = reason
        lock.unlock()
    }

    func getDroppedCount() -> Int {
        lock.lock()
        let count = droppedRGBCount
        lock.unlock()
        return count
    }

    func getLastDropReason() -> String? {
        lock.lock()
        let reason = lastDropReason
        lock.unlock()
        return reason
    }

    func stats() -> (rgbCount: Int, lastRgbNs: Int64, depthCount: Int, lastDepthNs: Int64) {
        lock.lock()
        let res = (rgbCallbackCount, lastRGBTimestampNs, depthCallbackCount, lastDepthTimestampNs)
        lock.unlock()
        return res
    }

    func getDepthCallbackCount() -> Int {
        lock.lock()
        let count = depthCallbackCount
        lock.unlock()
        return count
    }

    func pushRGBSample(_ sample: BufferedRGBSample) {
        lock.lock()
        rgbCallbackCount += 1
        lastRGBTimestampNs = sample.timestampNs
        if retainLatestRGB {
            recentRGB = [sample]
        }

        var satisfiedContinuation: CheckedContinuation<BufferedRGBSample, Error>?
        if let waiter = rgbWaiter, sample.timestampNs >= waiter.minTimestampNs {
            satisfiedContinuation = waiter.continuation
            rgbWaiter = nil
        }
        lock.unlock()

        satisfiedContinuation?.resume(returning: sample)
    }

    func pushDepthSample(_ sample: BufferedDepthSample) {
        lock.lock()
        depthCallbackCount += 1
        lastDepthTimestampNs = sample.timestampNs

        var satisfiedContinuation: CheckedContinuation<BufferedDepthSample, Error>?
        if let waiter = depthWaiter, sample.timestampNs >= waiter.minTimestampNs {
            satisfiedContinuation = waiter.continuation
            depthWaiter = nil
        }
        lock.unlock()

        satisfiedContinuation?.resume(returning: sample)
    }

    func nearestRGBSample(to targetTimestampNs: Int64) -> BufferedRGBSample? {
        lock.lock()
        let snapshot = recentRGB
        lock.unlock()
        return snapshot.min { abs($0.timestampNs - targetTimestampNs) < abs($1.timestampNs - targetTimestampNs) }
    }

    func setRGBWaiter(id: UUID, minTimestampNs: Int64, continuation: CheckedContinuation<BufferedRGBSample, Error>) {
        lock.lock()
        let previous = rgbWaiter
        rgbWaiter = (id, minTimestampNs, continuation)
        lock.unlock()
        previous?.continuation.resume(throwing: CaptureError.frameCaptureTimedOut("Superseded by newer RGB waiter"))
    }

    func timeoutRGBWaiter(id: UUID) {
        lock.lock()
        var timedOut: CheckedContinuation<BufferedRGBSample, Error>?
        if let waiter = rgbWaiter, waiter.id == id {
            timedOut = waiter.continuation
            rgbWaiter = nil
        }
        lock.unlock()
        timedOut?.resume(throwing: CaptureError.frameCaptureTimedOut("RGB sample buffer timeout"))
    }

    func setDepthWaiter(id: UUID, minTimestampNs: Int64, continuation: CheckedContinuation<BufferedDepthSample, Error>) {
        lock.lock()
        let previous = depthWaiter
        depthWaiter = (id, minTimestampNs, continuation)
        lock.unlock()
        previous?.continuation.resume(throwing: CaptureError.frameCaptureTimedOut("Superseded by newer depth waiter"))
    }

    func timeoutDepthWaiter(id: UUID) {
        lock.lock()
        var timedOut: CheckedContinuation<BufferedDepthSample, Error>?
        if let waiter = depthWaiter, waiter.id == id {
            timedOut = waiter.continuation
            depthWaiter = nil
        }
        lock.unlock()
        timedOut?.resume(throwing: CaptureError.frameCaptureTimedOut("AVDepthData timeout"))
    }
}

extension AVCaptureConnection {
    /// Configures the connection for upright portrait capture/preview relative to the landscape sensor.
    @discardableResult
    func applyPortraitOrientation() -> Bool {
        if #available(iOS 17.0, *) {
            if isVideoRotationAngleSupported(90) {
                videoRotationAngle = 90
                return true
            }
        } else if isVideoOrientationSupported {
            videoOrientation = .portrait
            return true
        }
        return false
    }
}
