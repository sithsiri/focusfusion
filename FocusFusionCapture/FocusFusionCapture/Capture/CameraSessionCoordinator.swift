@preconcurrency import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import os
import simd
import UIKit

@MainActor
final class CameraSessionCoordinator: NSObject, ObservableObject {
    @Published var phase: CapturePipelinePhase = .idle
    @Published var probeDiagnostics: ProbeDiagnostics?
    @Published var captureMode: CaptureMode = .sequentialHandoff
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

    let session = AVCaptureSession()

    private let logger = Logger(subsystem: "com.focusfusion.capture", category: "SessionCoordinator")
    private let captureQueue = DispatchQueue(label: "com.focusfusion.capture.session", qos: .userInitiated)
    private let videoOutput = AVCaptureVideoDataOutput()
    private let depthOutput = AVCaptureDepthDataOutput()
    private let streamBuffer = StreamSyncState()
    private var cachedMetalDffPipeline: MetalDffPipeline?

    private func getOrCreateMetalDffPipeline() -> MetalDffPipeline? {
        if cachedMetalDffPipeline == nil {
            cachedMetalDffPipeline = try? MetalDffPipeline()
        }
        return cachedMetalDffPipeline
    }

    private var activeDevice: AVCaptureDevice?
    private var wideDevice: AVCaptureDevice?
    private var lidarDevice: AVCaptureDevice?
    private var hasStarted = false
    private var hasInstalledSessionObservers = false
    private var lastSessionRuntimeError: String?
    private var lastInterruptionReason: String?

    private enum SessionConfigurationMode {
        case wideOnly
        case lidarWithDepth
    }

    override init() {
        super.init()
        refreshSavedBundles()
    }

    func refreshSavedBundles() {
        savedBundles = SceneBundleWriter.listSavedBundles()
        if lastSavedBundle == nil {
            lastSavedBundle = savedBundles.first
            lastExportedSceneId = savedBundles.first?.id
        }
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
                guard wide != nil else {
                    phase = .failed(CaptureError.missingBackWideCamera.localizedDescription)
                    appendLog("Fallback failed: builtInWideAngleCamera unavailable.")
                    return
                }
                appendLog("Switching live preview session to builtInWideAngleCamera for sequential_handoff...")
                try await configureSessionOnQueue(mode: .wideOnly)
            }

            phase = .ready
            appendLog("Pipeline ready (\(captureMode.rawValue)).")
        } catch {
            phase = .failed(error.localizedDescription)
            appendLog("Startup failed: \(error.localizedDescription)")
        }
    }

    func triggerCapture() {
        guard !phase.isBusy else { return }
        Task {
            await executeCapturePipeline()
        }
    }

    func computeDepthPreview(for bundle: SavedSceneBundle) async throws -> DepthPreviewPackage {
        let dffURL = bundle.url.appendingPathComponent("dff_depth.bin")
        var reconstructionResult: DffReconstructionResult?
        if !FileManager.default.fileExists(atPath: dffURL.path) {
            guard let lut = CalibrationLUT.loadBundledDefault() else {
                throw DffPipelineError.invalidCalibrationDomain
            }
            guard let pipeline = getOrCreateMetalDffPipeline() else {
                throw DffPipelineError.metalUnavailable("Metal pipeline unavailable")
            }
            reconstructionResult = try await Task.detached(priority: .userInitiated) {
                try pipeline.processSceneBundle(at: bundle.url, lut: lut)
            }.value
        }

        let pkg = try await Task.detached(priority: .userInitiated) { [reconstructionResult] in
            try DepthMetricsAndPreview.buildPreviewPackage(
                bundleURL: bundle.url,
                reconstructionResult: reconstructionResult
            )
        }.value
        self.lastDepthPreview = pkg
        return pkg
    }

    nonisolated static func calibrationCameraPosition(for deviceType: AVCaptureDevice.DeviceType) -> String {
        switch deviceType {
        case .builtInWideAngleCamera, .builtInLiDARDepthCamera:
            // The LiDAR-session captures use the back-wide focus calibration.
            return "back_wide"
        default:
            return "other"
        }
    }

    private func executeCapturePipeline() async {
        guard let lidarDevice else {
            phase = .failed(CaptureError.missingLidarDepthCamera.localizedDescription)
            return
        }

        let selectedMode = captureMode
        let sweepDevice: AVCaptureDevice
        if selectedMode == .singleSession {
            sweepDevice = lidarDevice
        } else {
            guard let wideDevice else {
                phase = .failed(CaptureError.missingBackWideCamera.localizedDescription)
                return
            }
            sweepDevice = wideDevice
        }

        let currentFrameCount = min(max(frameCount, DiopterSchedule.minFrameCount), DiopterSchedule.maxFrameCount)
        let currentNearDiopter = nearDiopter
        let currentFarDiopter = farDiopter

        var stagingSession: SceneBundleWriter.StagingSession?
        var lidarSnapshot: CapturedLidarSnapshot?
        var aeWbConstant = true
        var capturedCount = 0
        var sweepLumas: [[Float]] = []
        var sweepActualLens: [Float] = []
        sweepLumas.reserveCapacity(currentFrameCount)
        sweepActualLens.reserveCapacity(currentFrameCount)

        do {
            guard let activeLUT = CalibrationLUT.loadBundledDefault() else {
                throw CaptureError.focusCalibrationUnavailable("calibration_lut.json is missing or invalid.")
            }
            let cameraPosition = Self.calibrationCameraPosition(for: sweepDevice.deviceType)
            let machineId = DeviceHardwareInfo.readMachineIdentifier()
            guard activeLUT.isCompatible(machineId: machineId, cameraPosition: cameraPosition) else {
                throw CaptureError.focusCalibrationUnavailable(
                    "No calibration for \(machineId) \(cameraPosition); expected \(activeLUT.machineId) \(activeLUT.cameraPosition)."
                )
            }
            let schedule = try DiopterSchedule.build(
                frameCount: currentFrameCount,
                nearDiopter: currentNearDiopter,
                farDiopter: currentFarDiopter,
                calibration: activeLUT
            )
            let workW = activeLUT.workingWidth
            let workH = activeLUT.workingHeight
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

            let staging = try SceneBundleWriter.StagingSession()
            stagingSession = staging

            // Ensure session starts on the right camera for the chosen mode.
            if selectedMode == .singleSession && activeDevice?.uniqueID != lidarDevice.uniqueID {
                try await configureSessionOnQueue(mode: .lidarWithDepth)
            } else if selectedMode == .sequentialHandoff && activeDevice?.uniqueID != sweepDevice.uniqueID {
                try await configureSessionOnQueue(mode: .wideOnly)
            }

            // 1. Wait briefly for AE/AWB settle and lock before sweep.
            phase = .lockingAEAWB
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

            // 2. Diopter-spaced focal sweep.
            streamBuffer.setRetainLatestRGB(false)
            let preSweepStats = streamBuffer.stats()
            appendLog("Pre-sweep stream: rgbCount=\(preSweepStats.rgbCount) lastRgbNs=\(preSweepStats.lastRgbNs) depthCount=\(preSweepStats.depthCount) lastDepthNs=\(preSweepStats.lastDepthNs) syncClockNs=\(currentSessionClockNs()) hostClockNs=\(currentHostClockNs())")

            for step in schedule {
                phase = .sweeping(currentFrame: step.frameIndex + 1, totalFrames: schedule.count)

                try await setFocusLocked(device: sweepDevice, lensPosition: step.lensPosition)
                let actualLens = await waitForLensSettle(device: sweepDevice, target: step.lensPosition, timeoutNs: 220_000_000)

                // Small optical flush margin so the captured frame was exposed after lens settle.
                try await Task.sleep(nanoseconds: 35_000_000)
                let minTimestampNs = currentSessionClockNs()

                let rgbSample = try await waitForNextRGBFrame(afterTimestampNs: minTimestampNs, timeoutSeconds: 1.5)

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

                // Encode PNG and downsample working luma immediately so CVPixelBuffer returns to AVFoundation's pool right away.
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
                sweepActualLens.append(actualLens)
                capturedCount += 1
            }

            appendLog("Sweep captured \(capturedCount) frames; AE/AWB constant=\(aeWbConstant)")

            // 3. Paired LiDAR + Reference RGB acquisition.
            streamBuffer.setRetainLatestRGB(true)
            var handoffDurationMs: Double?
            if selectedMode == .sequentialHandoff {
                phase = .handoffToLidar
                let handoffStart = DispatchTime.now().uptimeNanoseconds
                try await configureSessionOnQueue(mode: .lidarWithDepth)
                _ = try await lockAEAndAWB(
                    on: lidarDevice,
                    targetExposure: lockedExp,
                    targetWB: lockedWB
                )
                // Brief settle for autofocus on reference frame if supported while AE/AWB stays locked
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
                try await Task.sleep(nanoseconds: 200_000_000)
                let minDepthTs = currentSessionClockNs()
                let snapshot = try await capturePairedLidarAndReference(afterTimestampNs: minDepthTs)
                lidarSnapshot = snapshot
                appendLog("Single-session LiDAR snapshot captured (\(snapshot.width)x\(snapshot.height))")
            }
            streamBuffer.setRetainLatestRGB(false)

            guard let resolvedLidar = lidarSnapshot else {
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
            let deviceMeta = DeviceHardwareInfo.current()
            let diopterRange = [
                schedule.first?.targetDiopter ?? currentNearDiopter,
                schedule.last?.targetDiopter ?? currentFarDiopter
            ]

            lidarSnapshot = nil
            let refWidth = CVPixelBufferGetWidth(resolvedLidar.referencePixelBuffer)
            let refHeight = CVPixelBufferGetHeight(resolvedLidar.referencePixelBuffer)

            let (saved, refLuma) = try await Task.detached(priority: .userInitiated) {
                try autoreleasepool {
                    let refLuma = try FocalStackRegistration.downsampleBGRAPixelBufferToLuma(
                        resolvedLidar.referencePixelBuffer,
                        targetWidth: workW,
                        targetHeight: workH
                    )
                    let saved = try staging.finalize(
                        device: deviceMeta,
                        probe: probeMeta,
                        captureMode: selectedMode,
                        handoffDurationMs: handoffDurationMs,
                        diopterRange: diopterRange,
                        lockedExposure: lockedExp,
                        lockedWhiteBalance: lockedWB,
                        lidarSnapshot: resolvedLidar
                    )
                    return (saved, refLuma)
                }
            }.value

            lastSavedBundle = saved
            lastExportedSceneId = saved.id
            refreshSavedBundles()
            appendLog("Exported \(saved.id) (\(saved.frameCount ?? 0) frames)")

            // 4b. Run On-Device Classical DfF in Metal/Accelerate, export dff_depth.bin, and immediately drop stack buffers.
            if let pipeline = getOrCreateMetalDffPipeline() {
                phase = .runningDfF
                let capturedLumas = sweepLumas
                let capturedLens = sweepActualLens
                sweepLumas.removeAll(keepingCapacity: false)
                sweepActualLens.removeAll(keepingCapacity: false)

                do {
                    let (dffResult, previewPkg) = try await Task.detached(priority: .userInitiated) {
                        let dffURL = saved.url.appendingPathComponent("dff_depth.bin")
                        let res = try pipeline.reconstructFromLumaFrames(
                            sceneId: saved.id,
                            referenceLuma: refLuma,
                            frameLumas: capturedLumas,
                            lensPositions: capturedLens,
                            workingWidth: workW,
                            workingHeight: workH,
                            outputWidth: refWidth,
                            outputHeight: refHeight,
                            lut: activeLUT,
                            destinationURL: dffURL
                        )
                        let pkg = try DepthMetricsAndPreview.buildPreviewPackage(
                            bundleURL: saved.url,
                            reconstructionResult: res
                        )
                        return (res, pkg)
                    }.value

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
                    appendLog("DfF reconstruction failed: \(error.localizedDescription)")
                }
            } else {
                sweepLumas.removeAll(keepingCapacity: false)
                sweepActualLens.removeAll(keepingCapacity: false)
                appendLog("Skipped DfF: Metal device unavailable")
            }

            // 5. Restore preview state for next capture.
            await restoreReadyPreviewState(mode: selectedMode, wideDevice: wideDevice, lidarDevice: lidarDevice)
            phase = .ready
        } catch {
            sweepLumas.removeAll(keepingCapacity: false)
            sweepActualLens.removeAll(keepingCapacity: false)
            streamBuffer.setRetainLatestRGB(false)
            let errStats = streamBuffer.stats()
            appendLog("Post-error stream: rgbCount=\(errStats.rgbCount) lastRgbNs=\(errStats.lastRgbNs) depthCount=\(errStats.depthCount) lastDepthNs=\(errStats.lastDepthNs) dropped=\(streamBuffer.getDroppedCount()) dropReason=\(streamBuffer.getLastDropReason() ?? "none") running=\(session.isRunning) interrupted=\(session.isInterrupted) syncClockNs=\(currentSessionClockNs())")
            stagingSession?.cleanupIfNotFinalized()
            lidarSnapshot = nil
            appendLog("Capture failed: \(error.localizedDescription)")
            await restoreReadyPreviewState(mode: selectedMode, wideDevice: wideDevice, lidarDevice: lidarDevice)
            phase = .failed(error.localizedDescription)
        }
    }

    private func restoreReadyPreviewState(
        mode: CaptureMode,
        wideDevice: AVCaptureDevice?,
        lidarDevice: AVCaptureDevice?
    ) async {
        if mode == .sequentialHandoff, wideDevice != nil {
            try? await configureSessionOnQueue(mode: .wideOnly)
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
        case .wideOnly:
            guard let wide = wideDevice else { throw CaptureError.missingBackWideCamera }
            targetDevice = wide
        case .lidarWithDepth:
            guard let lidar = lidarDevice else { throw CaptureError.missingLidarDepthCamera }
            targetDevice = lidar
        }

        let session = self.session
        let videoOutput = self.videoOutput
        let depthOutput = self.depthOutput
        let queue = self.captureQueue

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
                        if videoConn.isCameraIntrinsicMatrixDeliverySupported {
                            videoConn.isCameraIntrinsicMatrixDeliveryEnabled = true
                        }
                    }

                    switch mode {
                    case .wideOnly:
                        if session.outputs.contains(depthOutput) {
                            session.removeOutput(depthOutput)
                        }
                    case .lidarWithDepth:
                        if !session.outputs.contains(depthOutput) {
                            depthOutput.isFilteringEnabled = false
                            depthOutput.alwaysDiscardsLateDepthData = true
                            depthOutput.setDelegate(self, callbackQueue: queue)
                            guard session.canAddOutput(depthOutput) else {
                                session.commitConfiguration()
                                throw CaptureError.sessionConfigurationFailed("Cannot add AVCaptureDepthDataOutput")
                            }
                            session.addOutput(depthOutput)
                        }
                        if let depthConn = depthOutput.connection(with: .depthData) {
                            depthConn.isEnabled = true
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
            if abs(actual - target) < 0.02 {
                return actual
            }
            try? await Task.sleep(nanoseconds: 20_000_000)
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
        let converted = try DepthBufferConverter.convert(depthSample.depthData)

        let matchedRGB: BufferedRGBSample
        if let nearest = streamBuffer.nearestRGBSample(to: depthSample.timestampNs) {
            matchedRGB = nearest
        } else {
            matchedRGB = try await waitForNextRGBFrame(afterTimestampNs: afterTimestampNs, timeoutSeconds: 1.5)
        }

        let lidarIntrinsics = depthSample.depthData.cameraCalibrationData?.intrinsicMatrix
        let lidarRefDims: [Int]
        if let refSize = depthSample.depthData.cameraCalibrationData?.intrinsicMatrixReferenceDimensions {
            lidarRefDims = [Int(refSize.width.rounded()), Int(refSize.height.rounded())]
        } else {
            lidarRefDims = []
        }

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
            referenceIntrinsics: matchedRGB.intrinsics
        )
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
        !session.isRunning && cachedMetalDffPipeline == nil && lastDepthPreview == nil && streamBuffer.isBufferEmpty
    }

    func releaseResourcesForVLM() async {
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

        cachedMetalDffPipeline = nil
        lastDepthPreview = nil
        appendLog("Released AVCaptureSession and DfF buffers for VLM execution.")
    }

    func resumeCaptureSessionIfNeeded() async {
        guard hasStarted, !phase.isBusy, !session.isRunning else { return }
        try? await startSessionRunningOnQueue()
        appendLog("Resumed AVCaptureSession after VLM execution.")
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

    private var rgbWaiter: (id: UUID, minTimestampNs: Int64, continuation: CheckedContinuation<BufferedRGBSample, Error>)?
    private var depthWaiter: (id: UUID, minTimestampNs: Int64, continuation: CheckedContinuation<BufferedDepthSample, Error>)?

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
