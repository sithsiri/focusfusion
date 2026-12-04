import AVFoundation
import Foundation
import os

enum CapabilityProbe {
    private static let logger = Logger(subsystem: "com.focusfusion.capture", category: "CapabilityProbe")

    static let probeLensPositions: [Float] = [0.1, 0.5, 0.9]

    /// Evaluates whether `observed` positions across `[0.1, 0.5, 0.9]` show physical actuator movement.
    static func evaluateLensMovement(targets: [Float], observed: [Float]) -> Bool {
        guard targets.count == observed.count, observed.count >= 2 else { return false }
        guard let minObs = observed.min(), let maxObs = observed.max() else { return false }

        // Require substantial travel across the [0.1, 0.5, 0.9] range and monotonic tracking.
        let span = maxObs - minObs
        guard span >= 0.25 else { return false }

        for i in 1..<observed.count {
            if observed[i] <= observed[i - 1] + 0.02 {
                return false
            }
        }
        for (target, actual) in zip(targets, observed) {
            if abs(target - actual) > 0.20 {
                return false
            }
        }
        return true
    }

    static func selectCaptureMode(
        supportsLockedFocus: Bool,
        lensPositionMoved: Bool,
        concurrentDepthActive: Bool
    ) -> CaptureMode {
        if supportsLockedFocus && lensPositionMoved && concurrentDepthActive {
            return .singleSession
        }
        return .sequentialHandoff
    }

    /// Runs the startup hardware probe on `builtInLiDARDepthCamera` while `AVCaptureDepthDataOutput` is attached.
    static func runProbe(
        device: AVCaptureDevice,
        depthCallbackCountProvider: @escaping () -> Int
    ) async -> ProbeDiagnostics {
        let supportsLockedMode = device.isFocusModeSupported(.locked)
        let supportsCustomLensPosition = device.isLockingFocusWithCustomLensPositionSupported
        let lidarSupportsLockedFocus = supportsLockedMode && supportsCustomLensPosition

        logger.info(
            "Probe start: isFocusModeSupported(.locked)=\(supportsLockedMode), isLockingFocusWithCustomLensPositionSupported=\(supportsCustomLensPosition)"
        )

        var observed: [Float] = []
        var notesParts: [String] = [
            "isFocusModeSupported(.locked)=\(supportsLockedMode)",
            "isLockingFocusWithCustomLensPositionSupported=\(supportsCustomLensPosition)"
        ]

        let initialDepthCount = depthCallbackCountProvider()
        // Wait briefly for initial depth stream stabilization.
        try? await Task.sleep(nanoseconds: 350_000_000)

        let baselineDepthCount = depthCallbackCountProvider()
        notesParts.append("baselineDepthCallbacks=\(baselineDepthCount - initialDepthCount)")

        if lidarSupportsLockedFocus {
            for target in probeLensPositions {
                do {
                    try await setFocusLocked(device: device, lensPosition: target)
                    let actual = await waitForLensSettle(device: device, target: target, timeoutNs: 300_000_000)
                    observed.append(actual)
                    logger.info("Probe target=\(target, format: .fixed(precision: 2)) actual=\(actual, format: .fixed(precision: 4))")
                } catch {
                    notesParts.append("setFocusLocked(\(target)) error: \(error.localizedDescription)")
                    logger.error("Probe setFocusLocked(\(target)) failed: \(error.localizedDescription)")
                }
            }
            // Wait briefly for depth callbacks after focus locks
            try? await Task.sleep(nanoseconds: 250_000_000)
        } else {
            notesParts.append("Skipping active lens sweep because locked custom lensPosition is unsupported")
        }

        let finalDepthCount = depthCallbackCountProvider()
        let depthCallbacksObserved = finalDepthCount - initialDepthCount
        let depthDuringSweep = finalDepthCount - baselineDepthCount
        let concurrentDepthActive = depthCallbacksObserved > 0 && (lidarSupportsLockedFocus ? depthDuringSweep > 0 : true)

        let lensMoved = evaluateLensMovement(targets: probeLensPositions, observed: observed)
        let selectedMode = selectCaptureMode(
            supportsLockedFocus: lidarSupportsLockedFocus,
            lensPositionMoved: lensMoved,
            concurrentDepthActive: concurrentDepthActive
        )

        let obsFormatted = observed.map { String(format: "%.3f", $0) }.joined(separator: ",")
        notesParts.append("observed=[\(obsFormatted)]")
        notesParts.append("depthCallbacksObserved=\(depthCallbacksObserved)")
        notesParts.append("selectedMode=\(selectedMode.rawValue)")

        let notes = notesParts.joined(separator: "; ")
        logger.info("Probe complete: \(notes)")

        // Restore continuous autofocus after probe
        do {
            try device.lockForConfiguration()
            if device.isFocusModeSupported(.continuousAutoFocus) {
                device.focusMode = .continuousAutoFocus
            }
            device.unlockForConfiguration()
        } catch {
            logger.warning("Failed to restore continuousAutoFocus after probe: \(error.localizedDescription)")
        }

        return ProbeDiagnostics(
            supportsLockedMode: supportsLockedMode,
            supportsCustomLensPosition: supportsCustomLensPosition,
            probeTargets: probeLensPositions,
            observedLensPositions: observed,
            depthCallbacksObserved: depthCallbacksObserved,
            lidarDeviceSupportsLockedFocus: lidarSupportsLockedFocus,
            lidarLensPositionMoved: lensMoved,
            concurrentDepthActive: concurrentDepthActive,
            selectedMode: selectedMode,
            notes: notes
        )
    }

    private static func setFocusLocked(device: AVCaptureDevice, lensPosition: Float) async throws {
        let clamped = min(max(lensPosition, 0.0), 1.0)
        try device.lockForConfiguration()
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            device.setFocusModeLocked(lensPosition: clamped) { _ in
                continuation.resume()
            }
            device.unlockForConfiguration()
        }
    }

    private static func waitForLensSettle(
        device: AVCaptureDevice,
        target: Float,
        timeoutNs: UInt64
    ) async -> Float {
        let start = DispatchTime.now().uptimeNanoseconds
        while DispatchTime.now().uptimeNanoseconds - start < timeoutNs {
            let current = device.lensPosition
            if abs(current - target) < 0.025 {
                return current
            }
            try? await Task.sleep(nanoseconds: 25_000_000)
        }
        return device.lensPosition
    }
}
