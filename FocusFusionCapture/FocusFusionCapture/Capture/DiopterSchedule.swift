import Foundation

struct DiopterStep: Equatable, Sendable {
    let frameIndex: Int
    let targetDiopter: Double
    let lensPosition: Float
}

enum DiopterScheduleError: LocalizedError {
    case calibrationUnavailable
    case invalidCalibration
    case invalidDistanceRange

    var errorDescription: String? {
        switch self {
        case .calibrationUnavailable:
            return "A compatible focus calibration is required to capture a focal sweep."
        case .invalidCalibration:
            return "The focus calibration does not contain a valid monotonic sweep range."
        case .invalidDistanceRange:
            return "The requested focal sweep range is invalid."
        }
    }
}

enum DiopterSchedule {
    static let minFrameCount = 10
    static let maxFrameCount = 24
    static let defaultFrameCount = 24
    static let defaultNearDiopter: Double = 4.0 // 0.25 m
    static let defaultFarDiopter: Double = 0.0  // infinity (0.0 D)

    /// Generates diopter-spaced steps and maps them through the camera's calibrated lens-position curve.
    static func build(
        frameCount: Int = defaultFrameCount,
        nearDiopter: Double = defaultNearDiopter,
        farDiopter: Double = defaultFarDiopter,
        calibration: CalibrationLUT?
    ) throws -> [DiopterStep] {
        guard let calibration else {
            throw DiopterScheduleError.calibrationUnavailable
        }
        guard let calibratedRange = calibration.calibratedDiopterRange else {
            throw DiopterScheduleError.invalidCalibration
        }
        guard nearDiopter.isFinite,
              farDiopter.isFinite,
              farDiopter >= 0.0,
              nearDiopter > farDiopter else {
            throw DiopterScheduleError.invalidDistanceRange
        }

        let clampedCount = min(max(frameCount, minFrameCount), maxFrameCount)
        let dNear = min(max(nearDiopter, calibratedRange.lowerBound), calibratedRange.upperBound)
        let dFar = min(max(farDiopter, calibratedRange.lowerBound), calibratedRange.upperBound)
        guard dNear > dFar else {
            throw DiopterScheduleError.invalidDistanceRange
        }

        return try (0..<clampedCount).map { index in
            let fraction = Double(index) / Double(clampedCount - 1)
            let diopter = dNear - fraction * (dNear - dFar)
            let mapped = try calibration.lensPosition(forDiopter: diopter)
            return DiopterStep(
                frameIndex: index,
                targetDiopter: diopter,
                lensPosition: mapped
            )
        }
    }

    /// Resolves the active compatible `CalibrationLUT` (`Documents/calibration_lut.json` or bundled default)
    /// and builds a diopter-spaced focal sweep schedule.
    static func buildActive(
        frameCount: Int = defaultFrameCount,
        nearDiopter: Double = defaultNearDiopter,
        farDiopter: Double = defaultFarDiopter,
        machineId: String = DeviceHardwareInfo.readMachineIdentifier(),
        cameraPosition: String = "back_wide",
        overrideDirectory: URL = SceneBundleWriter.documentsDirectory()
    ) throws -> [DiopterStep] {
        let active = CalibrationLUT.loadActive(
            machineId: machineId,
            cameraPosition: cameraPosition,
            overrideDirectory: overrideDirectory
        )
        return try build(
            frameCount: frameCount,
            nearDiopter: nearDiopter,
            farDiopter: farDiopter,
            calibration: active
        )
    }

    /// Generates a uniform `lensPosition` sweep across `[uMin, uMax]` for calibration captures
    /// without requiring a pre-existing compatible `CalibrationLUT`.
    static func buildCalibrationSweep(
        frameCount: Int = defaultFrameCount,
        uMin: Float = 0.0,
        uMax: Float = 1.0,
        nominalCalibration: CalibrationLUT? = nil
    ) throws -> [DiopterStep] {
        guard uMin.isFinite, uMax.isFinite else {
            throw DiopterScheduleError.invalidDistanceRange
        }
        let lo = min(max(uMin, 0.0), 1.0)
        let hi = min(max(uMax, 0.0), 1.0)
        guard lo < hi else {
            throw DiopterScheduleError.invalidDistanceRange
        }

        let clampedCount = min(max(frameCount, minFrameCount), maxFrameCount)
        return (0..<clampedCount).map { index in
            let fraction = Float(index) / Float(clampedCount - 1)
            let u = lo + fraction * (hi - lo)
            let nominalDiopter: Double
            if let nominalCalibration {
                let d = Double(nominalCalibration.evaluate(lensPosition: u))
                nominalDiopter = (d.isFinite && d > 0) ? (1.0 / d) : 0.0
            } else {
                nominalDiopter = 0.0
            }
            return DiopterStep(
                frameIndex: index,
                targetDiopter: nominalDiopter,
                lensPosition: u
            )
        }
    }
}
