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
    static let defaultFarDiopter: Double = 0.2  // 5.0 m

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
              nearDiopter > farDiopter else {
            throw DiopterScheduleError.invalidDistanceRange
        }

        let clampedCount = min(max(frameCount, minFrameCount), maxFrameCount)
        let dNear = min(max(nearDiopter, calibratedRange.lowerBound), calibratedRange.upperBound)
        let dFar = min(max(farDiopter, calibratedRange.lowerBound), calibratedRange.upperBound)
        guard dNear >= dFar else {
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
}
