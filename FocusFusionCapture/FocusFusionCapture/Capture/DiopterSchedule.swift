import Foundation

struct DiopterStep: Equatable, Sendable {
    let frameIndex: Int
    let targetDiopter: Double
    let lensPosition: Float
}

enum DiopterSchedule {
    static let minFrameCount = 10
    static let maxFrameCount = 15
    static let defaultFrameCount = 12
    static let defaultNearDiopter: Double = 4.0 // 0.25 m
    static let defaultFarDiopter: Double = 0.2  // 5.0 m
    static let defaultReferenceNearDiopter: Double = 4.5

    /// Generates `frameCount` steps sampled uniformly in diopters (`1/d`) from `nearDiopter` to `farDiopter`.
    /// Maps diopters monotonically onto AVFoundation `lensPosition` (`0.0` near .. `1.0` far).
    static func build(
        frameCount: Int = defaultFrameCount,
        nearDiopter: Double = defaultNearDiopter,
        farDiopter: Double = defaultFarDiopter,
        referenceNearDiopter: Double = defaultReferenceNearDiopter
    ) -> [DiopterStep] {
        let clampedCount = min(max(frameCount, minFrameCount), maxFrameCount)
        let dNear = max(nearDiopter, farDiopter + 0.05)
        let dFar = max(0.0, farDiopter)
        let denom = max(referenceNearDiopter, dNear)

        return (0..<clampedCount).map { index in
            let fraction = Double(index) / Double(clampedCount - 1)
            let diopter = dNear - fraction * (dNear - dFar)
            let mapped = Float(min(max(1.0 - (diopter / denom), 0.0), 1.0))
            return DiopterStep(
                frameIndex: index,
                targetDiopter: diopter,
                lensPosition: mapped
            )
        }
    }
}
