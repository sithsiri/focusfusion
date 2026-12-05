import Foundation

struct CalibrationLUT: Codable, Sendable, Equatable {
    struct Coefficients: Codable, Sendable, Equatable {
        let a: Double
        let b: Double
        let c: Double
    }

    struct Domain: Codable, Sendable, Equatable {
        let uMin: Double
        let uMax: Double
        let minDepthM: Double
        let maxDepthM: Double
        let minDiopter: Double
        let maxDiopter: Double

        enum CodingKeys: String, CodingKey {
            case uMin = "u_min"
            case uMax = "u_max"
            case minDepthM = "min_depth_m"
            case maxDepthM = "max_depth_m"
            case minDiopter = "min_diopter"
            case maxDiopter = "max_diopter"
        }
    }

    struct BreathingPrior: Codable, Sendable, Equatable {
        let slope: Double
        let intercept: Double
    }

    let schemaVersion: String
    let deviceModel: String
    let machineId: String
    let cameraPosition: String
    let focusOperator: String
    let filterMode: String
    let workingResolution: [Int]
    let modelType: String
    let coefficients: Coefficients
    let domain: Domain
    let breathingPrior: BreathingPrior

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case deviceModel = "device_model"
        case machineId = "machine_id"
        case cameraPosition = "camera_position"
        case focusOperator = "focus_operator"
        case filterMode = "filter_mode"
        case workingResolution = "working_resolution"
        case modelType = "model_type"
        case coefficients
        case domain
        case breathingPrior = "breathing_prior"
    }

    var workingWidth: Int {
        workingResolution.count >= 2 ? workingResolution[0] : 640
    }

    var workingHeight: Int {
        workingResolution.count >= 2 ? workingResolution[1] : 480
    }

    /// Evaluates the clamped reciprocal-distance (`1/d`) calibration curve in Float32,
    /// matching `focusfusion_dff.calibration.CalibrationLUT.evaluate`.
    func evaluate(lensPosition: Float) -> Float {
        let uMin = Float(domain.uMin)
        let uMax = Float(domain.uMax)
        let u = min(max(lensPosition, uMin), uMax)
        let a = Float(coefficients.a)
        let b = Float(coefficients.b)
        let c = Float(coefficients.c)
        let invD = a * u + b + c * u * u
        let clampedInvD = min(max(invD, Float(domain.minDiopter)), Float(domain.maxDiopter))
        return 1.0 / clampedInvD
    }

    func evaluate(lensPositionMap: [Float]) -> [Float] {
        var out = [Float](repeating: 0, count: lensPositionMap.count)
        for i in lensPositionMap.indices {
            out[i] = evaluate(lensPosition: lensPositionMap[i])
        }
        return out
    }

    func expectedBreathingScale(for lensPosition: Float) -> Float {
        let raw = Float(breathingPrior.slope) * lensPosition + Float(breathingPrior.intercept)
        return min(max(raw, 0.85), 1.20)
    }

    var calibratedDiopterRange: ClosedRange<Double>? {
        let uMin = domain.uMin
        let uMax = domain.uMax
        guard uMin.isFinite,
              uMax.isFinite,
              uMin >= 0,
              uMax <= 1,
              uMin < uMax,
              coefficients.a.isFinite,
              coefficients.b.isFinite,
              coefficients.c.isFinite else {
            return nil
        }

        let derivativeMin = coefficients.a + 2 * coefficients.c * uMin
        let derivativeMax = coefficients.a + 2 * coefficients.c * uMax
        guard derivativeMin.isFinite,
              derivativeMax.isFinite,
              abs(derivativeMin) > 1e-10,
              abs(derivativeMax) > 1e-10,
              derivativeMin.sign == derivativeMax.sign else {
            return nil
        }

        let invDMin = reciprocalDistance(at: uMin)
        let invDMax = reciprocalDistance(at: uMax)
        let minDiopter = max(domain.minDiopter, min(invDMin, invDMax))
        let maxDiopter = min(domain.maxDiopter, max(invDMin, invDMax))
        guard minDiopter.isFinite,
              maxDiopter.isFinite,
              minDiopter > 0,
              minDiopter < maxDiopter else {
            return nil
        }
        return minDiopter...maxDiopter
    }

    func lensPosition(forDiopter diopter: Double) throws -> Float {
        guard diopter.isFinite, let calibratedRange = calibratedDiopterRange else {
            throw DffPipelineError.invalidCalibrationDomain
        }
        let target = min(max(diopter, calibratedRange.lowerBound), calibratedRange.upperBound)
        var lower = domain.uMin
        var upper = domain.uMax
        let increasing = reciprocalDistance(at: upper) > reciprocalDistance(at: lower)

        for _ in 0..<48 {
            let midpoint = (lower + upper) * 0.5
            let value = reciprocalDistance(at: midpoint)
            if (value < target) == increasing {
                lower = midpoint
            } else {
                upper = midpoint
            }
        }
        return Float((lower + upper) * 0.5)
    }

    func isCompatible(machineId: String, cameraPosition: String) -> Bool {
        self.machineId == machineId && self.cameraPosition == cameraPosition
    }

    private func reciprocalDistance(at lensPosition: Double) -> Double {
        coefficients.a * lensPosition + coefficients.b + coefficients.c * lensPosition * lensPosition
    }

    static func decode(from data: Data) throws -> CalibrationLUT {
        let lut = try JSONDecoder().decode(CalibrationLUT.self, from: data)
        guard lut.schemaVersion == "1.0" else {
            throw DffPipelineError.unsupportedCalibrationSchema(lut.schemaVersion)
        }
        guard lut.domain.minDiopter > 0, lut.domain.maxDiopter >= lut.domain.minDiopter else {
            throw DffPipelineError.invalidCalibrationDomain
        }
        return lut
    }

    static func load(from url: URL) throws -> CalibrationLUT {
        let data = try Data(contentsOf: url)
        return try decode(from: data)
    }

    static func loadBundledDefault() -> CalibrationLUT? {
        guard let url = Bundle.main.url(forResource: "calibration_lut", withExtension: "json") else {
            return nil
        }
        return try? load(from: url)
    }
}
