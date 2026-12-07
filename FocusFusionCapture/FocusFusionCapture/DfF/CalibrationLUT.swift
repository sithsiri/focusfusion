import Foundation

enum CalibrationSource: String, Sendable, Equatable {
    case userOverride = "user_override"
    case bundledDefault = "bundled_default"
    case none = "none"

    var displayLabel: String {
        switch self {
        case .userOverride:
            return "User Calibrated"
        case .bundledDefault:
            return "Bundled Default"
        case .none:
            return "None"
        }
    }
}

struct CalibrationLUTFingerprint: Codable, Sendable, Equatable {
    let modelType: String
    let focusOperator: String
    let filterMode: String
    let workingResolution: [Int]
    let coefficients: CalibrationLUT.Coefficients
    let createdAtIso8601: String?

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case focusOperator = "focus_operator"
        case filterMode = "filter_mode"
        case workingResolution = "working_resolution"
        case coefficients
        case createdAtIso8601 = "created_at_iso8601"
    }

    var compactSummary: String {
        let res = workingResolution.count >= 2
            ? "\(workingResolution[0])x\(workingResolution[1])"
            : "unknown"
        let coeff = String(
            format: "a=%.3f b=%.3f c=%.3f",
            coefficients.a,
            coefficients.b,
            coefficients.c
        )
        if let createdAtIso8601, !createdAtIso8601.isEmpty {
            return "\(modelType) | \(focusOperator)/\(filterMode) | \(res) | \(coeff) | \(createdAtIso8601)"
        }
        return "\(modelType) | \(focusOperator)/\(filterMode) | \(res) | \(coeff)"
    }
}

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

    struct ModelFitSummary: Codable, Sendable, Equatable {
        let a: Double?
        let b: Double?
        let c: Double?
        let r2Diopter: Double?
        let rmseDiopter: Double?
        let rmseMeters: Double?
        let absRel: Double?

        enum CodingKeys: String, CodingKey {
            case a
            case b
            case c
            case r2Diopter = "r2_diopter"
            case rmseDiopter = "rmse_diopter"
            case rmseMeters = "rmse_meters"
            case absRel = "abs_rel"
        }
    }

    struct FitDiagnostics: Codable, Sendable, Equatable {
        let method: String?
        let sampleCountRaw: Int?
        let sampleCountBalanced: Int?
        let sampleCountFiltered: Int?
        let scenesUsed: [String]?
        let r2Diopter: Double?
        let rmseDiopter: Double?
        let rmseMeters: Double?
        let absRel: Double?
        let quadraticMonotonicFullDomain: Bool?
        let isMonotonic: Bool?
        let uCoverageMin: Double?
        let uCoverageMax: Double?
        let diopterCoverageMin: Double?
        let diopterCoverageMax: Double?
        let nearCount: Int?
        let midCount: Int?
        let farCount: Int?
        let huberAffine: ModelFitSummary?
        let ransacAffine: ModelFitSummary?
        let quadraticComparison: ModelFitSummary?

        enum CodingKeys: String, CodingKey {
            case method
            case sampleCountRaw = "sample_count_raw"
            case sampleCountBalanced = "sample_count_balanced"
            case sampleCountFiltered = "sample_count_filtered"
            case scenesUsed = "scenes_used"
            case r2Diopter = "r2_diopter"
            case rmseDiopter = "rmse_diopter"
            case rmseMeters = "rmse_meters"
            case absRel = "abs_rel"
            case quadraticMonotonicFullDomain = "quadratic_monotonic_full_domain"
            case isMonotonic = "is_monotonic"
            case uCoverageMin = "u_coverage_min"
            case uCoverageMax = "u_coverage_max"
            case diopterCoverageMin = "diopter_coverage_min"
            case diopterCoverageMax = "diopter_coverage_max"
            case nearCount = "near_count"
            case midCount = "mid_count"
            case farCount = "far_count"
            case huberAffine = "huber_affine"
            case ransacAffine = "ransac_affine"
            case quadraticComparison = "quadratic_comparison"
        }

        init(
            method: String? = nil,
            sampleCountRaw: Int? = nil,
            sampleCountBalanced: Int? = nil,
            sampleCountFiltered: Int? = nil,
            scenesUsed: [String]? = nil,
            r2Diopter: Double? = nil,
            rmseDiopter: Double? = nil,
            rmseMeters: Double? = nil,
            absRel: Double? = nil,
            quadraticMonotonicFullDomain: Bool? = nil,
            isMonotonic: Bool? = nil,
            uCoverageMin: Double? = nil,
            uCoverageMax: Double? = nil,
            diopterCoverageMin: Double? = nil,
            diopterCoverageMax: Double? = nil,
            nearCount: Int? = nil,
            midCount: Int? = nil,
            farCount: Int? = nil,
            huberAffine: ModelFitSummary? = nil,
            ransacAffine: ModelFitSummary? = nil,
            quadraticComparison: ModelFitSummary? = nil
        ) {
            self.method = method
            self.sampleCountRaw = sampleCountRaw
            self.sampleCountBalanced = sampleCountBalanced
            self.sampleCountFiltered = sampleCountFiltered
            self.scenesUsed = scenesUsed
            self.r2Diopter = r2Diopter
            self.rmseDiopter = rmseDiopter
            self.rmseMeters = rmseMeters
            self.absRel = absRel
            self.quadraticMonotonicFullDomain = quadraticMonotonicFullDomain
            self.isMonotonic = isMonotonic
            self.uCoverageMin = uCoverageMin
            self.uCoverageMax = uCoverageMax
            self.diopterCoverageMin = diopterCoverageMin
            self.diopterCoverageMax = diopterCoverageMax
            self.nearCount = nearCount
            self.midCount = midCount
            self.farCount = farCount
            self.huberAffine = huberAffine
            self.ransacAffine = ransacAffine
            self.quadraticComparison = quadraticComparison
        }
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
    let fitDiagnostics: FitDiagnostics?
    let createdAtIso8601: String?

    init(
        schemaVersion: String,
        deviceModel: String,
        machineId: String,
        cameraPosition: String,
        focusOperator: String,
        filterMode: String,
        workingResolution: [Int],
        modelType: String,
        coefficients: Coefficients,
        domain: Domain,
        breathingPrior: BreathingPrior,
        fitDiagnostics: FitDiagnostics? = nil,
        createdAtIso8601: String? = nil
    ) {
        self.schemaVersion = schemaVersion
        self.deviceModel = deviceModel
        self.machineId = machineId
        self.cameraPosition = cameraPosition
        self.focusOperator = focusOperator
        self.filterMode = filterMode
        self.workingResolution = workingResolution
        self.modelType = modelType
        self.coefficients = coefficients
        self.domain = domain
        self.breathingPrior = breathingPrior
        self.fitDiagnostics = fitDiagnostics
        self.createdAtIso8601 = createdAtIso8601
    }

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
        case fitDiagnostics = "fit_diagnostics"
        case createdAtIso8601 = "created_at_iso8601"
    }

    var workingWidth: Int {
        workingResolution.count >= 2 ? workingResolution[0] : 640
    }

    var workingHeight: Int {
        workingResolution.count >= 2 ? workingResolution[1] : 480
    }

    var fingerprint: CalibrationLUTFingerprint {
        CalibrationLUTFingerprint(
            modelType: modelType,
            focusOperator: focusOperator,
            filterMode: filterMode,
            workingResolution: workingResolution,
            coefficients: coefficients,
            createdAtIso8601: createdAtIso8601
        )
    }

    var compactSummary: String {
        fingerprint.compactSummary
    }

    /// Returns the working resolution oriented to match the aspect orientation (portrait vs. landscape) of `width x height`.
    func orientedWorkingResolution(forWidth width: Int, height: Int) -> (width: Int, height: Int) {
        let baseW = workingWidth
        let baseH = workingHeight
        guard width > 0, height > 0, baseW > 0, baseH > 0 else {
            return (baseW, baseH)
        }
        let inputIsPortrait = height > width
        let baseIsPortrait = baseH > baseW
        return (inputIsPortrait != baseIsPortrait) ? (baseH, baseW) : (baseW, baseH)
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
        if clampedInvD <= 0.0 {
            return Float.greatestFiniteMagnitude
        }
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
              minDiopter >= 0,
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
        guard lut.domain.minDiopter >= 0,
              lut.domain.maxDiopter > 0,
              lut.domain.maxDiopter >= lut.domain.minDiopter else {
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

    static let activeFileName = "calibration_lut.json"

    static func legacyUserOverrideURL(in directory: URL = SceneBundleWriter.documentsDirectory()) -> URL {
        directory.appendingPathComponent(activeFileName, isDirectory: false)
    }

    static func userOverrideURL(
        for cameraPosition: String = "back_wide",
        in directory: URL = SceneBundleWriter.documentsDirectory()
    ) -> URL {
        let sanitized = cameraPosition
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "..", with: "_")
        return directory.appendingPathComponent("calibration_lut_\(sanitized).json", isDirectory: false)
    }

    static func loadUserOverride(
        for cameraPosition: String = "back_wide",
        in directory: URL = SceneBundleWriter.documentsDirectory()
    ) -> CalibrationLUT? {
        let url = userOverrideURL(for: cameraPosition, in: directory)
        if FileManager.default.fileExists(atPath: url.path) {
            return try? load(from: url)
        }
        if cameraPosition == "back_wide" {
            let legacyURL = legacyUserOverrideURL(in: directory)
            if FileManager.default.fileExists(atPath: legacyURL.path) {
                return try? load(from: legacyURL)
            }
        }
        return nil
    }

    static func loadActive(overrideDirectory: URL = SceneBundleWriter.documentsDirectory()) -> CalibrationLUT? {
        loadUserOverride(for: "back_wide", in: overrideDirectory) ?? loadBundledDefault()
    }

    static func loadActive(
        machineId: String,
        cameraPosition: String = "back_wide",
        overrideDirectory: URL = SceneBundleWriter.documentsDirectory()
    ) -> CalibrationLUT? {
        if let userLUT = loadUserOverride(for: cameraPosition, in: overrideDirectory),
           userLUT.isCompatible(machineId: machineId, cameraPosition: cameraPosition) {
            return userLUT
        }
        if let bundled = loadBundledDefault(),
           bundled.isCompatible(machineId: machineId, cameraPosition: cameraPosition) {
            return bundled
        }
        return nil
    }

    static func activeSource(
        machineId: String,
        cameraPosition: String = "back_wide",
        overrideDirectory: URL = SceneBundleWriter.documentsDirectory()
    ) -> CalibrationSource {
        if let userLUT = loadUserOverride(for: cameraPosition, in: overrideDirectory),
           userLUT.isCompatible(machineId: machineId, cameraPosition: cameraPosition) {
            return .userOverride
        }
        if let bundled = loadBundledDefault(),
           bundled.isCompatible(machineId: machineId, cameraPosition: cameraPosition) {
            return .bundledDefault
        }
        return .none
    }

    func exportData() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return try encoder.encode(self)
    }

    @discardableResult
    static func saveActive(
        _ lut: CalibrationLUT,
        to directory: URL = SceneBundleWriter.documentsDirectory()
    ) throws -> URL {
        guard lut.schemaVersion == "1.0" else {
            throw DffPipelineError.unsupportedCalibrationSchema(lut.schemaVersion)
        }
        guard lut.calibratedDiopterRange != nil else {
            throw DffPipelineError.invalidCalibrationDomain
        }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let dest = userOverrideURL(for: lut.cameraPosition, in: directory)
        let data = try lut.exportData()
        try data.write(to: dest, options: .atomic)
        return dest
    }

    static func resetActive(
        for cameraPosition: String = "back_wide",
        in directory: URL = SceneBundleWriter.documentsDirectory()
    ) throws {
        let url = userOverrideURL(for: cameraPosition, in: directory)
        if FileManager.default.fileExists(atPath: url.path) {
            try FileManager.default.removeItem(at: url)
        }
        if cameraPosition == "back_wide" {
            let legacyURL = legacyUserOverrideURL(in: directory)
            if FileManager.default.fileExists(atPath: legacyURL.path) {
                try FileManager.default.removeItem(at: legacyURL)
            }
        }
    }
}
