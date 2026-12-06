import Foundation

struct DffRunMetadata: Codable, Sendable, Equatable {
    static let currentSchemaVersion = "1.0"

    let schemaVersion: String
    let sceneId: String
    let timestampIso8601: String
    let calibrationSource: String?
    let lutFingerprint: CalibrationLUTFingerprint
    let outputWidth: Int
    let outputHeight: Int
    let workingWidth: Int
    let workingHeight: Int
    let latencyMs: Double
    let registrationMs: Double
    let metalComputeMs: Double
    let medianConfidence: Float
    let fallbackFrameCount: Int
    let memorySnapshot: MemorySnapshot
    let lidarMetrics: DepthComparisonMetrics?

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case sceneId = "scene_id"
        case timestampIso8601 = "timestamp_iso8601"
        case calibrationSource = "calibration_source"
        case lutFingerprint = "lut_fingerprint"
        case outputWidth = "output_width"
        case outputHeight = "output_height"
        case workingWidth = "working_width"
        case workingHeight = "working_height"
        case latencyMs = "latency_ms"
        case registrationMs = "registration_ms"
        case metalComputeMs = "metal_compute_ms"
        case medianConfidence = "median_confidence"
        case fallbackFrameCount = "fallback_frame_count"
        case memorySnapshot = "memory_snapshot"
        case lidarMetrics = "lidar_metrics"
    }

    static func make(
        result: DffReconstructionResult,
        lut: CalibrationLUT,
        calibrationSource: CalibrationSource? = nil,
        metrics: DepthComparisonMetrics? = nil,
        now: Date = Date()
    ) -> DffRunMetadata {
        DffRunMetadata(
            schemaVersion: currentSchemaVersion,
            sceneId: result.sceneId,
            timestampIso8601: SceneBundleWriter.makeISO8601String(date: now),
            calibrationSource: calibrationSource?.rawValue,
            lutFingerprint: lut.fingerprint,
            outputWidth: result.outputWidth,
            outputHeight: result.outputHeight,
            workingWidth: result.workingWidth,
            workingHeight: result.workingHeight,
            latencyMs: result.latencyMs,
            registrationMs: result.registrationMs,
            metalComputeMs: result.metalComputeMs,
            medianConfidence: result.medianConfidence,
            fallbackFrameCount: result.fallbackFrameCount,
            memorySnapshot: result.memorySnapshot,
            lidarMetrics: metrics
        )
    }
}

enum DffRunMetadataStore {
    static let filename = "dff_run_metadata.json"

    static func fileURL(in bundleURL: URL) -> URL {
        bundleURL.appendingPathComponent(filename, isDirectory: false)
    }

    static func load(from bundleURL: URL) throws -> DffRunMetadata? {
        let url = fileURL(in: bundleURL)
        guard FileManager.default.fileExists(atPath: url.path) else {
            return nil
        }
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(DffRunMetadata.self, from: data)
    }

    static func save(_ metadata: DffRunMetadata, to bundleURL: URL) throws {
        try FileManager.default.createDirectory(at: bundleURL, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(metadata)
        try data.write(to: fileURL(in: bundleURL), options: .atomic)
    }

    static func parseISO8601Date(_ value: String) -> Date? {
        let fractional = ISO8601DateFormatter()
        fractional.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let date = fractional.date(from: value) {
            return date
        }
        let standard = ISO8601DateFormatter()
        standard.formatOptions = [.withInternetDateTime]
        return standard.date(from: value)
    }

    static func latestDffTimestamp(in bundleURL: URL) -> (iso8601: String?, date: Date?) {
        if let meta = try? load(from: bundleURL) {
            return (meta.timestampIso8601, parseISO8601Date(meta.timestampIso8601))
        }
        let dffURL = bundleURL.appendingPathComponent("dff_depth.bin", isDirectory: false)
        if let attrs = try? FileManager.default.attributesOfItem(atPath: dffURL.path),
           let modDate = attrs[.modificationDate] as? Date {
            return (SceneBundleWriter.makeISO8601String(date: modDate), modDate)
        }
        return (nil, nil)
    }
}
