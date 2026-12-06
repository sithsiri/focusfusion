import Foundation

enum VLMRunStatus: String, Codable, Sendable, Equatable {
    case completed = "completed"
    case abortedMemory = "aborted_memory"
    case failed = "failed"
    case cancelled = "cancelled"
}

struct OnDeviceVLMRunRecord: Codable, Sendable, Equatable, Identifiable {
    let runId: String
    let timestampIso8601: String
    let sceneId: String
    let modelId: String
    let condition: DepthCondition
    let depthSource: DepthSource
    let question: String
    let formattedPrompt: String
    let metricSummary: String?
    let isCompositeImage: Bool
    let status: VLMRunStatus
    let errorMessage: String?
    let responseText: String
    let ttftMs: Double?
    let decodeTokPerSec: Double?
    let totalLatencyMs: Double
    let promptTokens: Int?
    let generatedTokens: Int
    let startPhysFootprintMB: Double
    let peakPhysFootprintMB: Double
    let endPhysFootprintMB: Double
    let startAvailableMemoryMB: Double
    let minAvailableMemoryMB: Double
    let endAvailableMemoryMB: Double
    let thermalStateStart: ThermalLevel
    let thermalStatePeak: ThermalLevel
    let thermalStateEnd: ThermalLevel
    let provenance: String
    let maxTokens: Int?
    let parentRunId: String?
    let dffRunTimestampIso8601: String?

    var id: String { runId }

    enum CodingKeys: String, CodingKey {
        case runId = "run_id"
        case timestampIso8601 = "timestamp_iso8601"
        case sceneId = "scene_id"
        case modelId = "model_id"
        case condition
        case depthSource = "depth_source"
        case question
        case formattedPrompt = "formatted_prompt"
        case metricSummary = "metric_summary"
        case isCompositeImage = "is_composite_image"
        case status
        case errorMessage = "error_message"
        case responseText = "response_text"
        case ttftMs = "ttft_ms"
        case decodeTokPerSec = "decode_tok_per_sec"
        case totalLatencyMs = "total_latency_ms"
        case promptTokens = "prompt_tokens"
        case generatedTokens = "generated_tokens"
        case startPhysFootprintMB = "start_phys_footprint_mb"
        case peakPhysFootprintMB = "peak_phys_footprint_mb"
        case endPhysFootprintMB = "end_phys_footprint_mb"
        case startAvailableMemoryMB = "start_available_memory_mb"
        case minAvailableMemoryMB = "min_available_memory_mb"
        case endAvailableMemoryMB = "end_available_memory_mb"
        case thermalStateStart = "thermal_state_start"
        case thermalStatePeak = "thermal_state_peak"
        case thermalStateEnd = "thermal_state_end"
        case provenance
        case maxTokens = "max_tokens"
        case parentRunId = "parent_run_id"
        case dffRunTimestampIso8601 = "dff_run_timestamp_iso8601"
    }

    static func make(
        sceneId: String,
        modelId: String,
        input: FormattedVQAInput,
        question: String,
        outcome: VLMStagedRunOutcome,
        provenance: String = defaultProvenance,
        maxTokens: Int? = nil,
        parentRunId: String? = nil,
        dffRunTimestampIso8601: String? = nil,
        now: Date = Date()
    ) -> OnDeviceVLMRunRecord {
        let t = outcome.telemetry
        return OnDeviceVLMRunRecord(
            runId: UUID().uuidString.lowercased(),
            timestampIso8601: SceneBundleWriter.makeISO8601String(date: now),
            sceneId: sceneId,
            modelId: modelId,
            condition: input.condition,
            depthSource: input.depthSource,
            question: question,
            formattedPrompt: input.promptText,
            metricSummary: input.metricSummary,
            isCompositeImage: input.isCompositeImage,
            status: outcome.status,
            errorMessage: outcome.errorMessage,
            responseText: outcome.result?.text ?? "",
            ttftMs: t.ttftMs,
            decodeTokPerSec: t.decodeTokPerSec,
            totalLatencyMs: t.totalLatencyMs,
            promptTokens: t.promptTokens,
            generatedTokens: t.generatedTokens,
            startPhysFootprintMB: t.startPhysFootprintMB,
            peakPhysFootprintMB: t.peakPhysFootprintMB,
            endPhysFootprintMB: t.endPhysFootprintMB,
            startAvailableMemoryMB: t.startAvailableMemoryMB,
            minAvailableMemoryMB: t.minAvailableMemoryMB,
            endAvailableMemoryMB: t.endAvailableMemoryMB,
            thermalStateStart: t.thermalStateStart,
            thermalStatePeak: t.thermalStatePeak,
            thermalStateEnd: t.thermalStateEnd,
            provenance: provenance,
            maxTokens: maxTokens,
            parentRunId: parentRunId,
            dffRunTimestampIso8601: dffRunTimestampIso8601
        )
    }

    static var defaultProvenance: String {
        #if targetEnvironment(simulator)
        return "simulator"
        #else
        return "device_measured"
        #endif
    }
}

struct OnDeviceVLMRunLog: Codable, Sendable, Equatable {
    static let currentSchemaVersion = "1.0"

    let schemaVersion: String
    let sceneId: String
    var updatedAtIso8601: String
    var runs: [OnDeviceVLMRunRecord]

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case sceneId = "scene_id"
        case updatedAtIso8601 = "updated_at_iso8601"
        case runs
    }

    init(
        schemaVersion: String = OnDeviceVLMRunLog.currentSchemaVersion,
        sceneId: String,
        updatedAtIso8601: String = SceneBundleWriter.makeISO8601String(date: Date()),
        runs: [OnDeviceVLMRunRecord]
    ) {
        self.schemaVersion = schemaVersion
        self.sceneId = sceneId
        self.updatedAtIso8601 = updatedAtIso8601
        self.runs = runs
    }
}

enum VLMRunLogStore {
    static let filename = "ondevice_vlm_runs.json"
    private static let ioLock = NSLock()

    static func fileURL(in bundleURL: URL) -> URL {
        bundleURL.appendingPathComponent(filename)
    }

    static func load(from bundleURL: URL) throws -> OnDeviceVLMRunLog? {
        let url = fileURL(in: bundleURL)
        guard FileManager.default.fileExists(atPath: url.path) else {
            return nil
        }
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(OnDeviceVLMRunLog.self, from: data)
    }

    @discardableResult
    static func append(
        _ record: OnDeviceVLMRunRecord,
        to bundleURL: URL
    ) throws -> OnDeviceVLMRunLog {
        ioLock.lock()
        defer { ioLock.unlock() }

        try FileManager.default.createDirectory(at: bundleURL, withIntermediateDirectories: true)
        var log = try load(from: bundleURL) ?? OnDeviceVLMRunLog(sceneId: record.sceneId, runs: [])
        log.updatedAtIso8601 = SceneBundleWriter.makeISO8601String(date: Date())
        log.runs.append(record)

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(log)
        try data.write(to: fileURL(in: bundleURL), options: .atomic)
        return log
    }
}
