import CoreGraphics
import Foundation

struct VLMGenerationConfig: Sendable, Equatable {
    var maxTokens: Int = 160
    var temperature: Float = 0.0
    var topP: Float = 1.0
    var repetitionPenalty: Float? = 1.05
}

struct VLMGenerationResult: Sendable, Equatable {
    let text: String
    let promptTokens: Int?
    let generatedTokens: Int
    let ttftMs: Double?
    let decodeTokPerSec: Double?
    let totalLatencyMs: Double
    let peakPhysFootprintMB: Double
    let minAvailableMemoryMB: Double
    let endPhysFootprintMB: Double
    let endAvailableMemoryMB: Double
    let thermalStateStart: ThermalLevel
    let thermalStatePeak: ThermalLevel
    let thermalStateEnd: ThermalLevel
}

enum VLMModelPreset: String, CaseIterable, Identifiable, Codable, Sendable {
    case fastVLM0_5B = "fastvlm_0_5b_4bit"
    case fastVLM1_5B = "fastvlm_1_5b_4bit"
    case smolVLM2_500M = "smolvlm2_500m_4bit"
    case smolVLM2_2_2B = "smolvlm2_2_2b_4bit"

    static let primary: VLMModelPreset = .smolVLM2_500M

    var id: String { rawValue }

    var huggingFaceId: String {
        switch self {
        case .fastVLM0_5B:
            return "ekryski/FastVLM-0.5B-4bit"
        case .fastVLM1_5B:
            return "EZCon/FastVLM-1.5B-4bit-mlx"
        case .smolVLM2_500M:
            return "josephnguyencse/SmolVLM2-500M-Video-Instruct-mlx-4bit"
        case .smolVLM2_2_2B:
            return "smdesai/SmolVLM2-2.2B-Instruct-4bit"
        }
    }

    var displayName: String {
        switch self {
        case .fastVLM0_5B:
            return "FastVLM-0.5B (4-bit)"
        case .fastVLM1_5B:
            return "FastVLM-1.5B (4-bit)"
        case .smolVLM2_500M:
            return "SmolVLM2-500M (4-bit)"
        case .smolVLM2_2_2B:
            return "SmolVLM2-2.2B (4-bit)"
        }
    }

    var minimumAvailableMemoryMB: Double {
        switch self {
        case .fastVLM0_5B:
            return 1200.0
        case .fastVLM1_5B:
            return 1750.0
        case .smolVLM2_500M:
            return 900.0
        case .smolVLM2_2_2B:
            return 2100.0
        }
    }

    var isPrimaryRunner: Bool {
        switch self {
        case .smolVLM2_500M:
            return true
        case .fastVLM0_5B, .fastVLM1_5B, .smolVLM2_2_2B:
            return false
        }
    }

    static func preset(forModelId modelId: String) -> VLMModelPreset? {
        let trimmed = modelId.trimmingCharacters(in: .whitespacesAndNewlines)
        if let exact = Self.allCases.first(where: { $0.huggingFaceId == trimmed || $0.rawValue == trimmed }) {
            return exact
        }
        let lower = trimmed.lowercased()
        return Self.allCases.first(where: {
            $0.huggingFaceId.lowercased() == lower || $0.rawValue.lowercased() == lower
        })
    }

    static func minimumAvailableMemoryMB(forModelId modelId: String) -> Double {
        if let preset = preset(forModelId: modelId) {
            return preset.minimumAvailableMemoryMB
        }
        let lower = modelId.lowercased()
        if lower.contains("2.2b") { return smolVLM2_2_2B.minimumAvailableMemoryMB }
        if lower.contains("1.5b") { return fastVLM1_5B.minimumAvailableMemoryMB }
        if lower.contains("500m") { return smolVLM2_500M.minimumAvailableMemoryMB }
        return fastVLM0_5B.minimumAvailableMemoryMB
    }
}

enum VLMExecutionError: LocalizedError, Equatable {
    case captureResourcesStillActive
    case insufficientAvailableMemory(availableMB: Double, requiredMB: Double)
    case memoryPressureAborted
    case modelNotLoaded
    case invalidInput(String)
    case runnerFailure(String)

    var errorDescription: String? {
        switch self {
        case .captureResourcesStillActive:
            return "Cannot load VLM weights while AVCaptureSession or DfF focal-stack buffers are still active."
        case .insufficientAvailableMemory(let availableMB, let requiredMB):
            return String(
                format: "Insufficient available memory to load VLM (%.0f MB available < %.0f MB safety floor).",
                availableMB,
                requiredMB
            )
        case .memoryPressureAborted:
            return "VLM inference aborted due to iOS memory-pressure warning to prevent Jetsam termination."
        case .modelNotLoaded:
            return "VLM model weights are not loaded."
        case .invalidInput(let detail):
            return "Invalid VLM input: \(detail)"
        case .runnerFailure(let detail):
            return "On-device VLM execution failed: \(detail)"
        }
    }
}

protocol CaptureBufferReleasing: Sendable {
    @MainActor var areCaptureAndDffBuffersReleased: Bool { get }
    @MainActor func releaseResourcesForVLM() async
}

protocol OnDeviceVLMRunner: AnyObject, Sendable {
    var modelId: String { get }
    var supportsMultipleImages: Bool { get }
    var isLoaded: Bool { get }

    func loadModel(progressHandler: (@Sendable (Double) -> Void)?) async throws
    func generate(
        input: FormattedVQAInput,
        config: VLMGenerationConfig,
        onFirstToken: (@Sendable () -> Void)?,
        onTokenChunk: (@Sendable (String) -> Void)?
    ) async throws -> VLMGenerationResult
    func unloadAndPurgeCaches() async
}

struct VLMStagedRunOutcome: Sendable {
    let result: VLMGenerationResult?
    let telemetry: HardwareTelemetrySnapshot
    let status: VLMRunStatus
    let errorMessage: String?
}

/// Enforces staged memory handoff:
/// Capture/DfF Release -> Available-Memory Preflight -> Load VLM -> Inference -> Guaranteed Unload & Cache Purge.
final class VLMResourceCoordinator: @unchecked Sendable {
    private let resourceReleaser: any CaptureBufferReleasing
    private let sampler: any SystemResourceSampling
    private let minimumAvailableMemoryMB: Double
    private let allowZeroAvailableMemoryOnSimulator: Bool

    init(
        resourceReleaser: any CaptureBufferReleasing,
        sampler: any SystemResourceSampling = LiveSystemResourceSampler(),
        minimumAvailableMemoryMB: Double = 1200.0,
        allowZeroAvailableMemoryOnSimulator: Bool = true
    ) {
        self.resourceReleaser = resourceReleaser
        self.sampler = sampler
        self.minimumAvailableMemoryMB = minimumAvailableMemoryMB
        self.allowZeroAvailableMemoryOnSimulator = allowZeroAvailableMemoryOnSimulator
    }

    func executeStagedRun(
        runner: any OnDeviceVLMRunner,
        input: FormattedVQAInput,
        config: VLMGenerationConfig = VLMGenerationConfig(),
        requiredHeadroomMB: Double? = nil,
        loadProgressHandler: (@Sendable (Double) -> Void)? = nil,
        onFirstToken: (@Sendable () -> Void)? = nil,
        onTokenChunk: (@Sendable (String) -> Void)? = nil
    ) async -> VLMStagedRunOutcome {
        let floorMB = requiredHeadroomMB ?? minimumAvailableMemoryMB
        let lifecycleMonitor = HardwareTelemetryMonitor(sampler: sampler)

        // 1. Ensure AVCaptureSession and DfF focal-stack buffers are released before touching model weights.
        let alreadyReleased = await MainActor.run { resourceReleaser.areCaptureAndDffBuffersReleased }
        if !alreadyReleased {
            await resourceReleaser.releaseResourcesForVLM()
        }
        let releasedNow = await MainActor.run { resourceReleaser.areCaptureAndDffBuffersReleased }
        guard releasedNow else {
            let snap = lifecycleMonitor.finish()
            return VLMStagedRunOutcome(
                result: nil,
                telemetry: snap,
                status: .abortedMemory,
                errorMessage: VLMExecutionError.captureResourcesStillActive.localizedDescription
            )
        }

        // 2. Preflight available memory check before allocating model weights.
        let preflightMem = sampler.sampleMemory()
        lifecycleMonitor.recordSample()
        let availMB = preflightMem.availableMemoryMB

        let bypassSimulatorZero: Bool
        #if targetEnvironment(simulator)
        bypassSimulatorZero = allowZeroAvailableMemoryOnSimulator && preflightMem.availableMemoryBytes == 0
        #else
        bypassSimulatorZero = false
        #endif

        if !bypassSimulatorZero && availMB < floorMB {
            await runner.unloadAndPurgeCaches()
            let snap = lifecycleMonitor.finish()
            let err = VLMExecutionError.insufficientAvailableMemory(availableMB: availMB, requiredMB: floorMB)
            return VLMStagedRunOutcome(
                result: nil,
                telemetry: snap,
                status: .abortedMemory,
                errorMessage: err.localizedDescription
            )
        }

        // 3. Load -> Infer -> Unload & Purge (guaranteed even on error or cancellation).
        do {
            try await runner.loadModel(progressHandler: loadProgressHandler)
            lifecycleMonitor.recordSample()

            let genResult = try await runner.generate(
                input: input,
                config: config,
                onFirstToken: onFirstToken,
                onTokenChunk: onTokenChunk
            )
            lifecycleMonitor.recordSample()

            await runner.unloadAndPurgeCaches()
            let postUnloadSnap = lifecycleMonitor.finish(
                promptTokens: genResult.promptTokens,
                overrideGeneratedTokens: genResult.generatedTokens
            )

            let mergedTelemetry = HardwareTelemetrySnapshot(
                ttftMs: genResult.ttftMs,
                decodeTokPerSec: genResult.decodeTokPerSec,
                totalLatencyMs: genResult.totalLatencyMs,
                promptTokens: genResult.promptTokens,
                generatedTokens: genResult.generatedTokens,
                startPhysFootprintMB: postUnloadSnap.startPhysFootprintMB,
                peakPhysFootprintMB: max(genResult.peakPhysFootprintMB, postUnloadSnap.peakPhysFootprintMB),
                endPhysFootprintMB: postUnloadSnap.endPhysFootprintMB,
                startAvailableMemoryMB: postUnloadSnap.startAvailableMemoryMB,
                minAvailableMemoryMB: minPositive(genResult.minAvailableMemoryMB, postUnloadSnap.minAvailableMemoryMB),
                endAvailableMemoryMB: postUnloadSnap.endAvailableMemoryMB,
                thermalStateStart: postUnloadSnap.thermalStateStart,
                thermalStatePeak: max(genResult.thermalStatePeak, postUnloadSnap.thermalStatePeak),
                thermalStateEnd: postUnloadSnap.thermalStateEnd
            )

            return VLMStagedRunOutcome(
                result: genResult,
                telemetry: mergedTelemetry,
                status: .completed,
                errorMessage: nil
            )
        } catch {
            await runner.unloadAndPurgeCaches()
            let snap = lifecycleMonitor.finish()
            let status: VLMRunStatus
            if let vlmErr = error as? VLMExecutionError, vlmErr == .memoryPressureAborted {
                status = .abortedMemory
            } else if error is CancellationError {
                status = .cancelled
            } else {
                status = .failed
            }
            return VLMStagedRunOutcome(
                result: nil,
                telemetry: snap,
                status: status,
                errorMessage: error.localizedDescription
            )
        }
    }

    private func minPositive(_ a: Double, _ b: Double) -> Double {
        if a <= 0 { return b }
        if b <= 0 { return a }
        return min(a, b)
    }
}
