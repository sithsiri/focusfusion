import Foundation
import MLXLMCommon

/// Fallback 4-bit SmolVLM2 runner conforming to `OnDeviceVLMRunner` (single-image composite mode).
final class MLXSmolVLM2Runner: OnDeviceVLMRunner, @unchecked Sendable {
    enum Variant: Sendable {
        case fiveHundredMillion4Bit
        case twoPointTwoBillion4Bit
        case custom(modelId: String)

        var modelId: String {
            switch self {
            case .fiveHundredMillion4Bit:
                return VLMModelPreset.smolVLM2_500M.huggingFaceId
            case .twoPointTwoBillion4Bit:
                return VLMModelPreset.smolVLM2_2_2B.huggingFaceId
            case .custom(let id):
                return id
            }
        }
    }

    private let engine: MLXVLMEngine

    var modelId: String { engine.modelId }
    var supportsMultipleImages: Bool { engine.supportsMultipleImages }
    var isLoaded: Bool { engine.isLoaded }

    init(
        variant: Variant = .fiveHundredMillion4Bit,
        downloader: any MLXLMCommon.Downloader = HuggingFaceHubDownloader(),
        tokenizerLoader: any MLXLMCommon.TokenizerLoader = TransformersTokenizerLoader(),
        sampler: any SystemResourceSampling = LiveSystemResourceSampler()
    ) {
        self.engine = MLXVLMEngine(
            modelId: variant.modelId,
            supportsMultipleImages: false,
            downloader: downloader,
            tokenizerLoader: tokenizerLoader,
            sampler: sampler
        )
    }

    func loadModel(progressHandler: (@Sendable (Double) -> Void)?) async throws {
        try await engine.loadModel(progressHandler: progressHandler)
    }

    func generate(
        input: FormattedVQAInput,
        config: VLMGenerationConfig,
        onFirstToken: (@Sendable () -> Void)?,
        onTokenChunk: (@Sendable (String) -> Void)?
    ) async throws -> VLMGenerationResult {
        try await engine.generate(
            input: input,
            config: config,
            onFirstToken: onFirstToken,
            onTokenChunk: onTokenChunk
        )
    }

    func unloadAndPurgeCaches() async {
        await engine.unloadAndPurgeCaches()
    }
}
