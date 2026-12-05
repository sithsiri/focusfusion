import Foundation
import MLXLMCommon

/// Primary 4-bit FastVLM-0.5B / FastVLM-1.5B runner backed by MLX Swift (`MLXVLM`).
final class MLXFastVLMRunner: OnDeviceVLMRunner, @unchecked Sendable {
    enum Variant: Sendable {
        case halfBillion4Bit
        case onePointFiveBillion4Bit
        case custom(modelId: String)

        var modelId: String {
            switch self {
            case .halfBillion4Bit:
                return VLMModelPreset.fastVLM0_5B.huggingFaceId
            case .onePointFiveBillion4Bit:
                return VLMModelPreset.fastVLM1_5B.huggingFaceId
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
        variant: Variant = .halfBillion4Bit,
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
