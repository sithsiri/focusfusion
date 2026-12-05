import CoreFoundation
import CoreImage
import Foundation
import HuggingFace
import MLX
import MLXLMCommon
import MLXVLM
import Tokenizers
import UIKit

enum HubDownloaderError: LocalizedError {
    case invalidRepositoryID(String)
    case invalidFastVLMConfiguration(String)

    var errorDescription: String? {
        switch self {
        case .invalidRepositoryID(let id):
            return "Invalid Hugging Face repository ID: '\(id)'."
        case .invalidFastVLMConfiguration(let detail):
            return "Invalid FastVLM checkpoint configuration: \(detail)"
        }
    }
}

struct HuggingFaceHubDownloader: MLXLMCommon.Downloader {
    private let client: HubClient

    init(client: HubClient = HubClient()) {
        self.client = client
    }

    func download(
        id: String,
        revision: String?,
        matching patterns: [String],
        useLatest: Bool,
        progressHandler: @Sendable @escaping (Progress) -> Void
    ) async throws -> URL {
        guard let repoID = HuggingFace.Repo.ID(rawValue: id) else {
            throw HubDownloaderError.invalidRepositoryID(id)
        }
        let resolvedRevision = revision ?? "main"
        let snapshot = try await client.downloadSnapshot(
            of: repoID,
            revision: resolvedRevision,
            matching: patterns,
            localFilesOnly: false,
            progressHandler: { @MainActor progress in
                progressHandler(progress)
            }
        )
        try FastVLMConfigurationNormalizer.normalizeIfNeeded(in: snapshot, modelID: id)
        return snapshot
    }
}

private enum FastVLMConfigurationNormalizer {
    private static let defaultVisionConfiguration: [String: Any] = [
        "cls_ratio": 2.0,
        "down_patch_size": 7,
        "down_stride": 2,
        "downsamples": [true, true, true, true, true],
        "embed_dims": [96, 192, 384, 768, 1536],
        "hidden_size": 1024,
        "image_size": 1024,
        "intermediate_size": 3072,
        "layer_scale_init_value": 1.0e-5,
        "layers": [2, 12, 24, 4, 2],
        "mlp_ratios": [4, 4, 4, 4, 4],
        "num_classes": 1000,
        "patch_size": 64,
        "pos_embs_shapes": [NSNull(), NSNull(), NSNull(), [7, 7], [7, 7]],
        "projection_dim": 768,
        "repmixer_kernel_size": 3,
        "token_mixers": ["repmixer", "repmixer", "repmixer", "attention", "attention"]
    ]

    static func normalizeIfNeeded(in snapshot: URL, modelID: String) throws {
        guard modelID.localizedCaseInsensitiveContains("fastvlm") else { return }

        let configURL = snapshot.appendingPathComponent("config.json")
        guard FileManager.default.fileExists(atPath: configURL.path) else { return }

        let data = try Data(contentsOf: configURL)
        guard var config = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              config["model_type"] as? String == "llava_qwen2" else {
            throw HubDownloaderError.invalidFastVLMConfiguration("config.json has no llava_qwen2 model_type.")
        }

        var vision = config["vision_config"] as? [String: Any] ?? [:]
        for (key, value) in defaultVisionConfiguration where vision[key] == nil {
            vision[key] = value
        }

        guard let downSamples = vision["downsamples"] as? [Any] else {
            throw HubDownloaderError.invalidFastVLMConfiguration("vision_config.downsamples must be an array.")
        }
        vision["downsamples"] = try downSamples.map { value -> Bool in
            guard let number = value as? NSNumber else {
                throw HubDownloaderError.invalidFastVLMConfiguration(
                    "vision_config.downsamples contains a non-numeric value."
                )
            }
            if CFGetTypeID(number) == CFBooleanGetTypeID() {
                return number.boolValue
            }
            guard number.doubleValue == 0 || number.doubleValue == 1 else {
                throw HubDownloaderError.invalidFastVLMConfiguration(
                    "vision_config.downsamples values must be boolean or 0/1."
                )
            }
            return number.boolValue
        }
        if let value = config["tie_word_embeddings"] as? NSNumber,
           CFGetTypeID(value) != CFBooleanGetTypeID() {
            guard value.doubleValue == 0 || value.doubleValue == 1 else {
                throw HubDownloaderError.invalidFastVLMConfiguration(
                    "tie_word_embeddings must be boolean or 0/1."
                )
            }
            config["tie_word_embeddings"] = value.boolValue
        }
        config["vision_config"] = vision

        let normalized = try JSONSerialization.data(
            withJSONObject: config,
            options: [.prettyPrinted, .sortedKeys]
        )
        try normalized.write(to: configURL, options: .atomic)
    }
}

struct AdaptedHuggingFaceTokenizer: MLXLMCommon.Tokenizer, @unchecked Sendable {
    private let upstream: any Tokenizers.Tokenizer

    init(_ upstream: any Tokenizers.Tokenizer) {
        self.upstream = upstream
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        upstream.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        upstream.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? {
        upstream.convertTokenToId(token)
    }

    func convertIdToToken(_ id: Int) -> String? {
        upstream.convertIdToToken(id)
    }

    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        do {
            return try upstream.applyChatTemplate(
                messages: messages,
                tools: tools,
                additionalContext: additionalContext
            )
        } catch Tokenizers.TokenizerError.missingChatTemplate {
            throw MLXLMCommon.TokenizerError.missingChatTemplate
        }
    }
}

struct TransformersTokenizerLoader: MLXLMCommon.TokenizerLoader {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        let upstream = try await Tokenizers.AutoTokenizer.from(modelFolder: directory)
        return AdaptedHuggingFaceTokenizer(upstream)
    }
}

/// Ensures FastVLM checkpoints that declare generic `LlavaProcessor` still use `FastVLMProcessor`.
private struct FastVLMProcessorLoadingResolver: VLMProcessorLoadingResolver {
    func processorType(
        for context: VLMProcessorLoadingContext,
        declaredProcessorType: String?
    ) throws -> String? {
        if context.modelType == "fastvlm" || context.modelType == "llava_qwen2" {
            return "FastVLMProcessor"
        }
        return nil
    }
}

private enum MLXVLMGlobalSetup {
    static let configureOnce: Void = {
        // Keep MLX buffer reuse cache bounded so memory returns quickly on 6 GB iPhone 13 Pro.
        MLX.Memory.cacheLimit = 20 * 1024 * 1024
        VLMProcessorLoadingRegistry.shared.register(FastVLMProcessorLoadingResolver())
    }()
}

final class MemoryPressureFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var triggered = false

    var isTriggered: Bool {
        lock.lock()
        defer { lock.unlock() }
        return triggered
    }

    func trigger() {
        lock.lock()
        triggered = true
        lock.unlock()
    }

    func reset() {
        lock.lock()
        triggered = false
        lock.unlock()
    }
}

/// Shared MLX-Swift VLM runner backend used by FastVLM and SmolVLM2 runners.
final class MLXVLMEngine: @unchecked Sendable {
    let modelId: String
    let supportsMultipleImages: Bool
    private let extraEOSTokens: Set<String>
    private let downloader: any MLXLMCommon.Downloader
    private let tokenizerLoader: any MLXLMCommon.TokenizerLoader
    private let sampler: any SystemResourceSampling

    private let stateLock = NSLock()
    private var container: ModelContainer?
    private let memoryPressureFlag = MemoryPressureFlag()
    private var memoryWarningObserver: NSObjectProtocol?
    private var memoryPressureSource: DispatchSourceMemoryPressure?

    init(
        modelId: String,
        supportsMultipleImages: Bool = false,
        extraEOSTokens: Set<String> = [],
        downloader: any MLXLMCommon.Downloader = HuggingFaceHubDownloader(),
        tokenizerLoader: any MLXLMCommon.TokenizerLoader = TransformersTokenizerLoader(),
        sampler: any SystemResourceSampling = LiveSystemResourceSampler()
    ) {
        self.modelId = modelId
        self.supportsMultipleImages = supportsMultipleImages
        self.extraEOSTokens = extraEOSTokens
        self.downloader = downloader
        self.tokenizerLoader = tokenizerLoader
        self.sampler = sampler
    }

    deinit {
        stopMemoryPressureListeners()
    }

    var isLoaded: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return container != nil
    }

    func loadModel(progressHandler: (@Sendable (Double) -> Void)? = nil) async throws {
        if isLoaded { return }
        _ = MLXVLMGlobalSetup.configureOnce

        memoryPressureFlag.reset()
        startMemoryPressureListeners()

        let configuration = ModelConfiguration(
            id: modelId,
            extraEOSTokens: extraEOSTokens
        )

        let progress = LoadProgressHandlers(
            download: { prog in
                progressHandler?(prog.fractionCompleted * 0.8)
            },
            weights: { prog in
                progressHandler?(0.8 + prog.fractionCompleted * 0.2)
            }
        )

        do {
            let loaded = try await VLMModelFactory.shared.loadContainer(
                from: downloader,
                using: tokenizerLoader,
                configuration: configuration,
                useLatest: false,
                progress: progress
            )

            if memoryPressureFlag.isTriggered {
                MLX.Memory.clearCache()
                throw VLMExecutionError.memoryPressureAborted
            }

            stateLock.lock()
            self.container = loaded
            stateLock.unlock()
            progressHandler?(1.0)
        } catch {
            await unloadAndPurgeCaches()
            throw error
        }
    }

    func generate(
        input: FormattedVQAInput,
        config: VLMGenerationConfig,
        onFirstToken: (@Sendable () -> Void)?,
        onTokenChunk: (@Sendable (String) -> Void)?
    ) async throws -> VLMGenerationResult {
        stateLock.lock()
        let activeContainer = container
        stateLock.unlock()

        guard let activeContainer else {
            throw VLMExecutionError.modelNotLoaded
        }
        guard !input.images.isEmpty else {
            throw VLMExecutionError.invalidInput("At least one image is required.")
        }
        if !supportsMultipleImages && input.images.count > 1 {
            throw VLMExecutionError.invalidInput(
                "Model '\(modelId)' supports a single image; supply a side-by-side composite for visual_colormap."
            )
        }

        if memoryPressureFlag.isTriggered {
            await unloadAndPurgeCaches()
            throw VLMExecutionError.memoryPressureAborted
        }

        let monitor = HardwareTelemetryMonitor(sampler: sampler)
        let userImages = input.images.map { UserInput.Image.ciImage(CIImage(cgImage: $0)) }
        let userInput = UserInput(prompt: input.promptText, images: userImages)

        let genParameters = GenerateParameters(
            maxTokens: config.maxTokens,
            temperature: config.temperature,
            topP: config.topP,
            repetitionPenalty: config.repetitionPenalty
        )

        var collectedText = ""
        var completionInfo: GenerateCompletionInfo?
        var sawFirstChunk = false

        let flag = memoryPressureFlag
        try await activeContainer.perform { context in
            let prepared = try await context.processor.prepare(input: userInput)
            let stream = try MLXLMCommon.generate(
                input: prepared,
                parameters: genParameters,
                context: context
            )

            for await generation in stream {
                if Task.isCancelled {
                    throw CancellationError()
                }
                if flag.isTriggered {
                    throw VLMExecutionError.memoryPressureAborted
                }

                switch generation {
                case .chunk(let chunk):
                    if !sawFirstChunk {
                        sawFirstChunk = true
                        onFirstToken?()
                    }
                    monitor.recordEmittedToken(count: 1)
                    collectedText += chunk
                    onTokenChunk?(chunk)
                case .info(let info):
                    completionInfo = info
                case .reasoning, .toolCall, .rejectedToolCall, .steering:
                    break
                }
            }
        }

        if memoryPressureFlag.isTriggered {
            await unloadAndPurgeCaches()
            throw VLMExecutionError.memoryPressureAborted
        }

        let tokenCount = completionInfo?.generationTokenCount ?? (sawFirstChunk ? max(1, collectedText.split(separator: " ").count) : 0)
        let snapshot = monitor.finish(
            promptTokens: completionInfo?.promptTokenCount,
            overrideGeneratedTokens: tokenCount
        )

        return VLMGenerationResult(
            text: collectedText.trimmingCharacters(in: .whitespacesAndNewlines),
            promptTokens: snapshot.promptTokens,
            generatedTokens: snapshot.generatedTokens,
            ttftMs: snapshot.ttftMs,
            decodeTokPerSec: snapshot.decodeTokPerSec,
            totalLatencyMs: snapshot.totalLatencyMs,
            peakPhysFootprintMB: snapshot.peakPhysFootprintMB,
            minAvailableMemoryMB: snapshot.minAvailableMemoryMB,
            endPhysFootprintMB: snapshot.endPhysFootprintMB,
            endAvailableMemoryMB: snapshot.endAvailableMemoryMB,
            thermalStateStart: snapshot.thermalStateStart,
            thermalStatePeak: snapshot.thermalStatePeak,
            thermalStateEnd: snapshot.thermalStateEnd
        )
    }

    func unloadAndPurgeCaches() async {
        stopMemoryPressureListeners()
        // Release container outside the lock so ModelContext/weights deallocate before clearing MLX's buffer cache.
        var releasedContainer: ModelContainer?
        stateLock.lock()
        releasedContainer = container
        container = nil
        stateLock.unlock()
        _ = releasedContainer
        releasedContainer = nil
        MLX.Memory.clearCache()
    }

    private func startMemoryPressureListeners() {
        stopMemoryPressureListeners()
        let flag = memoryPressureFlag

        let observer = NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: nil
        ) { _ in
            flag.trigger()
            MLX.Memory.clearCache()
        }
        memoryWarningObserver = observer

        let source = DispatchSource.makeMemoryPressureSource(
            eventMask: [.warning, .critical],
            queue: DispatchQueue.global(qos: .userInitiated)
        )
        source.setEventHandler {
            flag.trigger()
            MLX.Memory.clearCache()
        }
        source.resume()
        memoryPressureSource = source
    }

    private func stopMemoryPressureListeners() {
        if let observer = memoryWarningObserver {
            NotificationCenter.default.removeObserver(observer)
            memoryWarningObserver = nil
        }
        if let source = memoryPressureSource {
            source.cancel()
            memoryPressureSource = nil
        }
    }
}
