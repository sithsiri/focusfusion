import Foundation

enum VLMRunnerFactory {
    static func makeRunner(for preset: VLMModelPreset = .primary) -> any OnDeviceVLMRunner {
        switch preset {
        case .fastVLM0_5B:
            return MLXFastVLMRunner(variant: .halfBillion4Bit)
        case .fastVLM1_5B:
            return MLXFastVLMRunner(variant: .onePointFiveBillion4Bit)
        case .smolVLM2_500M:
            return MLXSmolVLM2Runner(variant: .fiveHundredMillion4Bit)
        case .smolVLM2_2_2B:
            return MLXSmolVLM2Runner(variant: .twoPointTwoBillion4Bit)
        }
    }

    static func makeRunner(forModelId modelId: String) -> any OnDeviceVLMRunner {
        if let preset = VLMModelPreset.preset(forModelId: modelId) {
            return makeRunner(for: preset)
        }
        if modelId.lowercased().contains("smolvlm") {
            return MLXSmolVLM2Runner(variant: .custom(modelId: modelId))
        }
        return MLXFastVLMRunner(variant: .custom(modelId: modelId))
    }
}

@MainActor
final class VQAWorkflowCoordinator: ObservableObject {
    @Published var isRunning: Bool = false
    @Published var progressFraction: Double = 0.0
    @Published var statusText: String = "Idle"
    @Published var streamingResponse: String = ""
    @Published var activeConditionLabel: String?
    @Published var runRecords: [OnDeviceVLMRunRecord] = []
    @Published var lastError: String?

    private let bundleURL: URL
    private let resourceReleaser: any CaptureBufferReleasing
    private var activeTask: Task<Void, Never>?

    init(bundleURL: URL, resourceReleaser: any CaptureBufferReleasing) {
        self.bundleURL = bundleURL
        self.resourceReleaser = resourceReleaser
        refreshRunHistory()
    }

    func refreshRunHistory() {
        do {
            runRecords = (try VLMRunLogStore.load(from: bundleURL)?.runs ?? []).reversed()
        } catch {
            lastError = error.localizedDescription
        }
    }

    func cancel() {
        activeTask?.cancel()
        activeTask = nil
    }

    func rerun(
        record: OnDeviceVLMRunRecord,
        markers: [SoMMarker],
        runnerOverride: (any OnDeviceVLMRunner)? = nil,
        sampler: any SystemResourceSampling = LiveSystemResourceSampler()
    ) {
        let pair = EvaluationConditionPair(condition: record.condition, depthSource: record.depthSource)
        let preset = VLMModelPreset.preset(forModelId: record.modelId) ?? .primary
        let config = VLMGenerationConfig(
            maxTokens: record.maxTokens ?? 128,
            temperature: 0.0
        )
        run(
            pairs: [pair],
            preset: preset,
            question: record.question,
            markers: markers,
            generationConfig: config,
            modelIdOverride: record.modelId,
            parentRunId: record.runId,
            runnerOverride: runnerOverride,
            sampler: sampler
        )
    }

    func run(
        pairs: [EvaluationConditionPair],
        preset: VLMModelPreset,
        question: String,
        markers: [SoMMarker],
        generationConfig: VLMGenerationConfig = VLMGenerationConfig(),
        modelIdOverride: String? = nil,
        parentRunId: String? = nil,
        runnerOverride: (any OnDeviceVLMRunner)? = nil,
        sampler: any SystemResourceSampling = LiveSystemResourceSampler()
    ) {
        guard !isRunning else { return }
        lastError = nil
        isRunning = true
        progressFraction = 0.0
        streamingResponse = ""

        let resolvedModelId = modelIdOverride ?? preset.huggingFaceId
        let requiredHeadroomMB = VLMModelPreset.minimumAvailableMemoryMB(forModelId: resolvedModelId)

        activeTask = Task { [weak self] in
            guard let self else { return }
            defer {
                Task { @MainActor [weak self] in
                    self?.isRunning = false
                    self?.activeConditionLabel = nil
                    self?.activeTask = nil
                }
            }

            do {
                let bundleInput = try SceneBundleV1Reader.load(bundleURL: bundleURL)
                let dffTimestampIso8601 = DffRunMetadataStore.latestDffTimestamp(in: bundleURL).iso8601
                let coordinator = VLMResourceCoordinator(
                    resourceReleaser: resourceReleaser,
                    sampler: sampler,
                    minimumAvailableMemoryMB: requiredHeadroomMB
                )

                for (idx, pair) in pairs.enumerated() {
                    if Task.isCancelled { break }
                    activeConditionLabel = pair.label
                    streamingResponse = ""
                    statusText = "(\(idx + 1)/\(pairs.count)) Formatting \(pair.label)..."

                    let runner = runnerOverride ?? VLMRunnerFactory.makeRunner(forModelId: resolvedModelId)
                    let formatted = try DepthPromptFormatter.format(
                        bundle: bundleInput,
                        markers: markers,
                        question: question,
                        condition: pair.condition,
                        depthSource: pair.depthSource,
                        supportsMultipleImages: runner.supportsMultipleImages,
                        preferLiveBundleDepths: true
                    )

                    let modelDisplay = VLMModelPreset.preset(forModelId: resolvedModelId)?.displayName ?? resolvedModelId
                    statusText = "(\(idx + 1)/\(pairs.count)) Loading & running \(modelDisplay)..."
                    let outcome = await coordinator.executeStagedRun(
                        runner: runner,
                        input: formatted,
                        config: generationConfig,
                        requiredHeadroomMB: requiredHeadroomMB,
                        loadProgressHandler: { [weak self] fraction in
                            Task { @MainActor [weak self] in
                                self?.progressFraction = fraction
                            }
                        },
                        onFirstToken: { [weak self] in
                            Task { @MainActor [weak self] in
                                self?.statusText = "(\(idx + 1)/\(pairs.count)) Streaming \(pair.label)..."
                            }
                        },
                        onTokenChunk: { [weak self] chunk in
                            Task { @MainActor [weak self] in
                                self?.streamingResponse += chunk
                            }
                        }
                    )

                    let record = OnDeviceVLMRunRecord.make(
                        sceneId: bundleInput.sceneId,
                        modelId: runner.modelId,
                        input: formatted,
                        question: question,
                        outcome: outcome,
                        maxTokens: generationConfig.maxTokens,
                        parentRunId: parentRunId,
                        dffRunTimestampIso8601: dffTimestampIso8601
                    )
                    let updatedLog = try VLMRunLogStore.append(record, to: bundleURL)
                    runRecords = updatedLog.runs.reversed()

                    if outcome.status == .abortedMemory {
                        lastError = outcome.errorMessage
                        statusText = "Aborted (\(pair.label)): low memory"
                        break
                    } else if outcome.status != .completed, let err = outcome.errorMessage {
                        lastError = err
                    }
                }

                if lastError == nil {
                    statusText = "Completed \(pairs.count) run(s)"
                }
            } catch {
                lastError = error.localizedDescription
                statusText = "Failed: \(error.localizedDescription)"
            }
        }
    }
}
