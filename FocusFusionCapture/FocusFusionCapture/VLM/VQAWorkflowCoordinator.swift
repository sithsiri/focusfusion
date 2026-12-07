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

struct BatchVQAProgress: Sendable, Equatable {
    let completedScenes: Int
    let totalScenes: Int
    let currentSceneId: String?
    let currentSceneRunIndex: Int
    let currentSceneRunTotal: Int
    let currentTaskLabel: String?
    let completedRuns: Int
    let skippedRuns: Int
    let failedRuns: Int
    let isCancelling: Bool
}

struct BatchVQABundleOutcome: Identifiable, Sendable, Equatable {
    var id: String { sceneId }
    let sceneId: String
    let bundleURL: URL
    let autoGeneratedSoM: Bool
    let completedRuns: Int
    let skippedRuns: Int
    let failedRuns: Int
    let errorMessage: String?

    var succeeded: Bool { errorMessage == nil && failedRuns == 0 }
}

struct BatchVQASummary: Identifiable, Sendable {
    let id = UUID()
    let totalRequested: Int
    let outcomes: [BatchVQABundleOutcome]
    let wasCancelled: Bool
    let abortedForMemory: Bool

    var succeededCount: Int { outcomes.filter(\.succeeded).count }
    var failedCount: Int { outcomes.filter { !$0.succeeded }.count }
    var cancelledCount: Int { max(0, totalRequested - outcomes.count) }
    var totalRunsCompleted: Int { outcomes.reduce(0) { $0 + $1.completedRuns } }
    var totalRunsSkipped: Int { outcomes.reduce(0) { $0 + $1.skippedRuns } }
    var totalRunsFailed: Int { outcomes.reduce(0) { $0 + $1.failedRuns } }
}

enum CanonicalVQAQuestionSuite {
    /// Emits canonical Spatial Reasoning Benchmark prompts matching `python/focusfusion_vqa/suite_generator.py`.
    static func questions(for markers: [SoMMarker]) -> [String] {
        let sortedIds = markers.map(\.id).sorted()
        guard let firstId = sortedIds.first else { return [] }

        var result: [String] = [
            "Estimate the metric distance in meters from the camera to marker [\(firstId)]. Respond strictly with JSON: {\"answer\": <distance_meters>}."
        ]
        if sortedIds.count >= 2 {
            let secondId = sortedIds[1]
            result.append(
                "Which marker is closer to the camera, [\(firstId)] or [\(secondId)]? Respond strictly with JSON: {\"answer\": <marker_id_int>}."
            )
            result.append(
                "Estimate the absolute depth separation in meters between marker [\(firstId)] and marker [\(secondId)]. Respond strictly with JSON: {\"answer\": <gap_meters>}."
            )
        }
        if sortedIds.count >= 3 {
            let secondId = sortedIds[1]
            let thirdId = sortedIds[2]
            result.append(
                "Order markers [\(firstId)], [\(secondId)], and [\(thirdId)] from closest to farthest from the camera. Respond strictly with JSON: {\"answer\": [<closest_id>, <middle_id>, <farthest_id>]}."
            )
        }
        return result
    }
}

enum BatchVQAExecutor {
    static func isTaskAlreadyCompleted(
        existingRuns: [OnDeviceVLMRunRecord],
        modelId: String,
        condition: DepthCondition,
        depthSource: DepthSource,
        question: String,
        activeDffTimestampIso8601: String?
    ) -> Bool {
        existingRuns.contains { record in
            guard record.status == .completed else { return false }
            guard record.modelId == modelId,
                  record.condition == condition,
                  record.depthSource == depthSource,
                  record.question == question else {
                return false
            }
            if depthSource == .dff,
               let activeTs = activeDffTimestampIso8601,
               let recordTs = record.dffRunTimestampIso8601 {
                return recordTs == activeTs
            }
            return true
        }
    }

    static func runBatch(
        bundles: [SavedSceneBundle],
        preset: VLMModelPreset = .primary,
        pairs: [EvaluationConditionPair] = EvaluationConditionPair.allFive,
        generationConfig: VLMGenerationConfig = VLMGenerationConfig(maxTokens: 128, temperature: 0.0),
        resourceReleaser: any CaptureBufferReleasing,
        runnerFactory: @Sendable (String) -> any OnDeviceVLMRunner = { VLMRunnerFactory.makeRunner(forModelId: $0) },
        sampler: any SystemResourceSampling = LiveSystemResourceSampler(),
        isCancelled: @MainActor @Sendable () -> Bool,
        onProgress: @MainActor @Sendable (BatchVQAProgress) -> Void,
        onSceneFinished: (@MainActor @Sendable (BatchVQABundleOutcome) -> Void)? = nil
    ) async -> BatchVQASummary {
        guard !bundles.isEmpty else {
            return BatchVQASummary(totalRequested: 0, outcomes: [], wasCancelled: false, abortedForMemory: false)
        }

        let resolvedModelId = preset.huggingFaceId
        let requiredHeadroomMB = VLMModelPreset.minimumAvailableMemoryMB(forModelId: resolvedModelId)
        let coordinator = VLMResourceCoordinator(
            resourceReleaser: resourceReleaser,
            sampler: sampler,
            minimumAvailableMemoryMB: requiredHeadroomMB
        )

        var outcomes: [BatchVQABundleOutcome] = []
        outcomes.reserveCapacity(bundles.count)

        var totalCompletedRuns = 0
        var totalSkippedRuns = 0
        var totalFailedRuns = 0
        var abortedForMemory = false

        for (sceneIdx, bundle) in bundles.enumerated() {
            let cancelledNow = await MainActor.run { isCancelled() }
            if cancelledNow || Task.isCancelled || abortedForMemory {
                break
            }

            await MainActor.run {
                onProgress(
                    BatchVQAProgress(
                        completedScenes: sceneIdx,
                        totalScenes: bundles.count,
                        currentSceneId: bundle.id,
                        currentSceneRunIndex: 0,
                        currentSceneRunTotal: 0,
                        currentTaskLabel: "Preparing \(bundle.id)...",
                        completedRuns: totalCompletedRuns,
                        skippedRuns: totalSkippedRuns,
                        failedRuns: totalFailedRuns,
                        isCancelling: isCancelled()
                    )
                )
            }

            var sceneCompletedRuns = 0
            var sceneSkippedRuns = 0
            var sceneFailedRuns = 0
            var sceneError: String?
            var autoGeneratedSoM = false

            do {
                let bundleInput = try SceneBundleV1Reader.load(bundleURL: bundle.url)
                let (markers, didAutoGenerate) = try SoMAutoMarkerGenerator.loadOrCreateMarkers(for: bundleInput)
                autoGeneratedSoM = didAutoGenerate

                let dffTimestampIso8601 = DffRunMetadataStore.latestDffTimestamp(in: bundle.url).iso8601
                let existingRuns = (try? VLMRunLogStore.load(from: bundle.url)?.runs) ?? []

                let questions = CanonicalVQAQuestionSuite.questions(for: markers)
                var tasks: [(pair: EvaluationConditionPair, question: String)] = []
                tasks.reserveCapacity(pairs.count * questions.count)
                for question in questions {
                    for pair in pairs {
                        tasks.append((pair, question))
                    }
                }

                for (taskIdx, task) in tasks.enumerated() {
                    let taskCancelled = await MainActor.run { isCancelled() }
                    if taskCancelled || Task.isCancelled || abortedForMemory {
                        break
                    }

                    let runner = runnerFactory(resolvedModelId)
                    let activeModelId = runner.modelId

                    if isTaskAlreadyCompleted(
                        existingRuns: existingRuns,
                        modelId: activeModelId,
                        condition: task.pair.condition,
                        depthSource: task.pair.depthSource,
                        question: task.question,
                        activeDffTimestampIso8601: dffTimestampIso8601
                    ) {
                        sceneSkippedRuns += 1
                        totalSkippedRuns += 1
                        await MainActor.run {
                            onProgress(
                                BatchVQAProgress(
                                    completedScenes: sceneIdx,
                                    totalScenes: bundles.count,
                                    currentSceneId: bundle.id,
                                    currentSceneRunIndex: taskIdx + 1,
                                    currentSceneRunTotal: tasks.count,
                                    currentTaskLabel: "Skipped \(task.pair.label)",
                                    completedRuns: totalCompletedRuns,
                                    skippedRuns: totalSkippedRuns,
                                    failedRuns: totalFailedRuns,
                                    isCancelling: isCancelled()
                                )
                            )
                        }
                        continue
                    }

                    await MainActor.run {
                        onProgress(
                            BatchVQAProgress(
                                completedScenes: sceneIdx,
                                totalScenes: bundles.count,
                                currentSceneId: bundle.id,
                                currentSceneRunIndex: taskIdx + 1,
                                currentSceneRunTotal: tasks.count,
                                currentTaskLabel: task.pair.label,
                                completedRuns: totalCompletedRuns,
                                skippedRuns: totalSkippedRuns,
                                failedRuns: totalFailedRuns,
                                isCancelling: isCancelled()
                            )
                        )
                    }

                    do {
                        let formatted = try DepthPromptFormatter.format(
                            bundle: bundleInput,
                            markers: markers,
                            question: task.question,
                            condition: task.pair.condition,
                            depthSource: task.pair.depthSource,
                            supportsMultipleImages: runner.supportsMultipleImages,
                            preferLiveBundleDepths: true
                        )

                        let outcome = await coordinator.executeStagedRun(
                            runner: runner,
                            input: formatted,
                            config: generationConfig,
                            requiredHeadroomMB: requiredHeadroomMB
                        )

                        let record = OnDeviceVLMRunRecord.make(
                            sceneId: bundleInput.sceneId,
                            modelId: activeModelId,
                            input: formatted,
                            question: task.question,
                            outcome: outcome,
                            maxTokens: generationConfig.maxTokens,
                            dffRunTimestampIso8601: dffTimestampIso8601
                        )
                        _ = try VLMRunLogStore.append(record, to: bundle.url)

                        if outcome.status == .completed {
                            sceneCompletedRuns += 1
                            totalCompletedRuns += 1
                        } else {
                            sceneFailedRuns += 1
                            totalFailedRuns += 1
                            if sceneError == nil {
                                sceneError = outcome.errorMessage ?? "Run ended with status \(outcome.status.rawValue)"
                            }
                            if outcome.status == .abortedMemory {
                                abortedForMemory = true
                                break
                            }
                        }
                    } catch {
                        sceneFailedRuns += 1
                        totalFailedRuns += 1
                        if sceneError == nil {
                            sceneError = error.localizedDescription
                        }
                    }

                    await MainActor.run {
                        onProgress(
                            BatchVQAProgress(
                                completedScenes: sceneIdx,
                                totalScenes: bundles.count,
                                currentSceneId: bundle.id,
                                currentSceneRunIndex: taskIdx + 1,
                                currentSceneRunTotal: tasks.count,
                                currentTaskLabel: task.pair.label,
                                completedRuns: totalCompletedRuns,
                                skippedRuns: totalSkippedRuns,
                                failedRuns: totalFailedRuns,
                                isCancelling: isCancelled()
                            )
                        )
                    }
                }
            } catch {
                sceneFailedRuns += 1
                totalFailedRuns += 1
                sceneError = error.localizedDescription
            }

            let cancelledAfterScene = await MainActor.run { isCancelled() } || Task.isCancelled
            let outcome = BatchVQABundleOutcome(
                sceneId: bundle.id,
                bundleURL: bundle.url,
                autoGeneratedSoM: autoGeneratedSoM,
                completedRuns: sceneCompletedRuns,
                skippedRuns: sceneSkippedRuns,
                failedRuns: sceneFailedRuns,
                errorMessage: sceneError
            )
            outcomes.append(outcome)

            await MainActor.run {
                onSceneFinished?(outcome)
                onProgress(
                    BatchVQAProgress(
                        completedScenes: sceneIdx + 1,
                        totalScenes: bundles.count,
                        currentSceneId: nil,
                        currentSceneRunIndex: 0,
                        currentSceneRunTotal: 0,
                        currentTaskLabel: nil,
                        completedRuns: totalCompletedRuns,
                        skippedRuns: totalSkippedRuns,
                        failedRuns: totalFailedRuns,
                        isCancelling: cancelledAfterScene
                    )
                )
            }

            if cancelledAfterScene || abortedForMemory {
                break
            }
        }

        let finalCancelled = await MainActor.run { isCancelled() } || Task.isCancelled
        return BatchVQASummary(
            totalRequested: bundles.count,
            outcomes: outcomes,
            wasCancelled: finalCancelled,
            abortedForMemory: abortedForMemory
        )
    }
}
