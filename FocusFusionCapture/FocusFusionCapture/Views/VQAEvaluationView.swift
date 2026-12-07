import SwiftUI
import UIKit

struct VQAEvaluationView: View {
    @StateObject private var workflow: VQAWorkflowCoordinator
    @State private var selectedPreset: VLMModelPreset = .primary
    @State private var selectedConditionPair: EvaluationConditionPair = EvaluationConditionPair.allFive[0]
    @State private var questionText: String = "Which marked object is closer to the camera, [1] or [2], and roughly how far away is each in meters?"
    @State private var maxTokens: Int = 128
    @State private var previewImages: [UIImage] = []
    @State private var previewPrompt: String = ""
    @State private var previewError: String?
    @State private var sharingRunLogURL: URL?
    @State private var pinnedBaselineRunId: String?
    @State private var didNotifyDismiss = false
    @Environment(\.dismiss) private var dismiss

    let bundleURL: URL
    let sceneId: String
    let markers: [SoMMarker]
    let onDismissResumeCapture: (() -> Void)?

    private let quickQuestions = [
        "Which marked object is closer to the camera, [1] or [2], and roughly how far away is each in meters?",
        "Order the marked objects [1], [2], [3] from closest to farthest from the camera.",
        "Estimate the metric distance from the camera to [1] in meters.",
        "What is the approximate depth gap in meters between [1] and [2]?"
    ]

    init(
        bundleURL: URL,
        sceneId: String,
        markers: [SoMMarker],
        resourceReleaser: any CaptureBufferReleasing,
        onDismissResumeCapture: (() -> Void)? = nil
    ) {
        self.bundleURL = bundleURL
        self.sceneId = sceneId
        self.markers = markers
        self.onDismissResumeCapture = onDismissResumeCapture
        _workflow = StateObject(
            wrappedValue: VQAWorkflowCoordinator(
                bundleURL: bundleURL,
                resourceReleaser: resourceReleaser
            )
        )
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    Text("Scene: \(sceneId) | Markers: \(markers.count)")
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)

                    modelAndConditionCard

                    questionCard

                    executionControlsCard

                    if !previewImages.isEmpty || !previewPrompt.isEmpty || previewError != nil {
                        inputPreviewCard
                    }

                    if workflow.isRunning || !workflow.streamingResponse.isEmpty || workflow.lastError != nil {
                        liveRunCard
                    }

                    historyCard
                }
                .padding(16)
            }
            .navigationTitle("On-Device VLM VQA")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    if FileManager.default.fileExists(atPath: VLMRunLogStore.fileURL(in: bundleURL).path) {
                        Button {
                            sharingRunLogURL = VLMRunLogStore.fileURL(in: bundleURL)
                        } label: {
                            Label("Export Log", systemImage: "square.and.arrow.up")
                                .labelStyle(.titleAndIcon)
                        }
                    }
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") {
                        workflow.cancel()
                        notifyDismissIfNeeded()
                        dismiss()
                    }
                }
            }
            .onAppear {
                refreshFormattedPreview()
                workflow.refreshRunHistory()
            }
            .onDisappear {
                workflow.cancel()
                notifyDismissIfNeeded()
            }
            .onChange(of: selectedConditionPair) { _ in
                refreshFormattedPreview()
            }
            .onChange(of: questionText) { _ in
                refreshFormattedPreview()
            }
            .sheet(item: Binding(
                get: { sharingRunLogURL.map { IdentifiableURL(url: $0) } },
                set: { sharingRunLogURL = $0?.url }
            )) { item in
                ShareSheet(activityItems: [item.url])
            }
        }
    }

    private var modelAndConditionCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Model & Depth Condition")
                .font(.caption.weight(.semibold))

            LabeledContent("Model") {
                Picker("Model", selection: $selectedPreset) {
                    ForEach(VLMModelPreset.allCases) { preset in
                        Text(preset.displayName).tag(preset)
                    }
                }
                .pickerStyle(.menu)
            }
            .font(.subheadline)
            .disabled(workflow.isRunning)

            LabeledContent("Condition") {
                Picker("Single Condition", selection: $selectedConditionPair) {
                    ForEach(EvaluationConditionPair.allFive) { pair in
                        Text(pair.label).tag(pair)
                    }
                }
                .pickerStyle(.menu)
            }
            .font(.subheadline)
            .disabled(workflow.isRunning)

            Stepper(value: $maxTokens, in: 32...256, step: 32) {
                Text("Max Tokens: \(maxTokens)")
                    .font(.caption.monospaced())
            }
            .disabled(workflow.isRunning)
        }
        .padding(12)
        .background(.secondary.opacity(0.1), in: RoundedRectangle(cornerRadius: 10))
    }

    private var questionCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Spatial Question")
                    .font(.caption.weight(.semibold))
                Spacer()
                Menu("Presets") {
                    ForEach(quickQuestions, id: \.self) { q in
                        Button(q) {
                            questionText = q
                        }
                    }
                }
                .font(.caption)
            }

            TextEditor(text: $questionText)
                .font(.subheadline)
                .frame(minHeight: 70)
                .padding(6)
                .background(.background, in: RoundedRectangle(cornerRadius: 8))
                .overlay(
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(.secondary.opacity(0.25), lineWidth: 1)
                )
                .disabled(workflow.isRunning)
        }
        .padding(12)
        .background(.secondary.opacity(0.1), in: RoundedRectangle(cornerRadius: 10))
    }

    private var executionControlsCard: some View {
        VStack(spacing: 10) {
            HStack(spacing: 10) {
                Button {
                    workflow.run(
                        pairs: [selectedConditionPair],
                        preset: selectedPreset,
                        question: questionText,
                        markers: markers,
                        generationConfig: VLMGenerationConfig(maxTokens: maxTokens, temperature: 0.0)
                    )
                } label: {
                    Label("Run Selected", systemImage: "play.fill")
                        .lineLimit(1)
                        .minimumScaleFactor(0.85)
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .disabled(workflow.isRunning)

                Button {
                    workflow.run(
                        pairs: EvaluationConditionPair.allFive,
                        preset: selectedPreset,
                        question: questionText,
                        markers: markers,
                        generationConfig: VLMGenerationConfig(maxTokens: maxTokens, temperature: 0.0)
                    )
                } label: {
                    Label("Run All 5", systemImage: "list.bullet.rectangle")
                        .lineLimit(1)
                        .minimumScaleFactor(0.85)
                        .frame(maxWidth: .infinity)
                }
                .accessibilityLabel("Run All 5 Conditions")
                .buttonStyle(.borderedProminent)
                .disabled(workflow.isRunning)
            }

            if workflow.isRunning {
                Button("Cancel Run", role: .destructive) {
                    workflow.cancel()
                }
                .font(.caption)
            }
        }
    }

    private var inputPreviewCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Formatted Input Preview (\(selectedConditionPair.label))")
                .font(.caption.weight(.semibold))

            if let previewError {
                Text(previewError)
                    .font(.caption)
                    .foregroundStyle(.orange)
            } else {
                ForEach(Array(previewImages.enumerated()), id: \.offset) { _, img in
                    Image(uiImage: img)
                        .resizable()
                        .imageActions(for: img)
                        .aspectRatio(contentMode: .fit)
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                }
                Text(previewPrompt)
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .background(.secondary.opacity(0.1), in: RoundedRectangle(cornerRadius: 10))
    }

    private var liveRunCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(workflow.statusText)
                    .font(.caption.weight(.semibold))
                Spacer()
                if workflow.isRunning {
                    ProgressView()
                        .controlSize(.small)
                }
            }
            if workflow.isRunning && workflow.progressFraction > 0 && workflow.progressFraction < 1 {
                ProgressView(value: workflow.progressFraction)
            }
            if let err = workflow.lastError {
                Text(err)
                    .font(.caption)
                    .foregroundStyle(.red)
            }
            if !workflow.streamingResponse.isEmpty {
                Text(workflow.streamingResponse)
                    .font(.subheadline.monospaced())
                    .padding(8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(.background, in: RoundedRectangle(cornerRadius: 8))
            }
        }
        .padding(12)
        .background(.secondary.opacity(0.1), in: RoundedRectangle(cornerRadius: 10))
    }

    private var historyCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Saved Runs in ondevice_vlm_runs.json (\(workflow.runRecords.count))")
                    .font(.caption.weight(.semibold))
                Spacer()
                if pinnedBaselineRunId != nil {
                    Button("Clear Baseline") {
                        pinnedBaselineRunId = nil
                    }
                    .font(.caption2)
                }
            }

            if workflow.runRecords.isEmpty {
                Text("No on-device VLM runs logged for this Scene Bundle yet.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                ForEach(Array(workflow.runRecords.enumerated()), id: \.element.id) { idx, rec in
                    let comparisonBaseline = resolveComparisonBaseline(for: rec, at: idx)
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("\(rec.condition.rawValue) / \(rec.depthSource.rawValue)")
                                .font(.caption.monospaced().weight(.bold))
                            Spacer()
                            if let parentId = rec.parentRunId {
                                Text("rerun:\(String(parentId.prefix(6)))")
                                    .font(.caption2.monospaced())
                                    .padding(.horizontal, 5)
                                    .padding(.vertical, 2)
                                    .background(.blue.opacity(0.15), in: Capsule())
                                    .foregroundStyle(.blue)
                            }
                            Text(rec.status.rawValue)
                                .font(.caption2.monospaced())
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(statusTint(rec.status).opacity(0.2), in: Capsule())
                                .foregroundStyle(statusTint(rec.status))
                        }

                        Text(rec.modelId)
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)

                        if let dffTs = rec.dffRunTimestampIso8601 {
                            Text("DfF: \(dffTs)")
                                .font(.caption.monospaced())
                                .foregroundStyle(.secondary)
                        }

                        if let summary = rec.metricSummary, !summary.isEmpty {
                            Text("Metrics: \(summary)")
                                .font(.caption.monospaced())
                                .foregroundStyle(.teal)
                        }

                        Text(
                            String(
                                format: "TTFT: %@ | Decode: %@ | Total: %.0fms",
                                rec.ttftMs.map { String(format: "%.0fms", $0) } ?? "n/a",
                                rec.decodeTokPerSec.map { String(format: "%.1f tok/s", $0) } ?? "n/a",
                                rec.totalLatencyMs
                            )
                        )
                        .font(.caption.monospaced())

                        Text(
                            String(
                                format: "RAM peak: %.0fMB | Min avail: %.0fMB | Thermal: %@→%@→%@",
                                rec.peakPhysFootprintMB,
                                rec.minAvailableMemoryMB,
                                rec.thermalStateStart.rawValue,
                                rec.thermalStatePeak.rawValue,
                                rec.thermalStateEnd.rawValue
                            )
                        )
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)

                        if let baseline = comparisonBaseline {
                            comparisonSummaryView(current: rec, baseline: baseline)
                        }

                        if !rec.responseText.isEmpty {
                            Text(rec.responseText)
                                .font(.caption)
                                .padding(.top, 2)
                        }
                        if let err = rec.errorMessage {
                            Text(err)
                                .font(.caption2)
                                .foregroundStyle(.red)
                        }

                        HStack(spacing: 8) {
                            Button {
                                applyConfig(from: rec)
                                workflow.rerun(record: rec, markers: markers)
                            } label: {
                                Label("Rerun", systemImage: "arrow.clockwise")
                                    .font(.caption.weight(.semibold))
                                    .lineLimit(1)
                            }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.small)
                            .fixedSize(horizontal: true, vertical: false)
                            .disabled(workflow.isRunning)

                            Button("Load Config") {
                                applyConfig(from: rec)
                            }
                            .font(.caption)
                            .lineLimit(1)
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .fixedSize(horizontal: true, vertical: false)
                            .disabled(workflow.isRunning)

                            Button(pinnedBaselineRunId == rec.runId ? "Baseline ✓" : "Compare") {
                                pinnedBaselineRunId = (pinnedBaselineRunId == rec.runId) ? nil : rec.runId
                            }
                            .font(.caption)
                            .lineLimit(1)
                            .buttonStyle(.bordered)
                            .tint(pinnedBaselineRunId == rec.runId ? .orange : .secondary)
                            .controlSize(.small)
                            .fixedSize(horizontal: true, vertical: false)
                        }
                        .padding(.top, 2)
                    }
                    .padding(10)
                    .background(.background, in: RoundedRectangle(cornerRadius: 8))
                    .overlay(
                        RoundedRectangle(cornerRadius: 8)
                            .stroke(
                                pinnedBaselineRunId == rec.runId ? Color.orange.opacity(0.6) : Color.clear,
                                lineWidth: 1.5
                            )
                    )
                }
            }
        }
        .padding(12)
        .background(.secondary.opacity(0.1), in: RoundedRectangle(cornerRadius: 10))
    }

    private func applyConfig(from rec: OnDeviceVLMRunRecord) {
        if let preset = VLMModelPreset.preset(forModelId: rec.modelId) {
            selectedPreset = preset
        }
        selectedConditionPair = EvaluationConditionPair(
            condition: rec.condition,
            depthSource: rec.depthSource
        )
        questionText = rec.question
        if let maxTok = rec.maxTokens, (32...256).contains(maxTok) {
            maxTokens = maxTok
        }
    }

    private func resolveComparisonBaseline(for rec: OnDeviceVLMRunRecord, at index: Int) -> OnDeviceVLMRunRecord? {
        if let pinnedId = pinnedBaselineRunId {
            guard pinnedId != rec.runId else { return nil }
            return workflow.runRecords.first { $0.runId == pinnedId }
        }
        if let parentId = rec.parentRunId,
           let parent = workflow.runRecords.first(where: { $0.runId == parentId }) {
            return parent
        }
        // `runRecords` is newest-first; find the next older run for the same condition & depth source.
        if index + 1 < workflow.runRecords.count {
            return workflow.runRecords[(index + 1)...].first {
                $0.condition == rec.condition && $0.depthSource == rec.depthSource
            }
        }
        return nil
    }

    @ViewBuilder
    private func comparisonSummaryView(current: OnDeviceVLMRunRecord, baseline: OnDeviceVLMRunRecord) -> some View {
        let label = (current.parentRunId == baseline.runId)
            ? "vs parent (\(String(baseline.runId.prefix(6))))"
            : "vs \(String(baseline.runId.prefix(6)))"
        let ttftDelta: String? = {
            guard let a = current.ttftMs, let b = baseline.ttftMs else { return nil }
            return String(format: "TTFT %+.0fms", a - b)
        }()
        let tokDelta: String? = {
            guard let a = current.decodeTokPerSec, let b = baseline.decodeTokPerSec else { return nil }
            return String(format: "%+.1f tok/s", a - b)
        }()
        let latDelta = String(format: "Lat %+.0fms", current.totalLatencyMs - baseline.totalLatencyMs)
        let ramDelta = String(format: "RAM %+.0fMB", current.peakPhysFootprintMB - baseline.peakPhysFootprintMB)
        let deltas = [ttftDelta, tokDelta, latDelta, ramDelta].compactMap { $0 }.joined(separator: " | ")
        let metricsChanged = current.metricSummary != baseline.metricSummary
        let responseChanged = current.responseText.trimmingCharacters(in: .whitespacesAndNewlines)
            != baseline.responseText.trimmingCharacters(in: .whitespacesAndNewlines)

        VStack(alignment: .leading, spacing: 3) {
            Text("Diff \(label): \(deltas)")
                .font(.caption2.monospaced())
                .foregroundStyle(.indigo)
            HStack(spacing: 8) {
                Text(responseChanged ? "Response changed" : "Response identical")
                    .font(.caption2)
                    .foregroundStyle(responseChanged ? .orange : .green)
                if metricsChanged {
                    Text("Metrics updated (was: \(baseline.metricSummary ?? "none"))")
                        .font(.caption2.monospaced())
                        .foregroundStyle(.teal)
                }
            }
            if responseChanged && !baseline.responseText.isEmpty {
                Text("Prior: \(baseline.responseText)")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            }
        }
        .padding(6)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.indigo.opacity(0.08), in: RoundedRectangle(cornerRadius: 6))
    }

    private func notifyDismissIfNeeded() {
        guard !didNotifyDismiss else { return }
        didNotifyDismiss = true
        onDismissResumeCapture?()
    }

    private func statusTint(_ status: VLMRunStatus) -> Color {
        switch status {
        case .completed: return .green
        case .abortedMemory: return .orange
        case .failed: return .red
        case .cancelled: return .gray
        }
    }

    private func refreshFormattedPreview() {
        previewError = nil
        do {
            let input = try SceneBundleV1Reader.load(bundleURL: bundleURL)
            let formatted = try DepthPromptFormatter.format(
                bundle: input,
                markers: markers,
                question: questionText,
                condition: selectedConditionPair.condition,
                depthSource: selectedConditionPair.depthSource,
                supportsMultipleImages: false,
                maxLongEdge: 640,
                preferLiveBundleDepths: true
            )
            previewImages = formatted.images.map { UIImage(cgImage: $0) }
            previewPrompt = formatted.promptText
        } catch {
            previewImages = []
            previewPrompt = ""
            previewError = error.localizedDescription
        }
    }
}

private struct IdentifiableURL: Identifiable {
    let id = UUID()
    let url: URL
}
