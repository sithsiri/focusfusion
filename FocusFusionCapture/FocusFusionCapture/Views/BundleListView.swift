import SwiftUI
import UIKit

struct ImageActionsModifier: ViewModifier {
    let image: UIImage
    @State private var isSharing = false

    func body(content: Content) -> some View {
        content.contextMenu {
            Button {
                UIPasteboard.general.image = image
            } label: {
                Label("Copy Image", systemImage: "doc.on.doc")
            }
            Button {
                isSharing = true
            } label: {
                Label("Share Image", systemImage: "square.and.arrow.up")
            }
            Button {
                UIImageWriteToSavedPhotosAlbum(image, nil, nil, nil)
            } label: {
                Label("Save to Photos", systemImage: "square.and.arrow.down")
            }
        }
        .sheet(isPresented: $isSharing) {
            ShareSheet(activityItems: [image])
        }
    }
}

extension View {
    func imageActions(for image: UIImage) -> some View {
        modifier(ImageActionsModifier(image: image))
    }
}

struct ShareSheet: UIViewControllerRepresentable {
    let activityItems: [Any]

    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: activityItems, applicationActivities: nil)
    }

    func updateUIViewController(_ uiViewController: UIActivityViewController, context: Context) {}
}

private struct BundlePipelineStatus: Equatable {
    let hasDffDepth: Bool
    let dffRunMeta: DffRunMetadata?
    let lidarCoverage: LidarCoverageDiagnostics?
    let somMarkerCount: Int?
    let vlmRunCount: Int
}

private struct DepthPreviewSheetItem: Identifiable {
    var id: String { bundle.id }
    let bundle: SavedSceneBundle
    let package: DepthPreviewPackage
}

private struct DirectVQASheetItem: Identifiable {
    var id: String { bundle.id }
    let bundle: SavedSceneBundle
    let sceneId: String
    let markers: [SoMMarker]
}

struct BundleListView: View {
    let bundles: [SavedSceneBundle]
    @ObservedObject var coordinator: CameraSessionCoordinator
    let resourceReleaser: any CaptureBufferReleasing
    let onRefresh: () -> Void
    let onComputeDepth: (SavedSceneBundle, Bool) async throws -> DepthPreviewPackage
    let onResumeCapture: (() -> Void)?

    @Environment(\.dismiss) private var dismiss
    @State private var sharingBundle: SavedSceneBundle?
    @State private var activeDepthItem: DepthPreviewSheetItem?
    @State private var activeSoMBundle: SavedSceneBundle?
    @State private var activeDirectVQA: DirectVQASheetItem?
    @State private var showCalibrationSheet = false
    @State private var loadingBundleId: String?
    @State private var rerunningBundleId: String?
    @State private var errorMessage: String?
    @State private var isSelectingForBatch = false
    @State private var selectedBundleIds: Set<String> = []
    @State private var batchSummaryToShow: BatchDffSummary?
    @State private var statusesByBundleId: [String: BundlePipelineStatus] = [:]

    private var isAnyOperationBusy: Bool {
        loadingBundleId != nil || rerunningBundleId != nil || coordinator.phase.isBusy || coordinator.isBatchDffRunning
    }

    var body: some View {
        NavigationStack {
            List {
                if let progress = coordinator.batchDffProgress {
                    batchProgressSection(progress)
                }

                if let errorMessage {
                    Text(errorMessage)
                        .font(.caption)
                        .foregroundStyle(.red)
                }

                if bundles.isEmpty {
                    Text("No saved scene_* bundles in Documents yet.")
                        .foregroundStyle(.secondary)
                } else {
                    if isSelectingForBatch {
                        batchSelectionToolbarSection
                    }
                    ForEach(bundles) { bundle in
                        bundleRow(bundle)
                    }
                }
            }
            .navigationTitle("Scene Bundles")
            .toolbar {
                ToolbarItemGroup(placement: .topBarLeading) {
                    Button("Refresh") {
                        onRefresh()
                        refreshStatuses()
                    }
                    .disabled(coordinator.isBatchDffRunning)

                    if !bundles.isEmpty {
                        Button(isSelectingForBatch ? "Cancel Select" : "Select") {
                            isSelectingForBatch.toggle()
                            if !isSelectingForBatch {
                                selectedBundleIds.removeAll()
                            }
                        }
                        .disabled(coordinator.isBatchDffRunning)
                    }
                }
                ToolbarItemGroup(placement: .topBarTrailing) {
                    if !bundles.isEmpty && !isSelectingForBatch {
                        Button("Rerun All") {
                            startBatchRerun(for: bundles)
                        }
                        .disabled(isAnyOperationBusy)
                    }

                    Button {
                        showCalibrationSheet = true
                    } label: {
                        Label("Calibrate", systemImage: "scope")
                    }
                    .disabled(isAnyOperationBusy)

                    Button("Done") {
                        dismiss()
                    }
                }
            }
            .onAppear {
                refreshStatuses()
            }
            .onChange(of: bundles) { _, _ in
                refreshStatuses()
            }
            .sheet(isPresented: $showCalibrationSheet) {
                FocusCalibrationView(coordinator: coordinator)
            }
            .sheet(item: $sharingBundle) { bundle in
                ShareSheet(activityItems: [bundle.url])
            }
            .sheet(item: $activeDepthItem) { item in
                DepthComparisonView(
                    package: item.package,
                    bundleURL: item.bundle.url,
                    isBusy: coordinator.phase.isBusy || coordinator.isBatchDffRunning,
                    onRerunDff: {
                        let pkg = try await onComputeDepth(item.bundle, true)
                        refreshStatuses()
                        return pkg
                    },
                    onOpenVQA: {
                        openVQA(for: item.bundle)
                    }
                )
            }
            .sheet(item: $activeSoMBundle, onDismiss: {
                refreshStatuses()
            }) { bundle in
                SoMAnnotationView(
                    bundleURL: bundle.url,
                    resourceReleaser: resourceReleaser,
                    onDismissResumeCapture: onResumeCapture
                )
            }
            .sheet(item: $activeDirectVQA, onDismiss: {
                refreshStatuses()
            }) { item in
                VQAEvaluationView(
                    bundleURL: item.bundle.url,
                    sceneId: item.sceneId,
                    markers: item.markers,
                    resourceReleaser: resourceReleaser,
                    onDismissResumeCapture: onResumeCapture
                )
            }
            .sheet(item: $batchSummaryToShow) { summary in
                BatchDffSummarySheet(summary: summary)
            }
        }
    }

    private func batchProgressSection(_ progress: BatchDffProgress) -> some View {
        Section {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text(progress.isCancelling ? "Cancelling batch DfF..." : "Batch DfF Rerun (\(progress.completed)/\(progress.total))")
                        .font(.caption.weight(.semibold))
                    Spacer()
                    Button("Cancel", role: .destructive) {
                        coordinator.cancelBatchDff()
                    }
                    .font(.caption)
                    .disabled(progress.isCancelling)
                }
                ProgressView(value: Double(progress.completed), total: Double(max(progress.total, 1)))
                if let activeId = progress.currentSceneId {
                    Text("Processing: \(activeId)")
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                }
            }
            .padding(.vertical, 4)
        }
    }

    private var batchSelectionToolbarSection: some View {
        Section {
            HStack(spacing: 12) {
                Button(selectedBundleIds.count == bundles.count ? "Deselect All" : "Select All") {
                    if selectedBundleIds.count == bundles.count {
                        selectedBundleIds.removeAll()
                    } else {
                        selectedBundleIds = Set(bundles.map(\.id))
                    }
                }
                .font(.caption)

                Spacer()

                Button("Rerun Selected (\(selectedBundleIds.count))") {
                    let targets = bundles.filter { selectedBundleIds.contains($0.id) }
                    isSelectingForBatch = false
                    selectedBundleIds.removeAll()
                    startBatchRerun(for: targets)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
                .disabled(selectedBundleIds.isEmpty || isAnyOperationBusy)
            }
        }
    }

    private func bundleRow(_ bundle: SavedSceneBundle) -> some View {
        let status = statusesByBundleId[bundle.id]
        let isSelected = selectedBundleIds.contains(bundle.id)
        return HStack(spacing: 10) {
            if isSelectingForBatch {
                Button {
                    if isSelected {
                        selectedBundleIds.remove(bundle.id)
                    } else {
                        selectedBundleIds.insert(bundle.id)
                    }
                } label: {
                    Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                        .foregroundStyle(isSelected ? .blue : .secondary)
                        .font(.title3)
                }
                .buttonStyle(.plain)
            }

            VStack(alignment: .leading, spacing: 4) {
                Text(bundle.id)
                    .font(.system(.subheadline, design: .monospaced).weight(.semibold))
                    .lineLimit(1)

                HStack(spacing: 8) {
                    if let mode = bundle.captureMode {
                        Text(mode.rawValue)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                    if let count = bundle.frameCount {
                        Text("\(count)f")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                    if let status {
                        badgeView(
                            label: status.hasDffDepth ? "DfF" : "No DfF",
                            tint: status.hasDffDepth ? .mint : .orange
                        )
                        if let cov = status.lidarCoverage {
                            if cov.validCount == 0 {
                                badgeView(label: "No LiDAR", tint: .red)
                            } else if cov.isCriticallyLow {
                                badgeView(
                                    label: String(format: "LiDAR %.1f%%", cov.validPercentage),
                                    tint: .orange
                                )
                            }
                        } else if status.dffRunMeta != nil && status.dffRunMeta?.lidarMetrics == nil {
                            badgeView(label: "No LiDAR", tint: .orange)
                        }
                        if let markerCount = status.somMarkerCount {
                            badgeView(
                                label: "SoM:\(markerCount)",
                                tint: .yellow
                            )
                        }
                        if status.vlmRunCount > 0 {
                            badgeView(
                                label: "VQA:\(status.vlmRunCount)",
                                tint: .indigo
                            )
                        }
                    }
                }

                if let runMeta = status?.dffRunMeta {
                    HStack(spacing: 6) {
                        if let metrics = runMeta.lidarMetrics {
                            Text(String(format: "AbsRel %.3f | RMSE %.3fm", metrics.absRel, metrics.rmseMeters))
                                .font(.caption2.monospaced())
                                .foregroundStyle(.mint)
                        } else if let cov = status?.lidarCoverage {
                            Text(
                                String(
                                    format: "LiDAR %.1f%% (%d/%d px) — metrics N/A",
                                    cov.validPercentage,
                                    cov.validCount,
                                    cov.totalCount
                                )
                            )
                            .font(.caption2.monospaced())
                            .foregroundStyle(.orange)
                        } else {
                            Text("LiDAR metrics N/A")
                                .font(.caption2.monospaced())
                                .foregroundStyle(.orange)
                        }
                        Text(runMeta.lutFingerprint.modelType)
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                    }
                } else if let cov = status?.lidarCoverage, cov.isCriticallyLow {
                    Text(
                        String(
                            format: "LiDAR valid: %d/%d px (%.1f%%) — likely <0.70m or occluded",
                            cov.validCount,
                            cov.totalCount,
                            cov.validPercentage
                        )
                    )
                    .font(.caption2.monospaced())
                    .foregroundStyle(.orange)
                }
            }

            Spacer()

            if !isSelectingForBatch {
                Button {
                    openDepth(for: bundle, forceRerun: false)
                } label: {
                    if loadingBundleId == bundle.id {
                        ProgressView()
                            .controlSize(.small)
                    } else {
                        Label("Depth", systemImage: "square.split.2x1")
                            .labelStyle(.iconOnly)
                    }
                }
                .buttonStyle(.bordered)
                .disabled(isAnyOperationBusy)

                Button {
                    openDepth(for: bundle, forceRerun: true)
                } label: {
                    if rerunningBundleId == bundle.id {
                        ProgressView()
                            .controlSize(.small)
                    } else {
                        Label("Rerun DfF", systemImage: "arrow.clockwise")
                            .labelStyle(.iconOnly)
                    }
                }
                .buttonStyle(.bordered)
                .tint(.mint)
                .disabled(isAnyOperationBusy)

                Button {
                    openVQA(for: bundle)
                } label: {
                    Label(
                        status?.somMarkerCount != nil ? "Rerun VQA" : "VQA",
                        systemImage: status?.somMarkerCount != nil ? "sparkles" : "scope"
                    )
                    .labelStyle(.iconOnly)
                }
                .buttonStyle(.bordered)
                .tint(status?.somMarkerCount != nil ? .indigo : .primary)
                .disabled(coordinator.isBatchDffRunning)

                Button {
                    sharingBundle = bundle
                } label: {
                    Label("Share", systemImage: "square.and.arrow.up")
                        .labelStyle(.iconOnly)
                }
                .buttonStyle(.bordered)
            }
        }
        .padding(.vertical, 4)
        .contextMenu {
            Button {
                openDepth(for: bundle, forceRerun: false)
            } label: {
                Label("Compare Depth", systemImage: "square.split.2x1")
            }
            .disabled(isAnyOperationBusy)

            Button {
                openDepth(for: bundle, forceRerun: true)
            } label: {
                Label("Rerun Classical DfF", systemImage: "arrow.clockwise")
            }
            .disabled(isAnyOperationBusy)

            Button {
                openVQA(for: bundle)
            } label: {
                Label(status?.somMarkerCount != nil ? "Open VLM VQA" : "Annotate & Run VQA", systemImage: "sparkles")
            }
            .disabled(coordinator.isBatchDffRunning)

            Button {
                activeSoMBundle = bundle
            } label: {
                Label("Edit SoM Markers", systemImage: "scope")
            }
            .disabled(coordinator.isBatchDffRunning)

            Button {
                sharingBundle = bundle
            } label: {
                Label("Share Bundle", systemImage: "square.and.arrow.up")
            }
        }
    }

    private func badgeView(label: String, tint: Color) -> some View {
        Text(label)
            .font(.caption2.monospaced())
            .padding(.horizontal, 5)
            .padding(.vertical, 1)
            .background(tint.opacity(0.2), in: Capsule())
            .foregroundStyle(tint)
    }

    private func openDepth(for bundle: SavedSceneBundle, forceRerun: Bool) {
        if forceRerun {
            rerunningBundleId = bundle.id
        } else {
            loadingBundleId = bundle.id
        }
        errorMessage = nil
        Task {
            do {
                let pkg = try await onComputeDepth(bundle, forceRerun)
                refreshStatuses()
                activeDepthItem = DepthPreviewSheetItem(bundle: bundle, package: pkg)
            } catch {
                errorMessage = error.localizedDescription
            }
            loadingBundleId = nil
            rerunningBundleId = nil
        }
    }

    private func openVQA(for bundle: SavedSceneBundle) {
        if let somSet = try? SoMAnnotationStore.load(from: bundle.url), !somSet.markers.isEmpty {
            activeDirectVQA = DirectVQASheetItem(
                bundle: bundle,
                sceneId: somSet.sceneId,
                markers: somSet.markers
            )
        } else {
            activeSoMBundle = bundle
        }
    }

    private func startBatchRerun(for targets: [SavedSceneBundle]) {
        guard !targets.isEmpty, !isAnyOperationBusy else { return }
        errorMessage = nil
        Task {
            let summary = await coordinator.rerunDffBatch(for: targets)
            refreshStatuses()
            batchSummaryToShow = summary
        }
    }

    private func refreshStatuses() {
        let currentBundles = bundles
        Task.detached(priority: .userInitiated) {
            var next: [String: BundlePipelineStatus] = [:]
            let fm = FileManager.default
            let decoder = JSONDecoder()
            for bundle in currentBundles {
                let dffExists = fm.fileExists(atPath: bundle.url.appendingPathComponent("dff_depth.bin").path)
                let dffMeta = try? DffRunMetadataStore.load(from: bundle.url)
                let somSet = try? SoMAnnotationStore.load(from: bundle.url)
                let vlmRuns = (try? VLMRunLogStore.load(from: bundle.url)?.runs.count) ?? 0
                let lidarCov = Self.loadLidarCoverage(from: bundle.url, decoder: decoder)
                next[bundle.id] = BundlePipelineStatus(
                    hasDffDepth: dffExists,
                    dffRunMeta: dffMeta,
                    lidarCoverage: lidarCov,
                    somMarkerCount: somSet?.markers.count,
                    vlmRunCount: vlmRuns
                )
            }
            await MainActor.run {
                statusesByBundleId = next
            }
        }
    }

    private nonisolated static func loadLidarCoverage(
        from bundleURL: URL,
        decoder: JSONDecoder
    ) -> LidarCoverageDiagnostics? {
        let metaURL = bundleURL.appendingPathComponent("metadata.json")
        guard let metaData = try? Data(contentsOf: metaURL),
              let meta = try? decoder.decode(SceneBundleMetadata.self, from: metaData) else {
            return nil
        }
        if let cached = meta.lidar.coverageDiagnostics {
            return cached
        }
        let depthURL = bundleURL.appendingPathComponent(meta.lidar.depthFile)
        guard let depthData = try? Data(contentsOf: depthURL) else {
            return nil
        }
        let confURL = bundleURL.appendingPathComponent(meta.lidar.confidenceFile)
        let confData = try? Data(contentsOf: confURL)
        return DepthBufferConverter.measureCoverage(
            depthData: depthData,
            confidenceData: confData
        )
    }
}

private struct BatchDffSummarySheet: View {
    let summary: BatchDffSummary
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                Section("Summary") {
                    LabeledContent("Requested", value: "\(summary.totalRequested)")
                    LabeledContent("Succeeded", value: "\(summary.succeededCount)")
                    LabeledContent("Failed", value: "\(summary.failedCount)")
                    if summary.wasCancelled {
                        LabeledContent("Cancelled", value: "\(summary.cancelledCount)")
                    }
                }

                Section("Per-Bundle Outcomes") {
                    ForEach(summary.outcomes) { outcome in
                        VStack(alignment: .leading, spacing: 4) {
                            HStack {
                                Text(outcome.sceneId)
                                    .font(.caption.monospaced().weight(.semibold))
                                Spacer()
                                Text(outcome.succeeded ? "OK" : "FAILED")
                                    .font(.caption2.monospaced().weight(.bold))
                                    .foregroundStyle(outcome.succeeded ? .green : .red)
                            }
                            if let metrics = outcome.metrics {
                                Text(
                                    String(
                                        format: "AbsRel %.3f | RMSE %.3fm | delta1 %.1f%%",
                                        metrics.absRel,
                                        metrics.rmseMeters,
                                        metrics.delta1 * 100.0
                                    )
                                )
                                .font(.caption2.monospaced())
                                .foregroundStyle(.mint)
                            }
                            if let ms = outcome.latencyMs {
                                let memText = outcome.memorySnapshot.map {
                                    String(format: " | Peak RAM %.1f MB", $0.peakMB)
                                } ?? ""
                                Text(String(format: "Latency %.1f ms%@", ms, memText))
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
                            }
                            if let err = outcome.errorMessage {
                                Text(err)
                                    .font(.caption2)
                                    .foregroundStyle(.red)
                            }
                        }
                        .padding(.vertical, 2)
                    }
                }
            }
            .navigationTitle("Batch DfF Report")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                }
            }
        }
    }
}
