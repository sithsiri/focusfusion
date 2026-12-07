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

extension CaptureMode {
    var shortDisplayLabel: String {
        switch self {
        case .singleSession:
            return "1-session"
        case .sequentialHandoff:
            return "2-session"
        }
    }
}

private struct BadgeFlowLayout: Layout {
    var horizontalSpacing: CGFloat = 6
    var verticalSpacing: CGFloat = 4

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxWidth = proposal.width ?? .infinity
        var currentX: CGFloat = 0
        var currentY: CGFloat = 0
        var lineHeight: CGFloat = 0
        var usedWidth: CGFloat = 0

        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if currentX > 0 && currentX + size.width > maxWidth {
                currentX = 0
                currentY += lineHeight + verticalSpacing
                lineHeight = 0
            }
            currentX += size.width
            usedWidth = max(usedWidth, currentX)
            currentX += horizontalSpacing
            lineHeight = max(lineHeight, size.height)
        }
        return CGSize(width: usedWidth, height: currentY + lineHeight)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var currentX = bounds.minX
        var currentY = bounds.minY
        var lineHeight: CGFloat = 0

        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if currentX > bounds.minX && currentX + size.width > bounds.maxX {
                currentX = bounds.minX
                currentY += lineHeight + verticalSpacing
                lineHeight = 0
            }
            subview.place(at: CGPoint(x: currentX, y: currentY), proposal: ProposedViewSize(size))
            currentX += size.width + horizontalSpacing
            lineHeight = max(lineHeight, size.height)
        }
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
    @State private var activeFocusBundle: SavedSceneBundle?
    @State private var activeSoMBundle: SavedSceneBundle?
    @State private var activeDirectVQA: DirectVQASheetItem?
    @State private var showCalibrationSheet = false
    @State private var loadingBundleId: String?
    @State private var rerunningBundleId: String?
    @State private var isDeletingBundles = false
    @State private var pendingDeleteBundles: [SavedSceneBundle] = []
    @State private var errorMessage: String?
    @State private var isSelectingForBatch = false
    @State private var selectedBundleIds: Set<String> = []
    @State private var batchSummaryToShow: BatchDffSummary?
    @State private var batchVQASummaryToShow: BatchVQASummary?
    @State private var statusesByBundleId: [String: BundlePipelineStatus] = [:]
    @State private var isViewVisible = false

    private func updatePreviewPauseState() {
        coordinator.setPreviewPaused(isViewVisible && !showCalibrationSheet, reason: "bundleList")
    }

    private var isAnyOperationBusy: Bool {
        loadingBundleId != nil || rerunningBundleId != nil || isDeletingBundles || coordinator.phase.isBusy || coordinator.isBatchDffRunning || coordinator.isBatchVQARunning
    }

    private var deleteAlertTitle: String {
        pendingDeleteBundles.count == 1
            ? "Delete Scene Bundle?"
            : "Delete \(pendingDeleteBundles.count) Scene Bundles?"
    }

    private var deleteAlertConfirmLabel: String {
        pendingDeleteBundles.count == 1
            ? "Delete Bundle"
            : "Delete \(pendingDeleteBundles.count) Bundles"
    }

    private var deleteAlertMessage: String {
        if pendingDeleteBundles.count == 1, let target = pendingDeleteBundles.first {
            return "This will permanently delete \"\(target.id)\" and its saved depth, SoM, and VQA data."
        }
        return "This will permanently delete \(pendingDeleteBundles.count) selected scene bundles and their saved depth, SoM, and VQA data."
    }

    var body: some View {
        NavigationStack {
            List {
                if let progress = coordinator.batchDffProgress {
                    batchProgressSection(progress)
                }

                if let vqaProgress = coordinator.batchVQAProgress {
                    batchVQAProgressSection(vqaProgress)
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
            .navigationBarTitleDisplayMode(.inline)
            .refreshable {
                onRefresh()
                refreshStatuses()
            }
            .toolbar {
                ToolbarItemGroup(placement: .topBarLeading) {
                    if !bundles.isEmpty {
                        Button(isSelectingForBatch ? "Cancel" : "Select") {
                            isSelectingForBatch.toggle()
                            if !isSelectingForBatch {
                                selectedBundleIds.removeAll()
                            }
                        }
                        .disabled(coordinator.isBatchDffRunning || coordinator.isBatchVQARunning || isDeletingBundles)
                    }
                }
                ToolbarItemGroup(placement: .topBarTrailing) {
                    Menu {
                        Button {
                            showCalibrationSheet = true
                        } label: {
                            Label("Calibrate Focus", systemImage: "slider.horizontal.3")
                        }
                        .disabled(isAnyOperationBusy)

                        if !bundles.isEmpty && !isSelectingForBatch {
                            Button {
                                startBatchRerun(for: bundles)
                            } label: {
                                Label("Rerun All DfF", systemImage: "arrow.clockwise")
                            }
                            .disabled(isAnyOperationBusy)

                            Button {
                                startBatchVQA(for: bundles)
                            } label: {
                                Label("Run Remaining VQA", systemImage: "sparkles")
                            }
                            .disabled(isAnyOperationBusy)
                        }

                        Button {
                            onRefresh()
                            refreshStatuses()
                        } label: {
                            Label("Refresh List", systemImage: "arrow.triangle.2.circlepath")
                        }
                        .disabled(coordinator.isBatchDffRunning || coordinator.isBatchVQARunning || isDeletingBundles)
                    } label: {
                        Label("Actions", systemImage: "ellipsis.circle")
                    }
                    .accessibilityLabel("Bundle list actions")

                    Button("Done") {
                        dismiss()
                    }
                }
            }
            .onChange(of: bundles) { _, updatedBundles in
                let validIds = Set(updatedBundles.map(\.id))
                selectedBundleIds = selectedBundleIds.intersection(validIds)
                if updatedBundles.isEmpty {
                    isSelectingForBatch = false
                }
                refreshStatuses()
            }
            .onChange(of: showCalibrationSheet) { _, _ in
                updatePreviewPauseState()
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
                    isBusy: coordinator.phase.isBusy || coordinator.isBatchDffRunning || coordinator.isBatchVQARunning,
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
            .sheet(item: $activeFocusBundle) { bundle in
                FocusRenderingView(bundleURL: bundle.url)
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
            .sheet(item: $batchVQASummaryToShow) { summary in
                BatchVQASummarySheet(summary: summary)
            }
            .interactiveDismissDisabled(coordinator.isBatchDffRunning || coordinator.isBatchVQARunning)
            .alert(
                deleteAlertTitle,
                isPresented: Binding(
                    get: { !pendingDeleteBundles.isEmpty },
                    set: { isPresented in
                        if !isPresented {
                            pendingDeleteBundles = []
                        }
                    }
                )
            ) {
                Button(deleteAlertConfirmLabel, role: .destructive) {
                    let targets = pendingDeleteBundles
                    pendingDeleteBundles = []
                    deleteBundles(targets)
                }
                Button("Cancel", role: .cancel) {
                    pendingDeleteBundles = []
                }
            } message: {
                Text(deleteAlertMessage)
            }
        }
        .onAppear {
            isViewVisible = true
            updatePreviewPauseState()
            refreshStatuses()
        }
        .onDisappear {
            isViewVisible = false
            updatePreviewPauseState()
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

    private func batchVQAProgressSection(_ progress: BatchVQAProgress) -> some View {
        Section {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text(
                        progress.isCancelling
                            ? "Cancelling batch VQA..."
                            : "Batch VQA (\(progress.completedScenes)/\(progress.totalScenes) complete)"
                    )
                    .font(.caption.weight(.semibold))
                    Spacer()
                    Button("Cancel", role: .destructive) {
                        coordinator.cancelBatchVQA()
                    }
                    .font(.caption)
                    .disabled(progress.isCancelling)
                }
                ProgressView(value: Double(progress.completedScenes), total: Double(max(progress.totalScenes, 1)))
                if let activeId = progress.currentSceneId {
                    let subRunText = progress.currentSceneRunTotal > 0
                        ? " · Run \(progress.currentSceneRunIndex)/\(progress.currentSceneRunTotal)"
                        : ""
                    Text("Processing: \(activeId)\(subRunText)")
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                }
                if let taskLabel = progress.currentTaskLabel {
                    Text(taskLabel)
                        .font(.caption2.monospaced())
                        .foregroundStyle(.indigo)
                }
                Text("Runs — Done: \(progress.completedRuns) · Skipped: \(progress.skippedRuns) · Failed: \(progress.failedRuns)")
                    .font(.caption2.monospaced())
                    .foregroundStyle(.secondary)
            }
            .padding(.vertical, 4)
        }
    }

    private var batchSelectionToolbarSection: some View {
        Section {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Text("\(selectedBundleIds.count) of \(bundles.count) selected")
                        .font(.caption)
                        .foregroundStyle(.secondary)

                    Spacer()

                    Button(selectedBundleIds.count == bundles.count ? "Deselect All" : "Select All") {
                        if selectedBundleIds.count == bundles.count {
                            selectedBundleIds.removeAll()
                        } else {
                            selectedBundleIds = Set(bundles.map(\.id))
                        }
                    }
                    .font(.caption.weight(.medium))
                    .disabled(isDeletingBundles)
                }

                HStack(spacing: 10) {
                    Button(role: .destructive) {
                        pendingDeleteBundles = bundles.filter { selectedBundleIds.contains($0.id) }
                    } label: {
                        if isDeletingBundles {
                            HStack(spacing: 6) {
                                ProgressView()
                                    .controlSize(.mini)
                                Text("Deleting...")
                            }
                        } else {
                            Label("Delete (\(selectedBundleIds.count))", systemImage: "trash")
                                .lineLimit(1)
                        }
                    }
                    .buttonStyle(.bordered)
                    .tint(.red)
                    .controlSize(.small)
                    .disabled(selectedBundleIds.isEmpty || isAnyOperationBusy)

                    Spacer()

                    Button {
                        let targets = bundles.filter { selectedBundleIds.contains($0.id) }
                        isSelectingForBatch = false
                        selectedBundleIds.removeAll()
                        startBatchVQA(for: targets)
                    } label: {
                        Label("Run VQA (\(selectedBundleIds.count))", systemImage: "sparkles")
                            .lineLimit(1)
                    }
                    .buttonStyle(.bordered)
                    .tint(.indigo)
                    .controlSize(.small)
                    .disabled(selectedBundleIds.isEmpty || isAnyOperationBusy)

                    Button {
                        let targets = bundles.filter { selectedBundleIds.contains($0.id) }
                        isSelectingForBatch = false
                        selectedBundleIds.removeAll()
                        startBatchRerun(for: targets)
                    } label: {
                        Label("Rerun DfF (\(selectedBundleIds.count))", systemImage: "arrow.clockwise")
                            .lineLimit(1)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .disabled(selectedBundleIds.isEmpty || isAnyOperationBusy)
                }
            }
            .padding(.vertical, 2)
        }
    }

    private func toggleSelection(for bundleId: String) {
        if selectedBundleIds.contains(bundleId) {
            selectedBundleIds.remove(bundleId)
        } else {
            selectedBundleIds.insert(bundleId)
        }
    }

    private func bundleRow(_ bundle: SavedSceneBundle) -> some View {
        let status = statusesByBundleId[bundle.id]
        let isSelected = selectedBundleIds.contains(bundle.id)
        let rowContent = HStack(alignment: .top, spacing: 10) {
            if isSelectingForBatch {
                Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                    .foregroundStyle(isSelected ? .blue : .secondary)
                    .font(.title3)
            }

            VStack(alignment: .leading, spacing: 8) {
                VStack(alignment: .leading, spacing: 5) {
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text(bundle.id)
                            .font(.system(.subheadline, design: .monospaced).weight(.semibold))
                            .lineLimit(1)
                            .minimumScaleFactor(0.82)
                            .truncationMode(.middle)

                        Spacer(minLength: 4)

                        let metaParts = [
                            bundle.frameCount.map { "\($0)f" },
                            bundle.captureMode?.shortDisplayLabel
                        ].compactMap { $0 }
                        if !metaParts.isEmpty {
                            Text(metaParts.joined(separator: " · "))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                                .fixedSize(horizontal: true, vertical: false)
                        }
                    }

                    if let status {
                        BadgeFlowLayout(horizontalSpacing: 6, verticalSpacing: 4) {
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
                                    .font(.caption.monospaced())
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
                                .font(.caption.monospaced())
                                .foregroundStyle(.orange)
                            } else {
                                Text("LiDAR metrics N/A")
                                    .font(.caption.monospaced())
                                    .foregroundStyle(.orange)
                            }
                            Text(runMeta.lutFingerprint.modelType)
                                .font(.caption.monospaced())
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
                        .font(.caption.monospaced())
                        .foregroundStyle(.orange)
                    }
                }

                if !isSelectingForBatch {
                    HStack(spacing: 6) {
                        Button {
                            openDepth(for: bundle, forceRerun: false)
                        } label: {
                            actionPillLabel(
                                title: "Depth",
                                systemImage: "square.split.2x1",
                                tint: .accentColor,
                                isLoading: loadingBundleId == bundle.id
                            )
                        }
                        .buttonStyle(.borderless)
                        .disabled(isAnyOperationBusy)

                        Button {
                            activeFocusBundle = bundle
                        } label: {
                            actionPillLabel(
                                title: "Refocus",
                                systemImage: "camera.macro",
                                tint: .purple
                            )
                        }
                        .buttonStyle(.borderless)
                        .disabled(isAnyOperationBusy)

                        Button {
                            openVQA(for: bundle)
                        } label: {
                            actionPillLabel(
                                title: "VQA",
                                systemImage: "sparkles",
                                tint: status?.somMarkerCount != nil ? .indigo : .primary
                            )
                        }
                        .buttonStyle(.borderless)
                        .disabled(coordinator.isBatchDffRunning || coordinator.isBatchVQARunning || isDeletingBundles)

                        Spacer(minLength: 0)

                        if rerunningBundleId == bundle.id {
                            ProgressView()
                                .controlSize(.small)
                                .padding(.horizontal, 6)
                        } else {
                            Menu {
                                Button {
                                    openDepth(for: bundle, forceRerun: true)
                                } label: {
                                    Label("Rerun Classical DfF", systemImage: "arrow.clockwise")
                                }
                                .disabled(isAnyOperationBusy)

                                Button {
                                    activeSoMBundle = bundle
                                } label: {
                                    Label("Edit SoM Markers", systemImage: "scope")
                                }
                                .disabled(coordinator.isBatchDffRunning || coordinator.isBatchVQARunning || isDeletingBundles)

                                Button {
                                    sharingBundle = bundle
                                } label: {
                                    Label("Share Bundle", systemImage: "square.and.arrow.up")
                                }

                                Divider()

                                Button(role: .destructive) {
                                    pendingDeleteBundles = [bundle]
                                } label: {
                                    Label("Delete Bundle", systemImage: "trash")
                                }
                                .disabled(isAnyOperationBusy)
                            } label: {
                                Image(systemName: "ellipsis.circle")
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(.secondary)
                                    .padding(.horizontal, 9)
                                    .padding(.vertical, 6)
                                    .background(.secondary.opacity(0.14), in: Capsule())
                                    .fixedSize(horizontal: true, vertical: false)
                            }
                            .buttonStyle(.borderless)
                            .accessibilityLabel("More actions for \(bundle.id)")
                        }
                    }
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.vertical, 4)

        return Group {
            if isSelectingForBatch {
                Button {
                    toggleSelection(for: bundle.id)
                } label: {
                    rowContent
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(isDeletingBundles)
            } else {
                rowContent
            }
        }
        .contextMenu {
            Button {
                openDepth(for: bundle, forceRerun: false)
            } label: {
                Label("Compare Depth", systemImage: "square.split.2x1")
            }
            .disabled(isAnyOperationBusy)

            Button {
                activeFocusBundle = bundle
            } label: {
                Label("All in Focus / Refocus", systemImage: "camera.macro")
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
            .disabled(coordinator.isBatchDffRunning || isDeletingBundles)

            Button {
                activeSoMBundle = bundle
            } label: {
                Label("Edit SoM Markers", systemImage: "scope")
            }
            .disabled(coordinator.isBatchDffRunning || isDeletingBundles)

            Button {
                sharingBundle = bundle
            } label: {
                Label("Share Bundle", systemImage: "square.and.arrow.up")
            }

            Divider()

            Button(role: .destructive) {
                pendingDeleteBundles = [bundle]
            } label: {
                Label("Delete Bundle", systemImage: "trash")
            }
            .disabled(isAnyOperationBusy)
        }
    }

    private func actionPillLabel(
        title: String,
        systemImage: String,
        tint: Color,
        isLoading: Bool = false
    ) -> some View {
        HStack(spacing: 4) {
            if isLoading {
                ProgressView()
                    .controlSize(.mini)
            } else {
                Image(systemName: systemImage)
            }
            Text(title)
                .lineLimit(1)
        }
        .font(.caption.weight(.semibold))
        .foregroundStyle(tint)
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(tint.opacity(0.14), in: Capsule())
        .fixedSize(horizontal: true, vertical: false)
    }

    private func badgeView(label: String, tint: Color) -> some View {
        Text(label)
            .font(.caption.monospaced())
            .lineLimit(1)
            .fixedSize(horizontal: true, vertical: false)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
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

    private func startBatchVQA(for targets: [SavedSceneBundle]) {
        guard !targets.isEmpty, !isAnyOperationBusy else { return }
        errorMessage = nil
        Task {
            let summary = await coordinator.runVQABatch(for: targets) { _ in
                refreshStatuses()
            }
            refreshStatuses()
            batchVQASummaryToShow = summary
        }
    }

    private func deleteBundles(_ targets: [SavedSceneBundle]) {
        guard !targets.isEmpty, !isAnyOperationBusy else { return }
        errorMessage = nil
        isDeletingBundles = true
        Task {
            let result = await coordinator.deleteBundles(targets)
            let deletedSet = Set(result.deletedIds)
            selectedBundleIds.subtract(deletedSet)
            if result.allSucceeded {
                isSelectingForBatch = false
                selectedBundleIds.removeAll()
            } else {
                let failedSummary = result.failures
                    .map { "\($0.bundleId): \($0.message)" }
                    .joined(separator: "; ")
                errorMessage = "Failed to delete \(result.failures.count) bundle(s): \(failedSummary)"
            }
            isDeletingBundles = false
            refreshStatuses()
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
            let resolvedStatuses = next
            await MainActor.run {
                statusesByBundleId = resolvedStatuses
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

private struct BatchVQASummarySheet: View {
    let summary: BatchVQASummary
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                Section("Summary") {
                    LabeledContent("Scenes Requested", value: "\(summary.totalRequested)")
                    LabeledContent("Scenes Succeeded", value: "\(summary.succeededCount)")
                    LabeledContent("Scenes Partial/Failed", value: "\(summary.failedCount)")
                    if summary.wasCancelled {
                        LabeledContent("Scenes Cancelled", value: "\(summary.cancelledCount)")
                    }
                    if summary.abortedForMemory {
                        LabeledContent("Memory Guard", value: "Aborted early")
                    }
                    LabeledContent("Runs Completed", value: "\(summary.totalRunsCompleted)")
                    LabeledContent("Runs Skipped (Already Done)", value: "\(summary.totalRunsSkipped)")
                    LabeledContent("Runs Failed", value: "\(summary.totalRunsFailed)")
                }

                Section("Per-Bundle Outcomes") {
                    ForEach(summary.outcomes) { outcome in
                        VStack(alignment: .leading, spacing: 4) {
                            HStack {
                                Text(outcome.sceneId)
                                    .font(.caption.monospaced().weight(.semibold))
                                Spacer()
                                Text(outcome.succeeded ? "OK" : "PARTIAL/FAILED")
                                    .font(.caption2.monospaced().weight(.bold))
                                    .foregroundStyle(outcome.succeeded ? .green : .orange)
                            }
                            Text(
                                "Done \(outcome.completedRuns) · Skipped \(outcome.skippedRuns) · Failed \(outcome.failedRuns)"
                                    + (outcome.autoGeneratedSoM ? " · Auto-SoM" : "")
                            )
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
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
            .navigationTitle("Batch VQA Report")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                }
            }
        }
    }
}
