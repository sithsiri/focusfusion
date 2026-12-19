import SwiftUI

private struct ContentDirectVQAItem: Identifiable {
    var id: String { bundle.id }
    let bundle: SavedSceneBundle
    let sceneId: String
    let markers: [SoMMarker]
}

struct ContentView: View {
    @Environment(\.scenePhase) private var scenePhase
    @StateObject private var coordinator = CameraSessionCoordinator()
    @State private var showBundleSheet = false
    @State private var showCalibrationSheet = false
    @State private var showSweepSettingsSheet = false
    @State private var showLogsSheet = false
    @State private var showDepthSheet = false
    @State private var somBundle: SavedSceneBundle?
    @State private var directVQAItem: ContentDirectVQAItem?
    @State private var shareBundle: SavedSceneBundle?
    @State private var isRerunningLastDfF = false
    @State private var hudRerunError: String?

    private var isCoveringSheetPresented: Bool {
        somBundle != nil || directVQAItem != nil || showDepthSheet || showLogsSheet || shareBundle != nil
    }

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            CameraPreviewView(session: coordinator.session)
                .ignoresSafeArea()

            VStack(spacing: 12) {
                hudPanel
                Spacer()
                controlsPanel
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 12)
        }
        .task {
            await coordinator.start()
        }
        .onChange(of: isCoveringSheetPresented) { _, covered in
            coordinator.setPreviewPaused(covered, reason: "contentSheet")
        }
        .onChange(of: showBundleSheet) { _, isPresented in
            if !isPresented {
                coordinator.setPreviewPaused(false, reason: "bundleList")
            }
        }
        .onChange(of: scenePhase) { _, newPhase in
            if newPhase == .active {
                Task { await coordinator.resumeCaptureSessionIfNeeded() }
            }
        }
        .sheet(isPresented: $showBundleSheet) {
            BundleListView(
                bundles: coordinator.savedBundles,
                coordinator: coordinator,
                resourceReleaser: coordinator,
                onRefresh: { coordinator.refreshSavedBundles() },
                onComputeDepth: { bundle, forceRerun in
                    try await coordinator.computeDepthPreview(for: bundle, forceRerun: forceRerun)
                },
                onResumeCapture: {
                    Task { await coordinator.resumeCaptureSessionIfNeeded() }
                }
            )
        }
        .sheet(isPresented: $showCalibrationSheet) {
            FocusCalibrationView(coordinator: coordinator)
        }
        .sheet(isPresented: $showSweepSettingsSheet) {
            SweepSettingsSheet(coordinator: coordinator)
                .presentationDetents([.medium, .large])
        }
        .sheet(item: $somBundle) { bundle in
            SoMAnnotationView(
                bundleURL: bundle.url,
                resourceReleaser: coordinator,
                onDismissResumeCapture: {
                    Task { await coordinator.resumeCaptureSessionIfNeeded() }
                }
            )
        }
        .sheet(item: $directVQAItem) { item in
            VQAEvaluationView(
                bundleURL: item.bundle.url,
                sceneId: item.sceneId,
                markers: item.markers,
                resourceReleaser: coordinator,
                onDismissResumeCapture: {
                    Task { await coordinator.resumeCaptureSessionIfNeeded() }
                }
            )
        }
        .sheet(isPresented: $showDepthSheet) {
            if let preview = coordinator.lastDepthPreview {
                let targetBundle = coordinator.savedBundles.first(where: { $0.id == preview.sceneId })
                    ?? coordinator.lastSavedBundle
                DepthComparisonView(
                    package: preview,
                    bundleURL: targetBundle?.url,
                    isBusy: coordinator.phase.isBusy || coordinator.isBatchDffRunning || coordinator.isBatchVQARunning,
                    onRerunDff: targetBundle.map { bundle in
                        { try await coordinator.computeDepthPreview(for: bundle, forceRerun: true) }
                    },
                    onOpenVQA: targetBundle.map { bundle in
                        { openVQA(for: bundle) }
                    }
                )
            }
        }
        .sheet(isPresented: $showLogsSheet) {
            DiagnosticsLogSheet(coordinator: coordinator)
        }
        .sheet(item: $shareBundle) { bundle in
            ShareSheet(activityItems: [bundle.url])
        }
    }

    private var hudPanel: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                HStack(spacing: 8) {
                    Image("FocusFusionMark")
                        .resizable()
                        .aspectRatio(contentMode: .fit)
                        .frame(width: 24, height: 24)
                        .accessibilityHidden(true)
                    Text("FocusFusion Spike")
                        .font(.headline)
                        .foregroundStyle(.white)
                }
                Spacer()
                Button {
                    showCalibrationSheet = true
                } label: {
                    Label("Calibrate", systemImage: "slider.horizontal.3")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(.white.opacity(0.18), in: Capsule())
                }
                .disabled(coordinator.phase.isBusy)

                Button {
                    showLogsSheet = true
                } label: {
                    Label("Diag", systemImage: "waveform.path.ecg")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(.white.opacity(0.15), in: Capsule())
                }
                .accessibilityLabel("Diagnostics")
            }

            HStack(spacing: 8) {
                statusPill(
                    title: "Mode",
                    value: coordinator.probeDiagnostics == nil ? "probing" : coordinator.captureMode.shortDisplayLabel,
                    tint: coordinator.captureMode == .singleSession ? .green : .orange
                )

                statusPill(
                    title: "AE/AWB",
                    value: coordinator.isAEAWBLocked ? "LOCKED" : "Auto",
                    tint: coordinator.isAEAWBLocked ? .blue : .gray
                )

                statusPill(
                    title: "LUT",
                    value: lutBadgeValue,
                    tint: lutBadgeTint
                )
            }

            if let probe = coordinator.probeDiagnostics {
                Text(
                    "Probe: lock=\(probe.lidarDeviceSupportsLockedFocus ? "Y" : "N") " +
                    "moved=\(probe.lidarLensPositionMoved ? "Y" : "N") " +
                    "depth=\(probe.concurrentDepthActive ? "Y" : "N")"
                )
                .font(.caption.monospaced())
                .foregroundStyle(.white.opacity(0.9))
            }

            if let exp = coordinator.lockedExposure, let wb = coordinator.lockedWhiteBalance {
                Text(
                    String(
                        format: "Locked: %.4fs ISO %.0f | WB (%.2f, %.2f, %.2f)",
                        exp.durationSeconds,
                        exp.iso,
                        wb.redGain,
                        wb.greenGain,
                        wb.blueGain
                    )
                )
                .font(.caption.monospaced())
                .foregroundStyle(.white.opacity(0.85))
            }

            Text(coordinator.phase.statusLabel)
                .font(.caption.weight(.semibold))
                .foregroundStyle(statusTextColor)

            if case let .sweeping(current, total) = coordinator.phase {
                ProgressView(value: Double(current), total: Double(max(total, 1)))
                    .tint(.yellow)
            }

            if coordinator.captureMode == .singleSession && coordinator.isLiveLidarLowCoverage {
                let pct = coordinator.liveLidarCoverage.map { String(format: "%.0f%%", $0.validPercentage) } ?? "0%"
                HStack(spacing: 6) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .font(.caption2)
                        .foregroundStyle(.yellow)
                    Text("LiDAR \(pct) valid — Move back > 0.75 m or check sensor obstruction")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.yellow)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 5)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(.yellow.opacity(0.18), in: RoundedRectangle(cornerRadius: 8))
            }

            if let lidarWarning = coordinator.lastCaptureLidarWarning {
                HStack(alignment: .top, spacing: 6) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .font(.caption2)
                        .foregroundStyle(.orange)
                    Text(lidarWarning)
                        .font(.caption2)
                        .foregroundStyle(.orange)
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 4)
                    Button {
                        coordinator.dismissLastCaptureLidarWarning()
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.caption2)
                            .foregroundStyle(.white.opacity(0.65))
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 6)
                .background(.orange.opacity(0.18), in: RoundedRectangle(cornerRadius: 8))
            }

            if let lastSceneId = coordinator.lastExportedSceneId {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Last: \(lastSceneId)")
                        .font(.caption.monospaced())
                        .foregroundStyle(.white.opacity(0.9))
                        .lineLimit(1)
                        .truncationMode(.middle)

                    if let bundle = coordinator.lastSavedBundle {
                        HStack(spacing: 8) {
                            Button {
                                rerunLastBundleDfF(bundle)
                            } label: {
                                if isRerunningLastDfF {
                                    ProgressView()
                                        .controlSize(.mini)
                                } else {
                                    Label("Rerun DfF", systemImage: "arrow.clockwise")
                                        .lineLimit(1)
                                }
                            }
                            .font(.caption.weight(.semibold))
                            .buttonStyle(.bordered)
                            .tint(.mint)
                            .controlSize(.small)
                            .fixedSize(horizontal: true, vertical: false)
                            .disabled(isRerunningLastDfF || coordinator.phase.isBusy || coordinator.isBatchDffRunning)

                            Button {
                                openVQA(for: bundle)
                            } label: {
                                Label("VQA", systemImage: "sparkles")
                                    .lineLimit(1)
                            }
                            .font(.caption.weight(.semibold))
                            .buttonStyle(.bordered)
                            .tint(.yellow)
                            .controlSize(.small)
                            .fixedSize(horizontal: true, vertical: false)
                            .disabled(coordinator.isBatchDffRunning)

                            Spacer(minLength: 0)

                            Button {
                                shareBundle = bundle
                            } label: {
                                Label("Export", systemImage: "square.and.arrow.up")
                                    .lineLimit(1)
                            }
                            .font(.caption.weight(.semibold))
                            .buttonStyle(.borderedProminent)
                            .controlSize(.small)
                            .fixedSize(horizontal: true, vertical: false)
                        }
                    }
                }
            }

            if let hudRerunError {
                Text(hudRerunError)
                    .font(.caption)
                    .foregroundStyle(.red)
            }

            if let preview = coordinator.lastDepthPreview {
                HStack(spacing: 8) {
                    if let m = preview.metrics {
                        Text(String(format: "DfF: AbsRel %.3f | RMSE %.3fm", m.absRel, m.rmseMeters))
                            .font(.caption.monospaced())
                            .foregroundStyle(.mint)
                    }
                    if let ms = preview.reconstructionLatencyMs {
                        Text(String(format: "%.0f ms", ms))
                            .font(.caption.monospaced())
                            .foregroundStyle(.white.opacity(0.8))
                    }
                    Spacer()
                    Button("Compare") {
                        showDepthSheet = true
                    }
                    .font(.caption.weight(.semibold))
                    .buttonStyle(.bordered)
                    .tint(.mint)
                    .controlSize(.small)
                }
            }
        }
        .padding(12)
        .background(.black.opacity(0.68), in: RoundedRectangle(cornerRadius: 12))
    }

    private var sweepSummaryLabel: String {
        let cameraLabel = coordinator.selectedCamera?.displayName ?? "Back Wide"
        let farText = coordinator.farDiopter <= 0.001 ? "∞" : String(format: "%.1f D", coordinator.farDiopter)
        let rangeText = coordinator.activeCalibrationLUT != nil
            ? String(format: "%.1f D–%@", coordinator.nearDiopter, farText)
            : "0–1 u"
        return "\(cameraLabel) · \(coordinator.frameCount)f · \(rangeText)"
    }

    private var controlsPanel: some View {
        VStack(spacing: 10) {
            HStack(spacing: 8) {
                Button {
                    showSweepSettingsSheet = true
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "slider.horizontal.3")
                            .font(.caption.weight(.semibold))
                        Text(sweepSummaryLabel)
                            .font(.caption.monospaced())
                            .lineLimit(1)
                    }
                    .foregroundStyle(.white)
                }
                .disabled(coordinator.phase.isBusy)

                Spacer(minLength: 4)

                Stepper(
                    "",
                    value: $coordinator.frameCount,
                    in: DiopterSchedule.minFrameCount...DiopterSchedule.maxFrameCount
                )
                .labelsHidden()
                .disabled(coordinator.phase.isBusy)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(.black.opacity(0.68), in: RoundedRectangle(cornerRadius: 10))

            HStack(spacing: 16) {
                Button {
                    coordinator.refreshSavedBundles()
                    showBundleSheet = true
                } label: {
                    VStack(spacing: 2) {
                        Image(systemName: "folder")
                            .font(.title3)
                        Text("Bundles (\(coordinator.savedBundles.count))")
                            .font(.caption)
                    }
                    .frame(width: 84, height: 58)
                    .foregroundStyle(.white)
                    .background(.black.opacity(0.68), in: RoundedRectangle(cornerRadius: 12))
                }

                Button {
                    coordinator.triggerCapture()
                } label: {
                    ZStack {
                        Circle()
                            .strokeBorder(.white, lineWidth: 3)
                            .frame(width: 70, height: 70)
                        Circle()
                            .fill(coordinator.phase == .ready || isFailedPhase ? Color.red : Color.gray)
                            .frame(width: 58, height: 58)
                    }
                }
                .disabled(!canTriggerCapture)

                if let preview = coordinator.lastDepthPreview {
                    Button {
                        showDepthSheet = true
                    } label: {
                        VStack(spacing: 2) {
                            Image(systemName: "square.split.2x1")
                                .font(.title3)
                            Text("Depth")
                                .font(.caption)
                            if let m = preview.metrics {
                                Text(String(format: "RMSE %.2fm", m.rmseMeters))
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.mint)
                            }
                        }
                        .frame(width: 84, height: 58)
                        .foregroundStyle(.white)
                        .background(.black.opacity(0.68), in: RoundedRectangle(cornerRadius: 12))
                    }
                } else {
                    Spacer()
                        .frame(width: 84)
                }
            }
        }
    }

    private var isFailedPhase: Bool {
        if case .failed = coordinator.phase { return true }
        return false
    }

    private var canTriggerCapture: Bool {
        switch coordinator.phase {
        case .ready, .failed:
            return coordinator.probeDiagnostics != nil
        default:
            return false
        }
    }

    private var statusTextColor: Color {
        switch coordinator.phase {
        case .ready:
            return .green
        case .failed:
            return .red
        default:
            return .yellow
        }
    }

    private var lutBadgeValue: String {
        switch coordinator.activeCalibrationSource {
        case .userOverride:
            return "User"
        case .bundledDefault:
            return "Default"
        case .none:
            return "Missing"
        }
    }

    private var lutBadgeTint: Color {
        switch coordinator.activeCalibrationSource {
        case .userOverride:
            return .green
        case .bundledDefault:
            return .blue
        case .none:
            return .red
        }
    }

    private func statusPill(title: String, value: String, tint: Color) -> some View {
        HStack(spacing: 4) {
            Text("\(title):")
                .font(.caption)
                .foregroundStyle(.white.opacity(0.75))
            Text(value)
                .font(.caption.monospaced().weight(.semibold))
                .foregroundStyle(.white)
                .lineLimit(1)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .background(tint.opacity(0.45), in: Capsule())
    }

    private func rerunLastBundleDfF(_ bundle: SavedSceneBundle) {
        guard !isRerunningLastDfF, !coordinator.phase.isBusy, !coordinator.isBatchDffRunning else { return }
        isRerunningLastDfF = true
        hudRerunError = nil
        Task {
            do {
                _ = try await coordinator.computeDepthPreview(for: bundle, forceRerun: true)
            } catch {
                hudRerunError = error.localizedDescription
            }
            isRerunningLastDfF = false
        }
    }

    private func openVQA(for bundle: SavedSceneBundle) {
        if let somSet = try? SoMAnnotationStore.load(from: bundle.url), !somSet.markers.isEmpty {
            directVQAItem = ContentDirectVQAItem(
                bundle: bundle,
                sceneId: somSet.sceneId,
                markers: somSet.markers
            )
        } else {
            somBundle = bundle
        }
    }
}

private struct SweepSettingsSheet: View {
    @ObservedObject var coordinator: CameraSessionCoordinator
    @Environment(\.dismiss) private var dismiss

    private var calibratedRange: ClosedRange<Double> {
        coordinator.calibratedDiopterRange ?? (0.0...4.0)
    }

    private var minAllowedFar: Double {
        max(0.0, calibratedRange.lowerBound)
    }

    private var maxAllowedNear: Double {
        max(minAllowedFar + 0.2, calibratedRange.upperBound)
    }

    private func formatDiopterAndMeters(_ d: Double) -> String {
        if d <= 0.001 {
            return "0.0 D (∞)"
        }
        return String(format: "%.1f D (%.2f m)", d, 1.0 / d)
    }

    var body: some View {
        NavigationStack {
            Form {
                Section("Camera") {
                    if coordinator.availableCameras.isEmpty {
                        Text("Back Wide (LiDAR)")
                            .foregroundStyle(.secondary)
                    } else {
                        ForEach(coordinator.availableCameras) { cam in
                            let lutSource = CalibrationLUT.activeSource(
                                machineId: DeviceHardwareInfo.readMachineIdentifier(),
                                cameraPosition: cam.cameraPosition
                            )
                            Button {
                                coordinator.selectCamera(id: cam.id)
                            } label: {
                                HStack {
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(cam.displayName)
                                            .foregroundStyle(.primary)
                                        HStack(spacing: 6) {
                                            if cam.supportsLiDAR {
                                                Text("LiDAR")
                                                    .font(.caption2.weight(.semibold))
                                                    .padding(.horizontal, 6)
                                                    .padding(.vertical, 2)
                                                    .background(.blue.opacity(0.15), in: Capsule())
                                                    .foregroundStyle(.blue)
                                            }
                                            Text(lutSource == .none ? "No LUT (DfF gated)" : "LUT: \(lutSource.displayLabel)")
                                                .font(.caption2)
                                                .foregroundStyle(lutSource == .none ? .orange : .green)
                                        }
                                    }
                                    Spacer()
                                    if cam.id == coordinator.selectedCamera?.id {
                                        Image(systemName: "checkmark")
                                            .foregroundStyle(.tint)
                                    }
                                }
                            }
                            .disabled(coordinator.phase.isBusy)
                        }
                    }
                }

                Section("Focal Stack") {
                    Stepper(
                        "Frames: \(coordinator.frameCount)",
                        value: $coordinator.frameCount,
                        in: DiopterSchedule.minFrameCount...DiopterSchedule.maxFrameCount
                    )
                    .disabled(coordinator.phase.isBusy)
                }

                Section("Focal Range") {
                    if coordinator.activeCalibrationLUT == nil {
                        Text("This camera has no compatible CalibrationLUT yet. Captures will sweep uniform lens positions [0.0–1.0] for RGB/All-in-Focus; calibrate this camera before running DfF.")
                            .font(.caption)
                            .foregroundStyle(.orange)
                    } else {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text("Near Bound")
                                Spacer()
                                Text(formatDiopterAndMeters(coordinator.nearDiopter))
                                    .font(.caption.monospaced())
                                    .foregroundStyle(.secondary)
                            }
                            Slider(
                                value: Binding(
                                    get: { min(max(coordinator.nearDiopter, coordinator.farDiopter + 0.1), maxAllowedNear) },
                                    set: { coordinator.nearDiopter = ($0 * 10).rounded() / 10 }
                                ),
                                in: min(coordinator.farDiopter + 0.1, maxAllowedNear)...maxAllowedNear,
                                step: 0.1
                            )
                        }

                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text("Far Bound")
                                Spacer()
                                Text(formatDiopterAndMeters(coordinator.farDiopter))
                                    .font(.caption.monospaced())
                                    .foregroundStyle(.secondary)
                            }
                            Slider(
                                value: Binding(
                                    get: { min(max(coordinator.farDiopter, minAllowedFar), max(minAllowedFar, coordinator.nearDiopter - 0.1)) },
                                    set: { coordinator.farDiopter = ($0 * 10).rounded() / 10 }
                                ),
                                in: minAllowedFar...max(minAllowedFar + 0.1, coordinator.nearDiopter - 0.1),
                                step: 0.1
                            )
                        }

                        HStack(spacing: 8) {
                            Button("Full to ∞") {
                                coordinator.nearDiopter = min(4.0, maxAllowedNear)
                                coordinator.farDiopter = minAllowedFar
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)

                            Button("Room to ∞") {
                                coordinator.nearDiopter = min(2.0, maxAllowedNear)
                                coordinator.farDiopter = minAllowedFar
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)

                            Button("Tabletop") {
                                coordinator.nearDiopter = min(4.0, maxAllowedNear)
                                coordinator.farDiopter = max(0.5, minAllowedFar)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        }
                    }
                }
            }
            .navigationTitle("Sweep & Camera")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
    }
}

private struct DiagnosticsLogSheet: View {
    @ObservedObject var coordinator: CameraSessionCoordinator
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                Section("LiDAR Depth Telemetry") {
                    if coordinator.captureMode == .singleSession {
                        if let live = coordinator.liveLidarCoverage {
                            LabeledContent(
                                "Live Valid Pixels",
                                value: String(format: "%d / %d (%.1f%%)", live.validCount, live.totalCount, live.validPercentage)
                            )
                            if let minM = live.minMeters, let medM = live.medianMeters {
                                LabeledContent(
                                    "Live Depth (Min / Med)",
                                    value: String(format: "%.2f m / %.2f m", minM, medM)
                                )
                            } else {
                                LabeledContent("Live Depth (Min / Med)", value: "None (all NaN)")
                            }
                            LabeledContent(
                                "Live Low-Range Warning",
                                value: coordinator.isLiveLidarLowCoverage ? "ACTIVE (<15%)" : "Normal"
                            )
                        } else {
                            LabeledContent("Live Valid Pixels", value: "Waiting for depth frames...")
                        }
                    } else {
                        LabeledContent("Live Preview Depth", value: "Inactive in \(coordinator.captureMode.rawValue)")
                    }

                    if let lastCap = coordinator.lastCapturedLidarCoverage {
                        LabeledContent(
                            "Last Capture Valid",
                            value: String(format: "%d / %d (%.1f%%)", lastCap.validCount, lastCap.totalCount, lastCap.validPercentage)
                        )
                        if let minM = lastCap.minMeters, let medM = lastCap.medianMeters {
                            LabeledContent(
                                "Last Capture Depth",
                                value: String(format: "min %.2f m | med %.2f m", minM, medM)
                            )
                        }
                    }

                    Toggle(
                        "Diagnostic: Depth Filtering (isFilteringEnabled)",
                        isOn: Binding(
                            get: { coordinator.isLidarFilteringEnabled },
                            set: { coordinator.setLidarFilteringEnabled($0) }
                        )
                    )
                    Text("Default is OFF (unfiltered raw LiDAR depth). This diagnostic-only toggle updates AVCaptureDepthDataOutput.isFilteringEnabled for subsequent depth callbacks; metadata.json records is_filtered.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }

                if let probe = coordinator.probeDiagnostics {
                    Section("Hardware Capability Probe") {
                        LabeledContent("Locked Mode", value: "\(probe.supportsLockedMode)")
                        LabeledContent("Custom LensPos", value: "\(probe.supportsCustomLensPosition)")
                        LabeledContent("Lens Moved", value: "\(probe.lidarLensPositionMoved)")
                        LabeledContent("Depth Active", value: "\(probe.concurrentDepthActive)")
                        LabeledContent("Selected Mode", value: probe.selectedMode.rawValue)
                        Text(probe.notes)
                            .font(.caption.monospaced())
                    }
                }
                Section("Session Logs") {
                    ForEach(Array(coordinator.logMessages.enumerated()), id: \.offset) { _, line in
                        Text(line)
                            .font(.caption2.monospaced())
                    }
                }
            }
            .navigationTitle("Diagnostics")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                }
            }
        }
    }
}
