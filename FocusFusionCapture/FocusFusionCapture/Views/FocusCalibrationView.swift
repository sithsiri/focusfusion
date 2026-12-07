import Foundation
import SwiftUI

enum CalibrationModelChoice: String, CaseIterable, Identifiable {
    case auto = "Auto"
    case affine = "Affine (1/d)"
    case quadratic = "Quadratic (1/d)"

    var id: String { rawValue }
}

enum CalibrationTargetBand: String, CaseIterable, Identifiable {
    case near = "Near"
    case mid = "Mid"
    case far = "Far"

    var id: String { rawValue }

    var distanceHint: String {
        switch self {
        case .near: return "~0.75–1.0 m"
        case .mid: return "~1.2–2.0 m"
        case .far: return "~2.5–4.5 m"
        }
    }

    var diopterHint: String {
        switch self {
        case .near: return "1.0–1.4 D"
        case .mid: return "0.5–1.0 D"
        case .far: return "0.2–0.5 D"
        }
    }

    var guidanceText: String {
        switch self {
        case .near: return "Aim 0.75–1.0 m at textured print, wood grain, or objects (stay ≥0.75 m; LiDAR returns NaN closer than ~0.70 m)."
        case .mid: return "Aim 1.2–2.0 m at a textured desk, shelf, or chair."
        case .far: return "Aim 2.5–4.5 m at a textured wall, bookshelf, or doorway."
        }
    }
}

struct SelectableCalibrationBundle: Identifiable, Equatable {
    var id: String { bundle.id }
    let bundle: SavedSceneBundle
    let machineId: String?
    let isCompatible: Bool
    let lidarCoverage: DiopterBandCoverage
    let lidarCoverageDiagnostics: LidarCoverageDiagnostics
}

@MainActor
final class FocusCalibrationViewModel: ObservableObject {
    @Published var availableBundles: [SelectableCalibrationBundle] = []
    @Published var selectedBundleIds: Set<String> = []
    @Published var selectedTargetBand: CalibrationTargetBand = .near
    @Published var capturedTargets: [CalibrationTargetBand: [String]] = [:]

    @Published var isCapturing = false
    @Published var isFitting = false
    @Published var fitProgressText: String?
    @Published var isPreviewing = false

    @Published var fitResult: FocusCalibrationFitResult?
    @Published var modelChoice: CalibrationModelChoice = .auto
    @Published var previewBundleId: String?
    @Published var baselinePreview: DepthPreviewPackage?
    @Published var candidatePreview: DepthPreviewPackage?
    @Published var showDepthComparisonSheet = false

    @Published var statusBanner: String?
    @Published var captureWarning: String?
    @Published var errorMessage: String?
    @Published var exportURL: URL?

    let currentMachineId = DeviceHardwareInfo.readMachineIdentifier()
    let currentCameraPosition = "back_wide"

    var selectedCompatibleBundles: [SelectableCalibrationBundle] {
        availableBundles.filter { $0.isCompatible && selectedBundleIds.contains($0.id) }
    }

    var combinedCoverage: DiopterBandCoverage {
        if let fitResult {
            return fitResult.rawCoverage
        }
        return selectedCompatibleBundles.reduce(.empty) { acc, item in
            acc + item.lidarCoverage
        }
    }

    var selectedCandidateLUT: CalibrationLUT? {
        guard let fitResult else { return nil }
        switch modelChoice {
        case .auto:
            return fitResult.recommendedLUT
        case .affine:
            return fitResult.affineLUT
        case .quadratic:
            return fitResult.quadraticLUT
        }
    }

    var selectedCandidateMetrics: CalibrationLUT.FitDiagnostics? {
        selectedCandidateLUT?.fitDiagnostics
    }

    func loadBundles(from savedBundles: [SavedSceneBundle]) {
        let decoder = JSONDecoder()
        var items: [SelectableCalibrationBundle] = []
        items.reserveCapacity(savedBundles.count)

        for bundle in savedBundles {
            let metaURL = bundle.url.appendingPathComponent("metadata.json")
            var machineId: String?
            var coverage = DiopterBandCoverage.empty
            var lidarDiagnostics = LidarCoverageDiagnostics.empty
            if let data = try? Data(contentsOf: metaURL),
               let meta = try? decoder.decode(SceneBundleMetadata.self, from: data) {
                machineId = meta.device.machineId
                if meta.device.machineId == currentMachineId {
                    let depthURL = bundle.url.appendingPathComponent(meta.lidar.depthFile)
                    let confURL = bundle.url.appendingPathComponent(meta.lidar.confidenceFile)
                    if let depths = try? DffDepthBinary.read(from: depthURL, width: meta.lidar.width, height: meta.lidar.height),
                       let confData = try? Data(contentsOf: confURL) {
                        let confs = [UInt8](confData)
                        lidarDiagnostics = DepthBufferConverter.measureCoverage(
                            depths: depths,
                            confidence: confs
                        )
                        var invDs: [Double] = []
                        invDs.reserveCapacity(depths.count / 2)
                        for i in 0..<min(depths.count, confs.count) {
                            let d = depths[i]
                            if confs[i] >= 2 && d.isFinite && d >= 0.25 && d <= 5.0 {
                                invDs.append(1.0 / Double(d))
                            }
                        }
                        coverage = DiopterBandCoverage.compute(from: invDs)
                    } else if let cached = meta.lidar.coverageDiagnostics {
                        lidarDiagnostics = cached
                    }
                }
            }
            let compatible = (machineId == currentMachineId)
            items.append(
                SelectableCalibrationBundle(
                    bundle: bundle,
                    machineId: machineId,
                    isCompatible: compatible,
                    lidarCoverage: coverage,
                    lidarCoverageDiagnostics: lidarDiagnostics
                )
            )
        }

        self.availableBundles = items
        let compatibleIds = Set(items.filter(\.isCompatible).map(\.id))
        selectedBundleIds = selectedBundleIds.intersection(compatibleIds)
        if previewBundleId == nil || !selectedBundleIds.contains(previewBundleId ?? "") {
            previewBundleId = selectedCompatibleBundles.first?.id
        }
    }

    func toggleBundle(_ id: String) {
        if selectedBundleIds.contains(id) {
            selectedBundleIds.remove(id)
        } else {
            selectedBundleIds.insert(id)
        }
        if previewBundleId == nil || !selectedBundleIds.contains(previewBundleId ?? "") {
            previewBundleId = selectedCompatibleBundles.first?.id
        }
    }

    func selectAllCompatible() {
        selectedBundleIds = Set(availableBundles.filter(\.isCompatible).map(\.id))
        if previewBundleId == nil {
            previewBundleId = selectedCompatibleBundles.first?.id
        }
    }

    func clearSelection() {
        selectedBundleIds.removeAll()
        previewBundleId = nil
    }

    func captureGuidedTarget(coordinator: CameraSessionCoordinator) async {
        guard !isCapturing, !isFitting else { return }
        isCapturing = true
        errorMessage = nil
        captureWarning = nil
        statusBanner = nil
        defer { isCapturing = false }

        do {
            let saved = try await coordinator.captureCalibrationBundle(frameCount: DiopterSchedule.defaultFrameCount)
            loadBundles(from: coordinator.savedBundles)
            selectedBundleIds.insert(saved.id)
            previewBundleId = saved.id
            capturedTargets[selectedTargetBand, default: []].append(saved.id)
            fitResult = nil
            candidatePreview = nil
            baselinePreview = nil

            let capturedDiag = availableBundles.first(where: { $0.id == saved.id })?.lidarCoverageDiagnostics
                ?? coordinator.lastCapturedLidarCoverage
            if let diag = capturedDiag, diag.isCriticallyLow {
                captureWarning = String(
                    format: "Captured %@ yielded only %.1f%% valid LiDAR pixels (%d/%d). Targets closer than ~0.70 m or obstructed sensors return NaN depth — move to ≥0.75 m and recapture.",
                    saved.id,
                    diag.validPercentage,
                    diag.validCount,
                    diag.totalCount
                )
            }
            statusBanner = "Captured \(selectedTargetBand.rawValue) target (\(saved.id))."
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func runCalibrationFit() async {
        let selectedURLs = selectedCompatibleBundles.map(\.bundle.url)
        guard !selectedURLs.isEmpty else {
            errorMessage = FocusCalibrationError.noBundlesSelected.localizedDescription
            return
        }
        guard !isFitting, !isCapturing else { return }

        isFitting = true
        errorMessage = nil
        statusBanner = nil
        candidatePreview = nil
        baselinePreview = nil
        fitProgressText = "Preparing 1/\(selectedURLs.count)..."
        defer {
            isFitting = false
            fitProgressText = nil
        }

        do {
            let result = try await Task.detached(priority: .userInitiated) {
                try FocusCalibrationFitter.fitCalibration(bundleURLs: selectedURLs) { idx, total, sceneId in
                    Task { @MainActor [weak self] in
                        self?.fitProgressText = "Extracting peaks \(idx)/\(total): \(sceneId)"
                    }
                }
            }.value

            self.fitResult = result
            self.modelChoice = .auto
            if previewBundleId == nil {
                previewBundleId = selectedCompatibleBundles.first?.id
            }
            statusBanner = "Calibration fit complete (\(result.recommendedModelType)). Review metrics or preview before activating."
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func runCandidatePreview(coordinator: CameraSessionCoordinator) async {
        guard let candidate = selectedCandidateLUT else {
            errorMessage = "Selected model is non-monotonic; choose Affine or recapture."
            return
        }
        guard let targetBundle = selectedCompatibleBundles.first(where: { $0.id == previewBundleId })?.bundle
                ?? selectedCompatibleBundles.first?.bundle else {
            errorMessage = "Select a bundle to preview."
            return
        }
        guard !isPreviewing, !isCapturing, !isFitting else { return }

        isPreviewing = true
        errorMessage = nil
        defer { isPreviewing = false }

        do {
            let activeLUT = CalibrationLUT.loadActive(
                machineId: currentMachineId,
                cameraPosition: currentCameraPosition
            )
            if let activeLUT {
                baselinePreview = try await coordinator.previewDepth(for: targetBundle, usingCandidateLUT: activeLUT)
            } else {
                baselinePreview = nil
            }
            candidatePreview = try await coordinator.previewDepth(for: targetBundle, usingCandidateLUT: candidate)
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func activateCandidate(coordinator: CameraSessionCoordinator) {
        guard let candidate = selectedCandidateLUT else {
            errorMessage = "Selected curve is non-monotonic and cannot be activated."
            return
        }
        do {
            let savedURL = try CalibrationLUT.saveActive(candidate)
            coordinator.refreshActiveCalibrationStatus()
            errorMessage = nil
            statusBanner = "Activated \(candidate.modelType) in Documents/\(savedURL.lastPathComponent)."
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func exportLUT(_ lut: CalibrationLUT) {
        do {
            let data = try lut.exportData()
            let dest = FileManager.default.temporaryDirectory.appendingPathComponent("calibration_lut_\(lut.cameraPosition).json")
            try data.write(to: dest, options: .atomic)
            exportURL = dest
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func resetToBundledDefault(coordinator: CameraSessionCoordinator) {
        do {
            try CalibrationLUT.resetActive(for: currentCameraPosition)
            coordinator.refreshActiveCalibrationStatus()
            errorMessage = nil
            statusBanner = "Removed user override for \(currentCameraPosition); reverted to bundled default calibration."
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}

private struct ExportableCalibrationFile: Identifiable {
    let id = UUID()
    let url: URL
}

struct FocusCalibrationView: View {
    @ObservedObject var coordinator: CameraSessionCoordinator
    @StateObject private var viewModel = FocusCalibrationViewModel()
    @Environment(\.dismiss) private var dismiss

    private var isCoveredByChildSheet: Bool {
        viewModel.showDepthComparisonSheet || viewModel.exportURL != nil
    }

    private var exportItemBinding: Binding<ExportableCalibrationFile?> {
        Binding(
            get: { viewModel.exportURL.map { ExportableCalibrationFile(url: $0) } },
            set: { newValue in
                if newValue == nil { viewModel.exportURL = nil }
            }
        )
    }

    var body: some View {
        NavigationStack {
            List {
                activeCalibrationSection
                guidedCaptureSection
                savedBundlesSection
                coverageSummarySection
                fitAndDiagnosticsSection
                previewAndActionsSection
            }
            .navigationTitle("Focus Calibration")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                        .disabled(viewModel.isCapturing)
                }
            }
            .task {
                coordinator.refreshSavedBundles()
                coordinator.refreshActiveCalibrationStatus()
                viewModel.loadBundles(from: coordinator.savedBundles)
                await coordinator.resumeCaptureSessionIfNeeded()
            }
            .onChange(of: coordinator.savedBundles) { _, updated in
                viewModel.loadBundles(from: updated)
            }
            .sheet(item: exportItemBinding) { item in
                ShareSheet(activityItems: [item.url])
            }
            .sheet(isPresented: $viewModel.showDepthComparisonSheet) {
                if let pkg = viewModel.candidatePreview {
                    DepthComparisonView(package: pkg)
                }
            }
        }
        .onChange(of: isCoveredByChildSheet) { _, covered in
            coordinator.setPreviewPaused(covered, reason: "calibrationOverlay")
        }
        .onDisappear {
            coordinator.setPreviewPaused(false, reason: "calibrationOverlay")
        }
    }

    // MARK: - Sections

    private var activeCalibrationSection: some View {
        Section("Active Calibration") {
            let source = coordinator.activeCalibrationSource
            let activeLUT = coordinator.activeCalibrationLUT

            HStack {
                Text("Source")
                Spacer()
                Text(source.displayLabel)
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(source == .userOverride ? .green : (source == .bundledDefault ? .blue : .red))
            }

            LabeledContent(
                "Target Lens",
                value: "\(viewModel.currentMachineId) · \(viewModel.currentCameraPosition)"
            )

            if let lut = activeLUT {
                LabeledContent("Model", value: lut.modelType)
                if let range = lut.calibratedDiopterRange {
                    VStack(alignment: .leading, spacing: 3) {
                        Text("Usable Range")
                        Text(
                            String(
                                format: "u [%.2f, %.2f] | %.2f–%.2f D (%.2f–%.2f m)",
                                lut.domain.uMin,
                                lut.domain.uMax,
                                range.lowerBound,
                                range.upperBound,
                                1.0 / range.upperBound,
                                1.0 / range.lowerBound
                            )
                        )
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                    }
                    .padding(.vertical, 2)
                }
                HStack(spacing: 12) {
                    Button {
                        viewModel.exportLUT(lut)
                    } label: {
                        Label("Export Active LUT", systemImage: "square.and.arrow.up")
                            .lineLimit(1)
                            .minimumScaleFactor(0.85)
                    }
                    .buttonStyle(.bordered)

                    if source == .userOverride {
                        Button(role: .destructive) {
                            viewModel.resetToBundledDefault(coordinator: coordinator)
                        } label: {
                            Label("Reset to Default", systemImage: "arrow.counterclockwise")
                                .lineLimit(1)
                                .minimumScaleFactor(0.85)
                        }
                        .buttonStyle(.bordered)
                    }
                }
                .padding(.top, 4)
            } else {
                Text("No compatible calibration found for \(viewModel.currentMachineId). Capture Near, Mid, and Far scenes below to calibrate from scratch.")
                    .font(.caption)
                    .foregroundStyle(.orange)
            }
        }
    }

    private var guidedCaptureSection: some View {
        Section("Guided Target Capture (0.0–1.0 Sweep)") {
            Picker("Distance Band", selection: $viewModel.selectedTargetBand) {
                ForEach(CalibrationTargetBand.allCases) { band in
                    Text(band.rawValue).tag(band)
                }
            }
            .pickerStyle(.segmented)

            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 12) {
                    if coordinator.session.isRunning {
                        CameraPreviewView(session: coordinator.session)
                            .frame(width: 96, height: 128)
                            .clipShape(RoundedRectangle(cornerRadius: 8))
                            .overlay(
                                RoundedRectangle(cornerRadius: 8)
                                    .stroke(.secondary.opacity(0.3), lineWidth: 1)
                            )
                    }

                    VStack(alignment: .leading, spacing: 6) {
                        Text("\(viewModel.selectedTargetBand.rawValue) Target (\(viewModel.selectedTargetBand.diopterHint))")
                            .font(.subheadline.weight(.semibold))
                        Text(viewModel.selectedTargetBand.guidanceText)
                            .font(.caption)
                            .foregroundStyle(.secondary)

                        let count = viewModel.capturedTargets[viewModel.selectedTargetBand]?.count ?? 0
                        if count > 0 {
                            Text("Captured this session: \(count)")
                                .font(.caption2.monospaced())
                                .foregroundStyle(.green)
                        }

                        if coordinator.captureMode == .singleSession && coordinator.isLiveLidarLowCoverage {
                            let pct = coordinator.liveLidarCoverage.map { String(format: "%.0f%%", $0.validPercentage) } ?? "0%"
                            Text("Live LiDAR \(pct) valid — move ≥0.75 m")
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(.orange)
                        }
                    }
                }

                if let warning = viewModel.captureWarning {
                    HStack(alignment: .top, spacing: 6) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .font(.caption)
                            .foregroundStyle(.orange)
                        Text(warning)
                            .font(.caption2)
                            .foregroundStyle(.orange)
                    }
                    .padding(8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(.orange.opacity(0.14), in: RoundedRectangle(cornerRadius: 8))
                }

                Button {
                    Task {
                        await viewModel.captureGuidedTarget(coordinator: coordinator)
                    }
                } label: {
                    HStack {
                        if viewModel.isCapturing {
                            ProgressView()
                                .controlSize(.small)
                            Text(coordinator.phase.statusLabel)
                        } else {
                            Image(systemName: "camera.aperture")
                            Text("Capture \(viewModel.selectedTargetBand.rawValue) Calibration Scene")
                        }
                    }
                    .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(
                    viewModel.isCapturing ||
                    viewModel.isFitting ||
                    coordinator.phase.isBusy ||
                    coordinator.probeDiagnostics == nil
                )

                if coordinator.probeDiagnostics == nil {
                    Text("Camera hardware probe required for live capture. You can still fit using saved bundles below.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            }
        }
    }

    private var savedBundlesSection: some View {
        Section {
            HStack {
                Text("\(viewModel.selectedCompatibleBundles.count) selected")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Button("Select All") {
                    viewModel.selectAllCompatible()
                }
                .font(.caption)
                .buttonStyle(.borderless)

                Button("Clear") {
                    viewModel.clearSelection()
                }
                .font(.caption)
                .buttonStyle(.borderless)
            }

            if viewModel.availableBundles.isEmpty {
                Text("No saved Scene Bundle v1 directories in Documents yet.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                ForEach(viewModel.availableBundles) { item in
                    Button {
                        guard item.isCompatible else { return }
                        viewModel.toggleBundle(item.id)
                    } label: {
                        HStack(spacing: 10) {
                            Image(
                                systemName: viewModel.selectedBundleIds.contains(item.id)
                                    ? "checkmark.circle.fill"
                                    : "circle"
                            )
                            .foregroundStyle(item.isCompatible ? Color.accentColor : Color.secondary.opacity(0.4))

                            VStack(alignment: .leading, spacing: 3) {
                                Text(item.bundle.id)
                                    .font(.caption.monospaced().weight(.semibold))
                                    .foregroundStyle(.primary)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                                HStack(spacing: 6) {
                                    if let count = item.bundle.frameCount {
                                        Text("\(count)f")
                                    }
                                    if let mode = item.bundle.captureMode {
                                        Text(mode.shortDisplayLabel)
                                    }
                                    if !item.isCompatible {
                                        Text("Incompatible (\(item.machineId ?? "unknown"))")
                                            .foregroundStyle(.orange)
                                    } else {
                                        Text("N:\(item.lidarCoverage.nearCount) M:\(item.lidarCoverage.midCount) F:\(item.lidarCoverage.farCount)")
                                        if item.lidarCoverageDiagnostics.isCriticallyLow {
                                            Text(
                                                item.lidarCoverageDiagnostics.validCount == 0
                                                    ? "No LiDAR"
                                                    : String(format: "LiDAR %.1f%%", item.lidarCoverageDiagnostics.validPercentage)
                                            )
                                            .foregroundStyle(.orange)
                                        }
                                    }
                                }
                                .font(.caption.monospaced())
                                .foregroundStyle(.secondary)
                            }
                            Spacer()
                        }
                    }
                    .buttonStyle(.plain)
                    .disabled(!item.isCompatible || viewModel.isFitting)
                }
            }
        } header: {
            Text("Saved Scene Bundles")
        }
    }

    private var coverageSummarySection: some View {
        Section("Diopter-Band Coverage") {
            let cov = viewModel.combinedCoverage
            HStack(spacing: 8) {
                coveragePill(title: "Near 1.0–1.4D", count: cov.nearCount)
                coveragePill(title: "Mid 0.5–1.0D", count: cov.midCount)
                coveragePill(title: "Far 0.2–0.5D", count: cov.farCount)
            }
            if cov.nearCount == 0 || cov.midCount == 0 || cov.farCount == 0 {
                Text("Tip: Capture or select bundles covering all three bands (Near, Mid, Far) for full room-range accuracy.")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var fitAndDiagnosticsSection: some View {
        Section("Curve Fit & Diagnostics") {
            if let statusBanner = viewModel.statusBanner {
                Text(statusBanner)
                    .font(.caption)
                    .foregroundStyle(.green)
            }
            if let errorMessage = viewModel.errorMessage {
                Text(errorMessage)
                    .font(.caption)
                    .foregroundStyle(.red)
            }

            Button {
                Task {
                    await viewModel.runCalibrationFit()
                }
            } label: {
                HStack {
                    if viewModel.isFitting {
                        ProgressView()
                            .controlSize(.small)
                        Text(viewModel.fitProgressText ?? "Fitting calibration...")
                    } else {
                        Image(systemName: "function")
                        Text("Run Calibration Fit (\(viewModel.selectedCompatibleBundles.count) bundles)")
                    }
                }
                .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .disabled(viewModel.selectedCompatibleBundles.isEmpty || viewModel.isFitting || viewModel.isCapturing)

            if let fit = viewModel.fitResult {
                Picker("Model", selection: $viewModel.modelChoice) {
                    ForEach(CalibrationModelChoice.allCases) { choice in
                        Text(choice.rawValue).tag(choice)
                    }
                }
                .pickerStyle(.segmented)

                if let lut = viewModel.selectedCandidateLUT, let diag = lut.fitDiagnostics {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("Selected: \(lut.modelType)")
                                .font(.subheadline.weight(.semibold))
                            Spacer()
                            Text(diag.isMonotonic == true ? "Monotonic ✓" : "Non-Monotonic ✗")
                                .font(.caption.weight(.semibold))
                                .padding(.horizontal, 8)
                                .padding(.vertical, 2)
                                .background(
                                    (diag.isMonotonic == true ? Color.green : Color.red).opacity(0.18),
                                    in: Capsule()
                                )
                                .foregroundStyle(diag.isMonotonic == true ? .green : .red)
                        }

                        if viewModel.modelChoice != .affine && fit.quadraticDomainClamped {
                            Text("Quadratic domain clamped to observed monotonic interval [\(String(format: "%.2f", lut.domain.uMin)), \(String(format: "%.2f", lut.domain.uMax))].")
                                .font(.caption2)
                                .foregroundStyle(.orange)
                        }

                        LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 8) {
                            diagCell("R² (diopters)", String(format: "%.4f", diag.r2Diopter ?? 0))
                            diagCell("RMSE (D)", String(format: "%.4f D", diag.rmseDiopter ?? 0))
                            diagCell("RMSE (m)", String(format: "%.3f m", diag.rmseMeters ?? 0))
                            diagCell("AbsRel", String(format: "%.3f", diag.absRel ?? 0))
                            diagCell(
                                "Samples (Raw/Bal/Filt)",
                                "\(diag.sampleCountRaw ?? 0) / \(diag.sampleCountBalanced ?? 0) / \(diag.sampleCountFiltered ?? 0)"
                            )
                            diagCell(
                                "Usable u Span",
                                String(format: "%.2f–%.2f", lut.domain.uMin, lut.domain.uMax)
                            )
                        }

                        if let range = lut.calibratedDiopterRange {
                            Text(
                                String(
                                    format: "Calibrated Range: %.2f–%.2f D (%.2f–%.2f m) | Breathing: s=%.4f u + %.4f",
                                    range.lowerBound,
                                    range.upperBound,
                                    1.0 / range.upperBound,
                                    1.0 / range.lowerBound,
                                    lut.breathingPrior.slope,
                                    lut.breathingPrior.intercept
                                )
                            )
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                        }
                    }
                    .padding(.vertical, 4)

                    if let huber = diag.huberAffine, let quad = diag.quadraticComparison {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Model Comparison")
                                .font(.caption.weight(.semibold))
                            Text(
                                String(
                                    format: "Affine (Huber): R²=%.4f RMSE_D=%.4f RMSE_m=%.3fm AbsRel=%.3f",
                                    huber.r2Diopter ?? 0,
                                    huber.rmseDiopter ?? 0,
                                    huber.rmseMeters ?? 0,
                                    huber.absRel ?? 0
                                )
                            )
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                            Text(
                                String(
                                    format: "Quadratic (Ridge): R²=%.4f RMSE_D=%.4f RMSE_m=%.3fm AbsRel=%.3f (%@)",
                                    quad.r2Diopter ?? 0,
                                    quad.rmseDiopter ?? 0,
                                    quad.rmseMeters ?? 0,
                                    quad.absRel ?? 0,
                                    fit.quadraticLUT != nil ? "monotonic" : "rejected"
                                )
                            )
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                        }
                    }
                } else {
                    Text("Quadratic curve is non-monotonic over the observed range. Choose Auto or Affine, or capture additional bundles across Near, Mid, and Far.")
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
            }
        }
    }

    @ViewBuilder
    private var previewAndActionsSection: some View {
        if let candidate = viewModel.selectedCandidateLUT {
            Section("Preview & Activation") {
                if viewModel.selectedCompatibleBundles.count > 1 {
                    Picker("Preview Bundle", selection: $viewModel.previewBundleId) {
                        ForEach(viewModel.selectedCompatibleBundles) { item in
                            Text(item.bundle.id).tag(Optional(item.id))
                        }
                    }
                }

                Button {
                    Task {
                        await viewModel.runCandidatePreview(coordinator: coordinator)
                    }
                } label: {
                    HStack {
                        if viewModel.isPreviewing {
                            ProgressView()
                                .controlSize(.small)
                            Text("Running Candidate Preview...")
                        } else {
                            Image(systemName: "square.split.2x1")
                            Text("Preview Candidate Depth")
                        }
                    }
                    .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .disabled(viewModel.isPreviewing || viewModel.isCapturing || viewModel.isFitting)

                if let candPkg = viewModel.candidatePreview, let candM = candPkg.metrics {
                    VStack(alignment: .leading, spacing: 6) {
                        Text(
                            String(
                                format: "Candidate on %@: AbsRel=%.3f | RMSE=%.3fm | delta1=%.1f%%",
                                candPkg.sceneId,
                                candM.absRel,
                                candM.rmseMeters,
                                candM.delta1 * 100.0
                            )
                        )
                        .font(.caption.monospaced())

                        if let baseM = viewModel.baselinePreview?.metrics {
                            let dAbsRel = candM.absRel - baseM.absRel
                            let dRmse = candM.rmseMeters - baseM.rmseMeters
                            Text(
                                String(
                                    format: "Delta vs Active: AbsRel %+.3f | RMSE %+.3fm",
                                    dAbsRel,
                                    dRmse
                                )
                            )
                            .font(.caption2.monospaced())
                            .foregroundStyle(dAbsRel <= 0 ? .green : .orange)
                        }

                        Button("Open Side-by-Side Depth View") {
                            viewModel.showDepthComparisonSheet = true
                        }
                        .font(.caption.weight(.semibold))
                    }
                }

                HStack(spacing: 12) {
                    Button {
                        viewModel.activateCandidate(coordinator: coordinator)
                    } label: {
                        Label("Activate Calibration", systemImage: "checkmark.seal.fill")
                            .lineLimit(1)
                            .minimumScaleFactor(0.85)
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.green)

                    Button {
                        viewModel.exportLUT(candidate)
                    } label: {
                        Label("Export LUT", systemImage: "square.and.arrow.up")
                            .lineLimit(1)
                            .minimumScaleFactor(0.85)
                    }
                    .buttonStyle(.bordered)
                }
            }
        }
    }

    private func coveragePill(title: String, count: Int) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text("\(count)")
                .font(.subheadline.monospaced().weight(.semibold))
                .foregroundStyle(count > 0 ? .green : .orange)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(8)
        .background((count > 0 ? Color.green : Color.orange).opacity(0.12), in: RoundedRectangle(cornerRadius: 8))
    }

    private func diagCell(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.caption.monospaced().weight(.semibold))
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}
