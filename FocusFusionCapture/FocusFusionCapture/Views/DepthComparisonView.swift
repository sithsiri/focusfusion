import SwiftUI
import UIKit

struct DepthComparisonView: View {
    private enum PreviewPresentation: String, CaseIterable, Identifiable {
        case overlay = "Overlay"
        case sideBySide = "Side by Side"

        var id: String { rawValue }
    }

    @State private var package: DepthPreviewPackage
    @State private var presentation: PreviewPresentation = .overlay
    @State private var dffOpacity = 0.0
    @State private var lidarOpacity = 0.0
    @State private var minDffConfidence = 0.30
    @State private var cachedConfidenceOverlayImage: UIImage?
    let bundleURL: URL?
    let isBusy: Bool
    let onRerunDff: (() async throws -> DepthPreviewPackage)?
    let onOpenVQA: (() -> Void)?

    @State private var isRerunning = false
    @State private var rerunError: String?
    @State private var pendingOpenVQA = false
    @Environment(\.dismiss) private var dismiss

    init(
        package: DepthPreviewPackage,
        bundleURL: URL? = nil,
        isBusy: Bool = false,
        onRerunDff: (() async throws -> DepthPreviewPackage)? = nil,
        onOpenVQA: (() -> Void)? = nil
    ) {
        _package = State(initialValue: package)
        self.bundleURL = bundleURL
        self.isBusy = isBusy
        self.onRerunDff = onRerunDff
        self.onOpenVQA = onOpenVQA
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(package.sceneId)
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                        if let runMeta = package.dffRunMetadata {
                            Text("DfF Run: \(runMeta.timestampIso8601)")
                                .font(.caption2.monospaced())
                                .foregroundStyle(.secondary)
                            Text("LUT: \(runMeta.lutFingerprint.compactSummary)")
                                .font(.caption2.monospaced())
                                .foregroundStyle(.secondary)
                        }
                    }

                    if let rerunError {
                        Text(rerunError)
                            .font(.caption)
                            .foregroundStyle(.red)
                            .padding(10)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(.red.opacity(0.1), in: RoundedRectangle(cornerRadius: 8))
                    }

                    if onRerunDff != nil || onOpenVQA != nil {
                        HStack(spacing: 10) {
                            if let onRerunDff {
                                Button {
                                    guard !isRerunning, !isBusy else { return }
                                    isRerunning = true
                                    rerunError = nil
                                    Task {
                                        do {
                                            package = try await onRerunDff()
                                        } catch {
                                            rerunError = error.localizedDescription
                                        }
                                        isRerunning = false
                                    }
                                } label: {
                                    HStack(spacing: 6) {
                                        if isRerunning {
                                            ProgressView()
                                                .controlSize(.small)
                                        } else {
                                            Image(systemName: "arrow.clockwise")
                                        }
                                        Text(isRerunning ? "Rerunning DfF..." : "Rerun DfF")
                                            .lineLimit(1)
                                            .minimumScaleFactor(0.85)
                                    }
                                    .frame(maxWidth: .infinity)
                                }
                                .buttonStyle(.borderedProminent)
                                .disabled(isRerunning || isBusy)
                            }

                            if onOpenVQA != nil {
                                Button {
                                    pendingOpenVQA = true
                                    dismiss()
                                } label: {
                                    Label("Run VQA", systemImage: "sparkles")
                                        .lineLimit(1)
                                        .minimumScaleFactor(0.85)
                                        .frame(maxWidth: .infinity)
                                }
                                .buttonStyle(.bordered)
                                .disabled(isRerunning)
                            }
                        }
                    }

                    if package.rgbImage != nil {
                        Picker("Depth preview", selection: $presentation) {
                            ForEach(PreviewPresentation.allCases) { option in
                                Text(option.rawValue).tag(option)
                            }
                        }
                        .pickerStyle(.segmented)
                    }

                    if presentation == .overlay, let rgb = package.rgbImage {
                        overlayPreview(reference: rgb)
                        Text("Adjust sliders below to overlay DfF or LiDAR depth.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        opacityControl(
                            title: "DfF opacity",
                            value: $dffOpacity,
                            accessibilityId: "dff-opacity"
                        )
                        if let overlay = package.dffConfidenceOverlay {
                            confidenceControl(overlay: overlay)
                        }
                        opacityControl(
                            title: "LiDAR opacity",
                            value: $lidarOpacity,
                            accessibilityId: "lidar-opacity"
                        )
                    } else {
                        HStack(spacing: 10) {
                            depthCard(title: "Classical DfF", image: package.dffColorImage)
                            depthCard(title: "LiDAR (Ref)", image: package.lidarColorImage)
                        }
                    }

                    sharedColorbar

                    if let cov = package.lidarCoverage, cov.isCriticallyLow || package.metrics == nil {
                        lidarLowCoverageBanner(cov)
                    }

                    if let metrics = package.metrics {
                        metricsCard(metrics)
                    } else if package.lidarCoverage == nil {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("No high-confidence LiDAR pixels in [0.25m, 5.0m] for evaluation.")
                                .font(.caption.weight(.semibold))
                                .foregroundStyle(.orange)
                            Text("Targets closer than ~0.70 m or specular/occluded surfaces produce NaN LiDAR pixels.")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(10)
                        .background(.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 8))
                    }

                    if package.reconstructionLatencyMs != nil || package.memorySnapshot != nil {
                        runtimeCard
                    }

                }
                .padding(16)
            }
            .navigationTitle("DfF vs LiDAR Depth")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                }
            }
            .onAppear {
                refreshConfidenceOverlayImage()
            }
            .onChange(of: minDffConfidence) { _, _ in
                refreshConfidenceOverlayImage()
            }
            .onChange(of: package.dffConfidenceOverlay) { _, _ in
                refreshConfidenceOverlayImage()
            }
            .onChange(of: package.minMeters) { _, _ in
                refreshConfidenceOverlayImage()
            }
            .onChange(of: package.maxMeters) { _, _ in
                refreshConfidenceOverlayImage()
            }
            .onDisappear {
                if pendingOpenVQA {
                    pendingOpenVQA = false
                    onOpenVQA?()
                }
            }
        }
    }

    private func depthCard(title: String, image: UIImage) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title)
                .font(.caption.weight(.semibold))
            Image(uiImage: image)
                .resizable()
                .aspectRatio(contentMode: .fit)
                .imageActions(for: image)
                .clipShape(RoundedRectangle(cornerRadius: 8))
                .overlay(
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(.secondary.opacity(0.25), lineWidth: 1)
                )
        }
        .frame(maxWidth: .infinity)
    }

    private func overlayPreview(reference: UIImage) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Reference RGB + Depth Overlays")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)

            ZStack {
                alignedImage(reference)
                alignedImage(activeDffOverlayImage)
                    .opacity(dffOpacity)
                alignedImage(package.lidarColorImage)
                    .opacity(lidarOpacity)
            }
            .imageActions(for: reference)
            .aspectRatio(package.dffColorImage.size, contentMode: .fit)
            .clipShape(RoundedRectangle(cornerRadius: 10))
            .overlay(
                RoundedRectangle(cornerRadius: 10)
                    .stroke(.secondary.opacity(0.25), lineWidth: 1)
            )
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("Reference RGB with DfF and LiDAR depth overlays")
        }
    }

    private func alignedImage(_ image: UIImage) -> some View {
        Image(uiImage: image)
            .resizable()
            .aspectRatio(contentMode: .fit)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .imageActions(for: image)
    }

    private func opacityControl(
        title: String,
        value: Binding<Double>,
        accessibilityId: String
    ) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(title)
                    .font(.caption.weight(.semibold))
                Spacer()
                Text("\(Int((value.wrappedValue * 100).rounded()))%")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            Slider(value: value, in: 0...1)
                .accessibilityLabel(title)
                .accessibilityIdentifier(accessibilityId)
                .accessibilityValue("\(Int((value.wrappedValue * 100).rounded())) percent")
        }
    }

    private var activeDffOverlayImage: UIImage {
        if let cachedConfidenceOverlayImage {
            return cachedConfidenceOverlayImage
        }
        if let overlay = package.dffConfidenceOverlay {
            return DepthMetricsAndPreview.renderConfidenceMaskedTurboOverlay(
                depth: overlay.depths,
                confidence: overlay.confidences,
                width: overlay.width,
                height: overlay.height,
                vmin: package.minMeters,
                vmax: package.maxMeters,
                minConfidence: Float(minDffConfidence)
            )
        }
        return package.dffColorImage
    }

    private func refreshConfidenceOverlayImage() {
        guard let overlay = package.dffConfidenceOverlay else {
            cachedConfidenceOverlayImage = nil
            return
        }
        cachedConfidenceOverlayImage = DepthMetricsAndPreview.renderConfidenceMaskedTurboOverlay(
            depth: overlay.depths,
            confidence: overlay.confidences,
            width: overlay.width,
            height: overlay.height,
            vmin: package.minMeters,
            vmax: package.maxMeters,
            minConfidence: Float(minDffConfidence)
        )
    }

    private func confidenceControl(overlay: DffConfidenceOverlayData) -> some View {
        let keptPct = Int((overlay.keptFraction(minConfidence: Float(minDffConfidence)) * 100.0).rounded())
        return VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text("Min DfF confidence")
                    .font(.caption.weight(.semibold))
                Spacer()
                Text(String(format: "%.2f · %d%% px", minDffConfidence, keptPct))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            Slider(value: $minDffConfidence, in: 0...0.8, step: 0.05)
                .accessibilityLabel("Min DfF confidence")
                .accessibilityIdentifier("dff-min-confidence")
                .accessibilityValue(String(format: "%.2f, %d percent pixels", minDffConfidence, keptPct))
        }
    }

    private var sharedColorbar: some View {
        let stops: [Color] = stride(from: 0.0, through: 1.0, by: 0.1).map { t in
            let rgb = DepthMetricsAndPreview.turboColor(Float(t))
            return Color(red: Double(rgb.0) / 255.0, green: Double(rgb.1) / 255.0, blue: Double(rgb.2) / 255.0)
        }
        return VStack(spacing: 4) {
            LinearGradient(colors: stops, startPoint: .leading, endPoint: .trailing)
                .frame(height: 14)
                .clipShape(RoundedRectangle(cornerRadius: 4))
            HStack {
                Text(String(format: "%.2f m", package.minMeters))
                Spacer()
                Text(String(format: "%.2f m", 0.5 * (package.minMeters + package.maxMeters)))
                Spacer()
                Text(String(format: "%.2f m", package.maxMeters))
            }
            .font(.caption2.monospaced())
            .foregroundStyle(.secondary)
        }
    }

    private func lidarLowCoverageBanner(_ cov: LidarCoverageDiagnostics) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .foregroundStyle(.orange)
                Text(
                    cov.validCount == 0
                        ? "No Valid LiDAR Depth (0%)"
                        : String(format: "Low LiDAR Coverage (%.1f%%)", cov.validPercentage)
                )
                .font(.caption.weight(.semibold))
                .foregroundStyle(.orange)
            }
            Text(
                String(
                    format: "Observed %d / %d valid LiDAR pixels (%.1f%%)%@.",
                    cov.validCount,
                    cov.totalCount,
                    cov.validPercentage,
                    cov.minMeters.flatMap { minM in
                        cov.medianMeters.map { medM in
                            String(format: " — min %.2f m, median %.2f m", minM, medM)
                        }
                    } ?? ""
                )
            )
            .font(.caption2.monospaced())
            .foregroundStyle(.primary)
            Text("builtInLiDARDepthCamera (AVCaptureDepthDataOutput) has a ~0.70 m minimum depth floor. Targets closer than ~0.70 m or specular/occluded surfaces produce NaN LiDAR pixels (or sparse edge-only artifacts).")
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(.orange.opacity(0.14), in: RoundedRectangle(cornerRadius: 10))
    }

    private func metricsCard(_ m: DepthComparisonMetrics) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Accuracy vs High-Confidence LiDAR (\(m.validPixelCount) px)")
                    .font(.caption.weight(.semibold))
                Spacer()
                if let cov = package.lidarCoverage, !cov.isCriticallyLow {
                    Text(String(format: "LiDAR %.1f%% (%d/%d)", cov.validPercentage, cov.validCount, cov.totalCount))
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                }
            }
            LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 8) {
                metricCell(label: "AbsRel", value: String(format: "%.3f", m.absRel))
                metricCell(label: "RMSE", value: String(format: "%.3f m", m.rmseMeters))
                metricCell(label: "delta < 1.25", value: String(format: "%.1f%%", m.delta1 * 100.0))
                metricCell(
                    label: "Median (DfF / LiDAR)",
                    value: String(format: "%.2f / %.2f m", m.dffMedianMeters, m.lidarMedianMeters)
                )
            }
        }
        .padding(12)
        .background(.secondary.opacity(0.1), in: RoundedRectangle(cornerRadius: 10))
    }

    private var runtimeCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("On-Device Performance & Memory Hygiene")
                .font(.caption.weight(.semibold))
            if let ms = package.reconstructionLatencyMs {
                Text(String(format: "DfF Latency: %.1f ms", ms))
                    .font(.caption.monospaced())
            }
            if let mem = package.memorySnapshot {
                Text(String(format: "RAM Pre: %.1f MB | Peak: %.1f MB | Post-Release: %.1f MB", mem.preMB, mem.peakMB, mem.postMB))
                    .font(.caption.monospaced())
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(.secondary.opacity(0.1), in: RoundedRectangle(cornerRadius: 10))
    }

    private func metricCell(label: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.subheadline.monospaced().weight(.semibold))
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}
