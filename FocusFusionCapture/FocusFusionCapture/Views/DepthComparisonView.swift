import SwiftUI

struct DepthComparisonView: View {
    @State private var package: DepthPreviewPackage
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
                                    Label("Run VQA", systemImage: "scope")
                                        .frame(maxWidth: .infinity)
                                }
                                .buttonStyle(.bordered)
                                .disabled(isRerunning)
                            }
                        }
                    }

                    HStack(spacing: 10) {
                        depthCard(title: "Classical DfF", image: package.dffColorImage)
                        depthCard(title: "LiDAR (Ref)", image: package.lidarColorImage)
                    }

                    sharedColorbar

                    if let metrics = package.metrics {
                        metricsCard(metrics)
                    } else {
                        Text("No high-confidence LiDAR pixels in [0.25m, 5.0m] for evaluation.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }

                    if package.reconstructionLatencyMs != nil || package.memorySnapshot != nil {
                        runtimeCard
                    }

                    if let rgb = package.rgbImage {
                        VStack(alignment: .leading, spacing: 6) {
                            Text("Reference RGB")
                                .font(.caption.weight(.semibold))
                                .foregroundStyle(.secondary)
                            Image(uiImage: rgb)
                                .resizable()
                                .aspectRatio(contentMode: .fit)
                                .clipShape(RoundedRectangle(cornerRadius: 10))
                        }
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
                .clipShape(RoundedRectangle(cornerRadius: 8))
                .overlay(
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(.secondary.opacity(0.25), lineWidth: 1)
                )
        }
        .frame(maxWidth: .infinity)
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

    private func metricsCard(_ m: DepthComparisonMetrics) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Accuracy vs High-Confidence LiDAR (\(m.validPixelCount) px)")
                .font(.caption.weight(.semibold))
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
