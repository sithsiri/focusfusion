import SwiftUI
import UIKit

@MainActor
final class SoMAnnotationViewModel: ObservableObject {
    @Published var bundleInput: SceneBundleV1Input?
    @Published var markers: [SoMMarker] = []
    @Published var patchRadius: Int = 16
    @Published var renderedPreview: UIImage?
    @Published var statusMessage: String?
    @Published var errorMessage: String?
    @Published var hasSavedMarkersOnDisk: Bool = false
    @Published var didAutoResampleStaleDfF: Bool = false

    let bundleURL: URL

    init(bundleURL: URL) {
        self.bundleURL = bundleURL
    }

    func load() {
        errorMessage = nil
        didAutoResampleStaleDfF = false
        do {
            let input = try SceneBundleV1Reader.load(bundleURL: bundleURL)
            self.bundleInput = input
            if let saved = try SoMAnnotationStore.load(from: bundleURL) {
                self.patchRadius = saved.defaultPatchRadius
                self.hasSavedMarkersOnDisk = true

                if isDfFNewerThanSoM(saved: saved), let dffMap = input.dffDepth {
                    self.markers = saved.markers.map { marker in
                        let freshDff = DepthPatchSampler.sampleMedianDepth(
                            in: dffMap,
                            normalizedXY: marker.normalizedXY,
                            patchRadius: marker.patchRadius,
                            referenceWidth: input.referenceWidth,
                            referenceHeight: input.referenceHeight
                        )
                        let lidarTarget = input.alignedLidarDepth ?? input.lidarDepth
                        let lidar = marker.lidarDepthM ?? lidarTarget.flatMap {
                            DepthPatchSampler.sampleMedianDepth(
                                in: $0,
                                normalizedXY: marker.normalizedXY,
                                patchRadius: marker.patchRadius,
                                referenceWidth: input.referenceWidth,
                                referenceHeight: input.referenceHeight
                            )
                        }
                        return SoMMarker(
                            id: marker.id,
                            normalizedXY: marker.normalizedXY,
                            patchRadius: marker.patchRadius,
                            dffDepthM: freshDff,
                            lidarDepthM: lidar
                        )
                    }
                    self.didAutoResampleStaleDfF = true
                    self.statusMessage = "Newer DfF output detected; auto-resampled \(saved.markers.count) marker(s) from current dff_depth.bin"
                } else {
                    self.markers = saved.markers
                    self.statusMessage = "Loaded \(saved.markers.count) marker(s) from som_markers.json"
                }
            } else {
                self.markers = []
                self.hasSavedMarkersOnDisk = false
                self.statusMessage = "Tap on the image to place [1], [2], ... markers"
            }
            refreshRenderedPreview()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func isDfFNewerThanSoM(saved: SoMAnnotationSet) -> Bool {
        let (_, dffDate) = DffRunMetadataStore.latestDffTimestamp(in: bundleURL)
        guard let dffDate else { return false }

        let somDate: Date?
        if let parsed = DffRunMetadataStore.parseISO8601Date(saved.updatedAtIso8601) {
            somDate = parsed
        } else {
            let somURL = SoMAnnotationStore.fileURL(in: bundleURL)
            let attrs = try? FileManager.default.attributesOfItem(atPath: somURL.path)
            somDate = attrs?[.modificationDate] as? Date
        }
        guard let somDate else { return false }
        return dffDate > somDate
    }

    func addMarker(atNormalized point: CGPoint) {
        guard let bundleInput else { return }
        let nx = min(max(Double(point.x), 0.0), 1.0)
        let ny = min(max(Double(point.y), 0.0), 1.0)
        let marker = bundleInput.makeMarker(
            id: markers.count + 1,
            normalizedXY: [nx, ny],
            patchRadius: patchRadius
        )
        markers.append(marker)
        statusMessage = "Placed [\(marker.id)] at (\(String(format: "%.2f", nx)), \(String(format: "%.2f", ny)))"
        refreshRenderedPreview()
    }

    func removeMarker(at offsets: IndexSet) {
        markers.remove(atOffsets: offsets)
        markers = SoMAnnotationStore.reindexed(markers)
        refreshRenderedPreview()
    }

    func deleteMarker(id: Int) {
        markers.removeAll { $0.id == id }
        markers = SoMAnnotationStore.reindexed(markers)
        refreshRenderedPreview()
    }

    func clearAll() {
        markers.removeAll()
        statusMessage = "Cleared markers"
        refreshRenderedPreview()
    }

    func resampleAllMarkers() {
        guard let bundleInput else { return }
        markers = bundleInput.resampleMarkers(markers, patchRadius: patchRadius)
        statusMessage = "Resampled depths with patch radius \(patchRadius)px"
        refreshRenderedPreview()
    }

    func saveMarkers() {
        guard let bundleInput else { return }
        errorMessage = nil
        let set = SoMAnnotationSet(
            sceneId: bundleInput.sceneId,
            referenceWidth: bundleInput.referenceWidth,
            referenceHeight: bundleInput.referenceHeight,
            defaultPatchRadius: patchRadius,
            markers: SoMAnnotationStore.reindexed(markers)
        )
        do {
            try SoMAnnotationStore.save(set, to: bundleURL)
            markers = set.markers
            hasSavedMarkersOnDisk = true
            didAutoResampleStaleDfF = false
            statusMessage = "Saved \(set.markers.count) marker(s) to som_markers.json"
            refreshRenderedPreview()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func reloadSavedMarkers() {
        errorMessage = nil
        do {
            guard let saved = try SoMAnnotationStore.load(from: bundleURL) else {
                statusMessage = "No som_markers.json found in bundle"
                hasSavedMarkersOnDisk = false
                return
            }
            markers = saved.markers
            patchRadius = saved.defaultPatchRadius
            hasSavedMarkersOnDisk = true
            statusMessage = "Replayed \(saved.markers.count) marker(s) from som_markers.json"
            refreshRenderedPreview()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func refreshRenderedPreview() {
        guard let bundleInput else { return }
        let cg = SoMMarkerRenderer.render(
            markers: markers,
            onto: bundleInput.referenceRGB,
            referenceWidth: bundleInput.referenceWidth
        )
        renderedPreview = UIImage(cgImage: cg)
    }
}

struct SoMAnnotationView: View {
    @StateObject private var viewModel: SoMAnnotationViewModel
    @State private var showVQASheet = false
    @Environment(\.dismiss) private var dismiss

    private let resourceReleaser: any CaptureBufferReleasing
    private let onDismissResumeCapture: (() -> Void)?

    init(
        bundleURL: URL,
        resourceReleaser: any CaptureBufferReleasing,
        onDismissResumeCapture: (() -> Void)? = nil
    ) {
        _viewModel = StateObject(wrappedValue: SoMAnnotationViewModel(bundleURL: bundleURL))
        self.resourceReleaser = resourceReleaser
        self.onDismissResumeCapture = onDismissResumeCapture
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    if let errorMessage = viewModel.errorMessage {
                        Text(errorMessage)
                            .font(.caption)
                            .foregroundStyle(.red)
                    }

                    if viewModel.didAutoResampleStaleDfF {
                        Label("DfF depth updated since last save — auto-resampled from current dff_depth.bin", systemImage: "arrow.triangle.2.circlepath")
                            .font(.caption)
                            .foregroundStyle(.blue)
                            .padding(8)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(.blue.opacity(0.1), in: RoundedRectangle(cornerRadius: 8))
                    }

                    if let statusMessage = viewModel.statusMessage {
                        Text(statusMessage)
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                    }

                    interactiveCanvas

                    controlsCard

                    markersListCard

                    actionButtons
                }
                .padding(16)
            }
            .navigationTitle("Set-of-Mark VQA")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button("Reload") {
                        viewModel.reloadSavedMarkers()
                    }
                    .disabled(!viewModel.hasSavedMarkersOnDisk)
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") {
                        onDismissResumeCapture?()
                        dismiss()
                    }
                }
            }
            .task {
                viewModel.load()
            }
            .sheet(isPresented: $showVQASheet) {
                if let bundleInput = viewModel.bundleInput {
                    VQAEvaluationView(
                        bundleURL: viewModel.bundleURL,
                        sceneId: bundleInput.sceneId,
                        markers: viewModel.markers,
                        resourceReleaser: resourceReleaser
                    )
                }
            }
        }
    }

    @ViewBuilder
    private var interactiveCanvas: some View {
        if let preview = viewModel.renderedPreview {
            let aspect = max(preview.size.width / max(preview.size.height, 1), 0.1)
            GeometryReader { geo in
                let scale = min(geo.size.width / max(preview.size.width, 1), geo.size.height / max(preview.size.height, 1))
                let imageSize = CGSize(width: preview.size.width * scale, height: preview.size.height * scale)
                let imageOrigin = CGPoint(x: (geo.size.width - imageSize.width) / 2, y: (geo.size.height - imageSize.height) / 2)

                ZStack {
                    Image(uiImage: preview)
                        .resizable()
                        .imageActions(for: preview)
                        .frame(width: imageSize.width, height: imageSize.height)
                        .position(x: imageOrigin.x + imageSize.width / 2, y: imageOrigin.y + imageSize.height / 2)

                    Color.clear
                        .contentShape(Rectangle())
                        .gesture(
                        DragGesture(minimumDistance: 0)
                            .onEnded { value in
                                let x = (value.location.x - imageOrigin.x) / max(imageSize.width, 1)
                                let y = (value.location.y - imageOrigin.y) / max(imageSize.height, 1)
                                guard (0...1).contains(x), (0...1).contains(y) else { return }
                                viewModel.addMarker(atNormalized: CGPoint(x: x, y: y))
                            }
                        )
                }
            }
            .aspectRatio(aspect, contentMode: .fit)
            .clipShape(RoundedRectangle(cornerRadius: 10))
            .overlay(
                RoundedRectangle(cornerRadius: 10)
                    .stroke(.secondary.opacity(0.3), lineWidth: 1)
            )
        } else {
            ProgressView("Loading reference RGB...")
                .frame(maxWidth: .infinity, minHeight: 200)
        }
    }

    private var controlsCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Stepper(value: $viewModel.patchRadius, in: 2...64, step: 2) {
                    Text("Patch Radius: \(viewModel.patchRadius) px")
                        .font(.subheadline.monospaced())
                }
                Button("Resample") {
                    viewModel.resampleAllMarkers()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(viewModel.markers.isEmpty)
            }

            if let input = viewModel.bundleInput {
                HStack(spacing: 12) {
                    Label(
                        input.dffDepth != nil ? "DfF Ready" : "No DfF",
                        systemImage: input.dffDepth != nil ? "checkmark.circle.fill" : "xmark.circle"
                    )
                    .font(.caption)
                    .foregroundStyle(input.dffDepth != nil ? .green : .orange)

                    Label(
                        input.lidarDepth != nil ? "LiDAR Ready" : "No LiDAR",
                        systemImage: input.lidarDepth != nil ? "checkmark.circle.fill" : "xmark.circle"
                    )
                    .font(.caption)
                    .foregroundStyle(input.lidarDepth != nil ? .green : .orange)
                }
            }
        }
        .padding(12)
        .background(.secondary.opacity(0.1), in: RoundedRectangle(cornerRadius: 10))
    }

    private var markersListCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Markers (\(viewModel.markers.count))")
                    .font(.caption.weight(.semibold))
                Spacer()
                if !viewModel.markers.isEmpty {
                    Button("Clear All", role: .destructive) {
                        viewModel.clearAll()
                    }
                    .font(.caption)
                }
            }

            if viewModel.markers.isEmpty {
                Text("No markers placed yet. Tap anywhere on the RGB image above.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                ForEach(viewModel.markers) { marker in
                    HStack(spacing: 10) {
                        Text("[\(marker.id)]")
                            .font(.subheadline.monospaced().weight(.bold))
                            .foregroundStyle(.yellow)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(.black.opacity(0.8), in: RoundedRectangle(cornerRadius: 4))

                        VStack(alignment: .leading, spacing: 2) {
                            Text(
                                String(
                                    format: "xy=(%.3f, %.3f) r=%dpx",
                                    marker.normalizedXY.first ?? 0,
                                    marker.normalizedXY.dropFirst().first ?? 0,
                                    marker.patchRadius
                                )
                            )
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)

                            HStack(spacing: 10) {
                                Text("DfF: \(formatDepth(marker.dffDepthM))")
                                Text("LiDAR: \(formatDepth(marker.lidarDepthM))")
                            }
                            .font(.caption.monospaced())
                        }

                        Spacer()

                        Button(role: .destructive) {
                            viewModel.deleteMarker(id: marker.id)
                        } label: {
                            Image(systemName: "trash")
                                .font(.caption)
                        }
                        .buttonStyle(.borderless)
                    }
                    .padding(.vertical, 4)
                }
            }
        }
        .padding(12)
        .background(.secondary.opacity(0.1), in: RoundedRectangle(cornerRadius: 10))
    }

    private var actionButtons: some View {
        VStack(spacing: 10) {
            HStack(spacing: 12) {
                Button {
                    viewModel.saveMarkers()
                } label: {
                    Label("Save som_markers.json", systemImage: "square.and.arrow.down")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .disabled(viewModel.bundleInput == nil)

                Button {
                    viewModel.saveMarkers()
                    showVQASheet = true
                } label: {
                    Label("Evaluate VLM", systemImage: "cpu")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(viewModel.bundleInput == nil)
            }
        }
    }

    private func formatDepth(_ meters: Double?) -> String {
        guard let meters, meters.isFinite, meters > 0 else {
            return "null"
        }
        return String(format: "%.3fm", meters)
    }
}
