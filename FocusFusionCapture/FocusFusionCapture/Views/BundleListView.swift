import SwiftUI
import UIKit

struct ShareSheet: UIViewControllerRepresentable {
    let activityItems: [Any]

    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: activityItems, applicationActivities: nil)
    }

    func updateUIViewController(_ uiViewController: UIActivityViewController, context: Context) {}
}

struct BundleListView: View {
    let bundles: [SavedSceneBundle]
    let resourceReleaser: any CaptureBufferReleasing
    let onRefresh: () -> Void
    let onComputeDepth: (SavedSceneBundle) async throws -> DepthPreviewPackage
    let onResumeCapture: (() -> Void)?
    @Environment(\.dismiss) private var dismiss
    @State private var sharingBundle: SavedSceneBundle?
    @State private var activeDepthPreview: DepthPreviewPackage?
    @State private var activeSoMBundle: SavedSceneBundle?
    @State private var loadingBundleId: String?
    @State private var errorMessage: String?

    var body: some View {
        NavigationStack {
            List {
                if let errorMessage {
                    Text(errorMessage)
                        .font(.caption)
                        .foregroundStyle(.red)
                }
                if bundles.isEmpty {
                    Text("No saved scene_* bundles in Documents yet.")
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(bundles) { bundle in
                        HStack(spacing: 12) {
                            VStack(alignment: .leading, spacing: 4) {
                                Text(bundle.id)
                                    .font(.system(.subheadline, design: .monospaced).weight(.semibold))
                                    .lineLimit(1)
                                HStack(spacing: 8) {
                                    if let mode = bundle.captureMode {
                                        Text(mode.rawValue)
                                            .font(.caption)
                                            .foregroundStyle(.secondary)
                                    }
                                    if let count = bundle.frameCount {
                                        Text("\(count) frames")
                                            .font(.caption)
                                            .foregroundStyle(.secondary)
                                    }
                                }
                            }
                            Spacer()
                            Button {
                                loadingBundleId = bundle.id
                                errorMessage = nil
                                Task {
                                    do {
                                        activeDepthPreview = try await onComputeDepth(bundle)
                                    } catch {
                                        errorMessage = error.localizedDescription
                                    }
                                    loadingBundleId = nil
                                }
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
                            .disabled(loadingBundleId != nil)

                            Button {
                                activeSoMBundle = bundle
                            } label: {
                                Label("VQA", systemImage: "scope")
                                    .labelStyle(.iconOnly)
                            }
                            .buttonStyle(.bordered)

                            Button {
                                sharingBundle = bundle
                            } label: {
                                Label("Share", systemImage: "square.and.arrow.up")
                                    .labelStyle(.iconOnly)
                            }
                            .buttonStyle(.bordered)
                        }
                        .padding(.vertical, 4)
                    }
                }
            }
            .navigationTitle("Scene Bundles")
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button("Refresh") {
                        onRefresh()
                    }
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") {
                        dismiss()
                    }
                }
            }
            .sheet(item: $sharingBundle) { bundle in
                ShareSheet(activityItems: [bundle.url])
            }
            .sheet(item: $activeDepthPreview) { pkg in
                DepthComparisonView(package: pkg)
            }
            .sheet(item: $activeSoMBundle) { bundle in
                SoMAnnotationView(
                    bundleURL: bundle.url,
                    resourceReleaser: resourceReleaser,
                    onDismissResumeCapture: onResumeCapture
                )
            }
        }
    }
}
