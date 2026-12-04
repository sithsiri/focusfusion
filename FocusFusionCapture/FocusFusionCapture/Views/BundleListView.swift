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
    let onRefresh: () -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var sharingBundle: SavedSceneBundle?

    var body: some View {
        NavigationStack {
            List {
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
        }
    }
}
