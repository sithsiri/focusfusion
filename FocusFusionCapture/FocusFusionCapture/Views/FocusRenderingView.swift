import SwiftUI
import UIKit

struct FocusRenderingView: View {
    let bundleURL: URL
    @Environment(\.dismiss) private var dismiss
    @State private var inputs: FocusRenderingInputs?
    @State private var allFocus: UIImage?
    @State private var preview: UIImage?
    @State private var fullResolutionExport: UIImage?
    @State private var focusDistance: Float = 1
    @State private var focusRange: Float = 0.15
    @State private var blurStrength: Float = 8
    @State private var isAllFocus = true
    @State private var error: String?
    @State private var loadTask: Task<Void, Never>?
    @State private var renderTask: Task<Void, Never>?
    @State private var exportTask: Task<Void, Never>?
    @State private var isExporting = false

    var body: some View {
        NavigationStack {
            VStack(spacing: 14) {
                if let preview {
                    GeometryReader { proxy in
                        let imageAspect = preview.size.width / preview.size.height
                        let bounds = proxy.size
                        let shownSize = bounds.width / bounds.height > imageAspect
                            ? CGSize(width: bounds.height * imageAspect, height: bounds.height)
                            : CGSize(width: bounds.width, height: bounds.width / imageAspect)
                        let origin = CGPoint(x: (bounds.width - shownSize.width) / 2, y: (bounds.height - shownSize.height) / 2)
                        Image(uiImage: preview).resizable().scaledToFit()
                            .frame(width: bounds.width, height: bounds.height)
                            .contentShape(Rectangle())
                            .onTapGesture { location in
                                let imagePoint = CGPoint(x: location.x - origin.x, y: location.y - origin.y)
                                guard imagePoint.x >= 0, imagePoint.y >= 0,
                                      imagePoint.x <= shownSize.width, imagePoint.y <= shownSize.height,
                                      let inputs, let d = FocusImageRenderer.focusDepth(at: imagePoint, imageSize: shownSize, inputs: inputs) else {
                                    error = "Depth at that point is unavailable or unreliable. Focus distance was kept."
                                    return
                                }
                                focusDistance = d; isAllFocus = false; render()
                            }
                    }.frame(maxHeight: .infinity)
                    Text("Tap photo to focus on a region")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                } else { ProgressView("Loading focus data…").frame(maxHeight: .infinity) }
                if isAllFocus, let inputs, FocusImageRenderer.coverageFraction(inputs) < 0.65 {
                    Text("The captured stack has limited focus coverage. Some regions may remain soft.")
                        .font(.caption).foregroundStyle(.orange).frame(maxWidth: .infinity, alignment: .leading)
                }
                if let error { Text(error).font(.caption).foregroundStyle(.orange).frame(maxWidth: .infinity, alignment: .leading) }
                Picker("Render", selection: $isAllFocus) {
                    Text("All in Focus").tag(true); Text("Refocus").tag(false)
                }.pickerStyle(.segmented).onChange(of: isAllFocus) { _, _ in render() }
                if !isAllFocus {
                    if let inputs {
                        VStack(alignment: .leading, spacing: 8) {
                            sliderHeader(title: "Focus", valueText: String(format: "%.2f m", focusDistance))
                            Slider(value: $focusDistance, in: validDepthRange(inputs), step: 0.01).onChange(of: focusDistance) { _, _ in render() }
                            sliderHeader(title: "Focus range", valueText: String(format: "%.2f m", focusRange))
                            Slider(value: $focusRange, in: 0.03...1.5).onChange(of: focusRange) { _, _ in render() }
                            sliderHeader(title: "Blur strength", valueText: String(format: "%.0f", blurStrength))
                            Slider(value: $blurStrength, in: 0...12, step: 1).onChange(of: blurStrength) { _, _ in render() }
                        }
                    }
                }
                if isAllFocus {
                    if let fullResolutionExport {
                        ShareLink(item: Image(uiImage: fullResolutionExport), preview: SharePreview("All in Focus", image: Image(uiImage: fullResolutionExport))) {
                            Label("Share Full-Resolution Image", systemImage: "square.and.arrow.up")
                        }.buttonStyle(.borderedProminent)
                    } else {
                        Button(action: exportFullResolution) {
                            if isExporting { ProgressView("Rendering full resolution…") }
                            else { Label("Export Full-Resolution Image", systemImage: "square.and.arrow.up") }
                        }.buttonStyle(.borderedProminent).disabled(isExporting || inputs == nil)
                    }
                } else if let preview {
                    ShareLink(item: Image(uiImage: preview), preview: SharePreview("Refocus Preview", image: Image(uiImage: preview))) {
                        Label("Share Refocus Preview", systemImage: "square.and.arrow.up")
                    }.buttonStyle(.borderedProminent)
                }
            }.padding()
                .navigationTitle("Focus Rendering")
                .navigationBarTitleDisplayMode(.inline)
                .toolbar { ToolbarItem(placement: .topBarTrailing) { Button("Done") { dismiss() } } }
                .task { load() }
                .onDisappear { loadTask?.cancel(); renderTask?.cancel(); exportTask?.cancel(); inputs = nil; preview = nil; allFocus = nil; fullResolutionExport = nil }
        }
    }

    private func sliderHeader(title: String, valueText: String) -> some View {
        HStack {
            Text(title)
                .font(.subheadline.weight(.medium))
            Spacer()
            Text(valueText)
                .font(.subheadline.monospacedDigit())
                .foregroundStyle(.secondary)
        }
    }

    private func validDepthRange(_ input: FocusRenderingInputs) -> ClosedRange<Float> {
        let v = input.depth.filter { $0.isFinite && (0.1...20).contains($0) }
        guard let lo=v.min(), let hi=v.max(), hi > lo else { return 0.1...20 }
        return lo...hi
    }
    private func load() {
        loadTask?.cancel()
        loadTask = Task.detached(priority: .userInitiated) {
            do {
                let loaded = try FocusRenderingLoader.load(bundleURL: bundleURL)
                guard !Task.isCancelled else { return }
                let fused = FocusImageRenderer.allInFocus(loaded)
                guard !Task.isCancelled else { return }
                let validDepths=loaded.depth.filter{$0.isFinite && (0.1...20).contains($0)}.sorted()
                let initialDistance=validDepths.isEmpty ? 1 : validDepths[validDepths.count/2]
                await MainActor.run { inputs=loaded; allFocus=fused; focusDistance=initialDistance; preview=fused }
            } catch { await MainActor.run { self.error=error.localizedDescription } }
        }
    }
    private func render() {
        guard let inputs else { return }
        renderTask?.cancel()
        let distance=focusDistance, range=focusRange, strength=blurStrength, renderAllInFocus=isAllFocus
        let outputSize = CGSize(width: min(CGFloat(inputs.width), 1280), height: min(CGFloat(inputs.height), 1280))
        renderTask = Task.detached(priority: .userInitiated) {
            let image = renderAllInFocus ? FocusImageRenderer.allInFocus(inputs, size: outputSize) : FocusImageRenderer.refocus(inputs,distance:distance,range:range,strength:strength,size:outputSize)
            guard !Task.isCancelled else { return }
            await MainActor.run { preview=image }
        }
    }

    private func exportFullResolution() {
        guard let inputs, !isExporting else { return }
        isExporting=true; error=nil
        exportTask=Task.detached(priority:.userInitiated) {
            do {
                let image=try FocusImageRenderer.allInFocusAtSourceResolution(inputs)
                guard !Task.isCancelled else { return }
                await MainActor.run { fullResolutionExport=image; isExporting=false }
            } catch {
                await MainActor.run { self.error=error.localizedDescription; isExporting=false }
            }
        }
    }
}
