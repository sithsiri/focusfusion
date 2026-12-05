import SwiftUI

@main
struct FocusFusionCaptureApp: App {
    private var isRunningTests: Bool {
        ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] != nil
    }

    private var isProfilingDff: Bool {
        #if DEBUG
        return ProcessInfo.processInfo.arguments.contains("--profile-dff-reclaim")
        #else
        return false
        #endif
    }

    var body: some Scene {
        WindowGroup {
            if isRunningTests {
                EmptyView()
            } else if isProfilingDff {
                DffProfileRunnerView()
            } else {
                ContentView()
            }
        }
    }
}

#if DEBUG
private struct DffProfileRunnerView: View {
    @State private var statusText = "Running DfF memory profile..."

    var body: some View {
        Text(statusText)
            .font(.caption.monospaced())
            .padding()
            .task {
                await Task.detached(priority: .userInitiated) {
                    guard let bundle = SceneBundleWriter.listSavedBundles().first,
                          let lut = CalibrationLUT.loadBundledDefault(),
                          let pipeline = try? MetalDffPipeline() else {
                        return
                    }
                    _ = try? pipeline.processSceneBundle(at: bundle.url, lut: lut)
                    let res = try? pipeline.processSceneBundle(at: bundle.url, lut: lut)
                    if let res {
                        print(
                            String(
                                format: "[XCTRACE_DFF] latency=%.1f ms | pre=%.1f peak=%.1f post=%.1f MB",
                                res.latencyMs,
                                res.memorySnapshot.preMB,
                                res.memorySnapshot.peakMB,
                                res.memorySnapshot.postMB
                            )
                        )
                    }
                }.value
                statusText = "Profile complete"
            }
    }
}
#endif
