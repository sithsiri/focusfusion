# Tasks

## 1. Scene Bundle Input & Set-of-Mark Data Model

- [x] 1.1 Define `SceneBundleV1Input` reader for reference RGB image, LiDAR depth map, and `dff_depth.bin` (float32 meters + dimensions), plus `SoMMarker` / `SoMAnnotationSet` `Codable` models for `som_markers.json` (`id`, `normalized_xy`, `patch_radius`, `dff_depth_m`, `lidar_depth_m`). Verify with unit tests that encode/decode `som_markers.json` round-trips and gracefully handle missing depth files.
- [x] 1.2 Implement normalized coordinate mapping and median patch depth sampler over valid positive finite samples within `patch_radius` for both `dff_depth.bin` and LiDAR depth maps, returning `nil` when no valid pixels exist. Verify with unit tests covering differing RGB vs. depth resolutions, NaN/zero/negative pixels, and boundary clamping.
- [x] 1.3 Build `SoMMarkerRenderer` (`CoreGraphics`) to draw high-contrast numbered `[1]`, `[2]`, ... markers onto the reference RGB image and onto depth visualizations. Verify with snapshot/pixel-assertion unit tests checking output image dimensions and non-empty marker pixels at expected coordinates.

## 2. Interactive Set-of-Mark UI & Replay Loader

- [x] 2.1 Implement SwiftUI Set-of-Mark canvas view allowing users to tap to place markers, delete/clear markers with automatic 1-based re-indexing, adjust `patch_radius`, inspect sampled `DfF` vs. `LiDAR` meter readings, and save `som_markers.json` to the Scene Bundle. Verify via UI preview/manual test on sample Scene Bundle showing `som_markers.json` written with valid coordinates and sampled depths.
- [x] 2.2 Add `som_markers.json` loader for deterministic marker replay across runs without manual re-tapping, while keeping ungrounded NL entity resolution out of scope. Verify by reloading a saved `som_markers.json` and confirming identical marker overlays and depth readings.

## 3. Depth-Encoding Formatters

- [x] 3.1 Implement Turbo colormap lookup table (`[0, 1]` -> RGB) and depth-map colorizer with deterministic min/max meter normalization, matching `[N]` marker overlays, and an embedded min/max meter scale legend bar. Verify with unit tests checking legend bounds, NaN/invalid masking, and output dimensions.
- [x] 3.2 Implement `DepthPromptFormatter` supporting `rgb_only`, `visual_colormap` (multi-image pair and side-by-side single-image composite), and `metric_prompt` (`[1]: 0.84m, [2]: 1.42m` from the active depth source), plus validation rejecting invalid `(condition, depthSource)` pairs. Verify with unit tests covering all 5 valid `(condition, depthSource)` combinations, missing depth source errors, and side-by-side composite output.

## 4. Quantized On-Device VLM Runner & Staged Memory Lifecycle

- [x] 4.1 Define `OnDeviceVLMRunner` protocol (capabilities including `supportsMultipleImages`, lifecycle methods `loadModel()`, `generate(...)`, `unloadAndPurgeCaches()`) and `VLMResourceCoordinator` that ensures `AVCaptureSession` and DfF focal-stack buffers are released and `os_proc_available_memory()` exceeds the safety floor before loading weights. Verify with mock-runner unit tests for preflight rejection under low available memory and forced unload/purge on completion or error.
- [x] 4.2 Promote `SmolVLM2-500M` as the default primary 4-bit runner in the VLM factory and evaluation screen, retaining streaming first-token callbacks, explicit cache purge, and memory-pressure handling. Verify repeated load -> infer -> unload cycles on physical iPhone 13 Pro remain below the ~3–3.5 GB Jetsam ceiling.
- [x] 4.3 Implement the `SmolVLM2` 4-bit runner conforming to `OnDeviceVLMRunner` (using side-by-side composite when single-image mode applies). Verify via build check and single-scene smoke run producing non-empty VQA output and clean unload.

## 5. Hardware Telemetry & Scene Bundle Export

- [x] 5.1 Implement `HardwareTelemetryMonitor` capturing TTFT (ms), post-first-token decode speed (tok/s), total latency (ms), Mach `task_vm_info.phys_footprint` (MB), `os_proc_available_memory()` (MB), and `ProcessInfo.processInfo.thermalState` (start/peak/end). Verify with unit tests checking metric calculations and non-zero memory/thermal readings on iOS.
- [x] 5.2 Implement atomic `ondevice_vlm_runs.json` writer appending structured `OnDeviceVLMRunRecord` entries into the Scene Bundle directory, and wire a VQA evaluation screen/trigger to run all 5 condition/source configurations on a marked Scene Bundle. Verify on iPhone 13 Pro by executing all 5 conditions on one Scene Bundle and confirming valid `ondevice_vlm_runs.json` output with all telemetry fields populated and zero Jetsam kills.
