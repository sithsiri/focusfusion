# Design

## Context

`01-capture-hardware-spike` establishes Scene Bundle v1 (reference RGB image, camera metadata, and aligned LiDAR depth), and `02-classical-dff-calibration` computes `dff_depth.bin` (float32 meter depth map) and frees its focal-stack buffers upon completion. On an iPhone 13 Pro (6 GB total device RAM, ~3–3.5 GB practical Jetsam termination ceiling for foreground apps), keeping `AVCaptureSession`, focal-stack textures, and quantized VLM weights resident simultaneously would cause OOM termination.

This change introduces the on-device spatial VQA evaluation loop inside the Scene Bundle workflow: grounding user questions via Set-of-Mark (`[1]`, `[2]`), formatting prompts across `rgb_only`, `visual_colormap`, and `metric_prompt` conditions, running 4-bit `SmolVLM2-500M` in a strictly staged memory lifecycle, and logging hardware telemetry to `ondevice_vlm_runs.json`.

## Goals / Non-Goals

**Goals:**
- Support interactive touch placement and deterministic JSON replay of Set-of-Mark (`[1]`, `[2]`) markers saved in `som_markers.json`, sampling `DfF` and `LiDAR` meter depths over a configurable `patch_radius`.
- Provide deterministic, unit-testable formatters for `rgb_only`, `visual_colormap` (Turbo colormap + min/max meter legend, supporting multi-image or side-by-side single-image composite), and `metric_prompt` (`[1]: 0.84m, [2]: 1.42m`).
- Abstract on-device 4-bit VLM execution behind an `OnDeviceVLMRunner` protocol using `SmolVLM2-500M` via `mlx-swift` as the primary runner. Defer FastVLM until a compatible 4-bit checkpoint/backend is validated.
- Guarantee Jetsam-safe execution via staged buffer teardown before model load, `os_proc_available_memory` preflight checks, and explicit model unload + GPU/Metal cache purge between runs.
- Persist structured hardware telemetry (TTFT, tok/s, total latency, peak `phys_footprint` MB, min `os_proc_available_memory` MB, `ProcessInfo.thermalState`) atomically to `ondevice_vlm_runs.json` in the Scene Bundle.

**Non-Goals:**
- Pure natural-language ungrounded entity resolution or automatic object segmentation (SAM/grounding-DINO) without Set-of-Mark markers.
- Multi-scene batch dataset orchestration or cloud VLM benchmarking (covered by downstream evaluation tooling).
- Simultaneous live camera preview / focal-stack capture while VLM weights are loaded in memory.
- Fine-tuning or on-device training of VLM weights.

## Decisions

### 1. Staged Memory Lifecycle & Explicit Cache Purge
- **Decision**: Enforce an explicit state machine (`Capture/Calibration Idle` -> `Preflight Memory Check` -> `Load VLM` -> `Inference` -> `Unload VLM & Purge Caches`) rather than keeping a warm singleton VLM in memory.
- **Rationale**: On 6 GB iPhone 13 Pro, unloading `AVCaptureSession` and DfF focal-stack buffers before loading 4-bit `SmolVLM2-500M`, then releasing the model container and calling `MLX.Memory.clearCache()` between runs, limits memory fragmentation and cross-run creep toward the ~3–3.5 GB Jetsam ceiling.
- **Alternative Considered**: Lazy caching of loaded VLM weights across capture and inference sessions. Rejected because concurrent capture buffers and model weights risk immediate Jetsam kills on 6 GB devices.

### 2. Unified `OnDeviceVLMRunner` Protocol with SmolVLM2-500M Primary
- **Decision**: Define a single Swift `OnDeviceVLMRunner` protocol accepting formatted image payload(s) (1 or 2 `CGImage`/`CIImage` frames), prompt text, and generation config (`maxTokens`, `temperature`), returning streamed token timestamps (for TTFT and tok/s) and completion metadata. Use `SmolVLM2-500M` with 4-bit weights via `mlx-swift` as the primary runner.
- **Rationale**: The SmolVLM2-500M runner completed single-scene inference and all five condition/source runs on the iPhone 13 Pro with non-empty output and clean unload. The current FastVLM 4-bit MLX checkpoint crashes in module quantization (`Module.update`, key `network`) before inference; FastVLM remains deferred until a compatible checkpoint or backend is validated. The protocol still decouples Set-of-Mark UI, depth formatters, and telemetry from model-specific details, including single-image composites for `visual_colormap`.

### 3. Normalized Set-of-Mark Coordinates & Robust Patch Sampling (`som_markers.json`)
- **Decision**: Store marker positions as normalized `[x, y]` in `[0.0, 1.0]` relative to the reference RGB image dimensions, with an integer `patch_radius` (in reference RGB pixels) and median depth sampling over valid finite positive pixels in both `dff_depth.bin` and the LiDAR depth map (mapped via each depth map's dimensions).
- **Rationale**: Reference RGB, `DfF`, and `LiDAR` depth buffers can differ in pixel resolution. Normalized coordinates guarantee markers align identically across the RGB overlay, the Turbo depth colormap, and replay runs. Median aggregation over valid samples resists single-pixel noise or LiDAR holes without distorting metric grounding.

### 4. Deterministic Depth-Encoding Formatters
- **Decision**: Implement pure-Swift `DepthPromptFormatter` producing an immutable `FormattedVQAInput` for the 5 valid `(condition, depthSource)` pairs:
  - `rgb_only` + `rgb_only`: marked RGB + question.
  - `visual_colormap` + `dff` | `lidar`: marked RGB + Turbo-colorized depth map (with matching `[N]` overlays and min/max meter legend bar) + question; emits either `[markedRGB, turboDepth]` or a single side-by-side composite image depending on runner `supportsMultipleImages` capability.
  - `metric_prompt` + `dff` | `lidar`: marked RGB + compact header/suffix (`Depths (<Source>): [1]: 0.84m, [2]: 1.42m`) + question.
- **Rationale**: Pure formatter functions enable deterministic unit testing of prompt text, colormap bounds, legend rendering, and composite dimensions without loading model weights.

### 5. Hardware Telemetry Sampling & Atomic Scene Bundle Persistence (`ondevice_vlm_runs.json`)
- **Decision**: Sample `task_vm_info.phys_footprint` and `os_proc_available_memory()` pre-load, periodically during decode, and post-unload; record `ProcessInfo.processInfo.thermalState` at start, peak, and end; compute `ttft_ms` at the first emitted token and `decode_tok_per_sec` over post-first tokens; write `ondevice_vlm_runs.json` via temporary-file + atomic rename after every run.
- **Rationale**: Atomic per-run writes ensure benchmark telemetry from earlier conditions is never lost if a heavier model/condition triggers thermal throttling or an OOM abort.

## Risks / Trade-offs

- [Single-image vs. multi-image VLM capability differences] -> Expose `supportsMultipleImages: Bool` on `OnDeviceVLMRunner` and automatically generate a side-by-side composite (`marked RGB | Turbo depth + legend`) for `visual_colormap` when multi-image input is unsupported.
- [6 GB iPhone 13 Pro Jetsam termination during SmolVLM2 inference or `visual_colormap` high-res image encoding] -> Gate model loading on `os_proc_available_memory()`, constrain vision input resolution, use the verified `SmolVLM2-500M` 4-bit primary, subscribe to memory-pressure notifications to abort/purge immediately, and keep repeated-run peak footprint under the measured device ceiling.
- [Thermal throttling skewing latency across back-to-back runs] -> Log pre/peak/post `ProcessInfo.thermalState` in every `ondevice_vlm_runs.json` entry and support configurable cool-down pauses between runs.
- [Mismatched Scene Bundle v1 schema assumptions before `01`/`02` code lands] -> Isolate Scene Bundle file loading behind a lightweight adapter protocol (`SceneBundleV1Input`) reading reference RGB, LiDAR depth, and `dff_depth.bin` so path/header adjustments stay localized.
