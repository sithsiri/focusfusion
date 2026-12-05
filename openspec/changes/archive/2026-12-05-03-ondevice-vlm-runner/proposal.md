# Proposal

## Why

Before scaling FocusFusion to a full multi-scene evaluation dataset, we need to verify that an on-device Vision-Language Model (VLM) can execute spatial Visual Question Answering (VQA) conditioned on FocusFusion depth outputs within the 6 GB RAM (~3–3.5 GB Jetsam ceiling) and thermal envelope of an iPhone 13 Pro. Grounding spatial queries with explicit Set-of-Mark (`[1]`, `[2]`) overlays eliminates ungrounded entity-resolution noise and enables controlled comparison across `RGB only`, `DfF`, and `LiDAR` depth inputs under three encoding strategies.

## What Changes

- **Set-of-Mark (`[1]`, `[2]`) UI & Data Model**: Add an interactive touch-to-mark overlay on the reference RGB image (plus JSON load/replay) that renders high-contrast numbered markers `[1]`, `[2]`, ... and exports `som_markers.json` with marker IDs, normalized `[x, y]` coordinates, patch radius, and sampled `DfF` and `LiDAR` depths in meters. Pure natural-language ungrounded entity resolution is explicitly out of scope.
- **Depth-Encoding Formatters**: Add deterministic prompt and visual formatters supporting three conditions across `RGB only`, `DfF`, and `LiDAR`:
  - `rgb_only`: marked RGB image + question.
  - `visual_colormap`: marked RGB + Turbo-colorized depth map (or side-by-side composite for single-image VLMs) with an explicit min/max meter legend + question.
  - `metric_prompt`: marked RGB image + compact structured text grounding (`[1]: 0.84m, [2]: 1.42m` from the active depth source) + question.
- **Quantized On-Device VLM Runner & Staged Memory Lifecycle**: Use `SmolVLM2-500M` 4-bit via `mlx-swift` as the primary on-device runner behind a unified interface, enforcing staged memory handoff (unloading camera session and focal-stack buffers before loading VLM weights, and explicitly unloading weights and purging Metal/framework caches between runs). Defer FastVLM until a compatible 4-bit checkpoint/backend is validated; the current MLX checkpoint crashes during quantization before inference.
- **Hardware Telemetry & Scene Bundle Export**: Record TTFT (ms), decode speed (tok/s), total inference latency (ms), physical memory footprint (`phys_footprint` MB) and available memory (`os_proc_available_memory` MB), and `ProcessInfo.thermalState` into `ondevice_vlm_runs.json` inside the Scene Bundle.

## Capabilities

### New Capabilities
- `ondevice-vlm-vqa`: Interactive and replayable Set-of-Mark (`[1]`, `[2]`) spatial grounding (`som_markers.json`), depth-encoding prompt/image formatters (`rgb_only`, `visual_colormap`, `metric_prompt`), Jetsam-safe staged 4-bit on-device VLM execution, and Scene Bundle telemetry export (`ondevice_vlm_runs.json`).

### Modified Capabilities

## Impact

- **Scene Bundle v1 Artifacts**: Builds on `01-capture-hardware-spike` and `02-classical-dff-calibration` by reading reference RGB, LiDAR depth, and `dff_depth.bin`, and writing `som_markers.json` and `ondevice_vlm_runs.json` into the active Scene Bundle directory.
- **iOS Lifecycle & Memory Budget**: Coordinates capture (`AVCaptureSession`) and DfF buffer teardown prior to VLM weight loading to keep iPhone 13 Pro peak memory safely below the ~3–3.5 GB Jetsam limit.
- **Dependencies & Instrumentation**: Uses the `mlx-swift` 4-bit SmolVLM2 runner and Mach/iOS telemetry (`os_proc_available_memory`, `task_vm_info`, `ProcessInfo.thermalState`). FastVLM integration is deferred pending a compatible checkpoint or backend.
