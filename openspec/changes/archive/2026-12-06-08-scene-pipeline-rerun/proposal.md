## Why

FocusFusion's iOS capture app (`FocusFusionCapture`) already saves complete `Scene Bundle v1` directories (`rgb_frames/`, `rgb_reference.png`, `lidar_depth.bin`, `lidar_confidence.bin`, `metadata.json`) and supports on-device Classical DfF (`MetalDffPipeline`) and on-device VLM VQA (`VQAWorkflowCoordinator`). However, iterating on DfF algorithms, updating `calibration_lut.json`, or re-evaluating VLM prompts on previously captured scenes currently hits three gaps:

1. `CameraSessionCoordinator.computeDepthPreview(for:)` skips `MetalDffPipeline.processSceneBundle(at:lut:)` whenever `dff_depth.bin` already exists on disk, and neither `BundleListView`, `DepthComparisonView`, nor `ContentView` offers a way to explicitly rerun DfF on an existing scene or batch-rerun DfF across saved bundles.
2. When `dff_depth.bin` is recomputed, existing `som_markers.json` caches stale `dff_depth_m` values and `DepthPromptFormatter` preserves non-nil `marker.dffDepthM`, causing downstream `metric_prompt (DfF)` VQA evaluations to consume outdated depth values.
3. `VQAEvaluationView` displays historical `VLMRunLogStore` entries from `ondevice_vlm_runs.json`, but offers no one-tap rerun of prior prompt/model/condition configurations or side-by-side comparison against earlier runs, and `BundleListView` has no direct shortcut to VQA evaluation when `som_markers.json` already exists.

Enabling non-destructive, repeatable on-device reruns of both Classical DfF and VLM VQA directly on saved Scene Bundles eliminates the need to recapture physical scenes when tuning reconstruction, calibration, or VLM prompting.

## What Changes

- **Explicit Single-Scene Classical DfF Rerun & Immediate Refresh**:
  - Add `forceRerun` support to `CameraSessionCoordinator.computeDepthPreview(for:forceRerun:)` so `MetalDffPipeline.processSceneBundle(at:lut:)` executes even when `dff_depth.bin` already exists, atomically overwriting `dff_depth.bin`.
  - Persist derived DfF execution metadata (timestamp, active `CalibrationLUT` metadata/coefficients summary, latency breakdown, memory snapshot, fallback frame count, and LiDAR comparison metrics if available) in a new derived sidecar file `dff_run_metadata.json` without modifying `metadata.json`.
  - Expose explicit single-scene **Rerun DfF** controls in `BundleListView`, `DepthComparisonView`, and `ContentView`'s last-captured preview HUD, immediately refreshing the side-by-side preview (`dffColorImage`, `lidarColorImage`, shared scale), `AbsRel`, `RMSE`, `delta1`, latency, and memory metrics (`MemorySnapshot`).
- **Batch Classical DfF Rerun**:
  - Add multi-select and **"Rerun All" / "Rerun Selected"** batch DfF execution in `BundleListView` backed by sequential execution in `CameraSessionCoordinator` (reusing one `MetalDffPipeline` instance, draining `DfFScratchContext` and frame luma buffers after each scene to protect the 6 GB RAM budget).
  - Support live progress (`completed / total`, active `sceneId`), cancellation, per-bundle error isolation (continuing remaining scenes on failure), and a batch summary report with per-bundle metrics and errors.
- **On-Device VLM VQA Rerun & Fresh Depth Resampling**:
  - Ensure `VQAWorkflowCoordinator`, `SoMAnnotationViewModel`, and `VQAEvaluationView` resample marker depths from the current `dff_depth.bin` on disk before formatting prompts or previews, preventing stale `som_markers.json` values after a DfF rerun while leaving `DepthPromptFormatter` unit-test overrides intact via an explicit opt-in flag.
  - Add one-tap **Rerun** on prior `OnDeviceVLMRunRecord` entries in `VQAEvaluationView` (resolving `modelId` across `VLMModelPreset` `fastVLM0_5B`, `fastVLM1_5B`, `smolVLM2_500M`, `smolVLM2_2_2B` or custom IDs, plus condition, depth source, question, and generation config) and a fresh evaluation flow against recomputed `dff_depth.bin`, while preserving `CaptureBufferReleasing` staged memory handoff.
  - Extend `OnDeviceVLMRunRecord` with optional backward-compatible lineage/config fields (`parent_run_id`, `max_tokens`, `dff_run_timestamp_iso8601`) and add inline run comparison in `VQAEvaluationView` (comparing responses, `metric_summary`, TTFT, decode tok/s, latency, and peak RAM).
  - Add a direct VQA/Rerun VQA entry point from `BundleListView` and `DepthComparisonView` when `som_markers.json` already exists, ensuring `onDismissResumeCapture` fires cleanly.
- **Raw Capture Immutability Guarantee**:
  - Guarantee that `rgb_frames/`, `rgb_reference.png`, `lidar_depth.bin`, `lidar_confidence.bin`, and `metadata.json` are strictly read-only during all DfF and VLM reruns; all rerun outputs are restricted to `dff_depth.bin`, `dff_run_metadata.json`, `som_markers.json`, and `ondevice_vlm_runs.json`.

## Capabilities

### New Capabilities

- None (extends existing `classical-dff` and `ondevice-vlm-vqa` capabilities).

### Modified Capabilities

- `classical-dff`: Add explicit single-scene DfF rerun with UI refresh, sequential batch DfF rerun with progress/cancellation/error reporting, derived `dff_run_metadata.json` sidecar persistence, and raw capture input immutability.
- `ondevice-vlm-vqa`: Add one-tap rerun of logged `VLMRunLogStore` runs across supported VLM presets and depth conditions, fresh `dff_depth.bin` marker depth resampling, optional rerun lineage metadata, inline run comparison, and staged `CaptureBufferReleasing` handoff preservation.

## Impact

- **iOS Capture & UI (`FocusFusionCapture`)**:
  - `FocusFusionCapture/Capture/CameraSessionCoordinator.swift`
  - `FocusFusionCapture/DfF/CalibrationLUT.swift`, `MetalDffPipeline.swift`, `DepthMetricsAndPreview.swift`, and a new `DffRunMetadataStore.swift`
  - `FocusFusionCapture/Models/CaptureModels.swift`
  - `FocusFusionCapture/Views/BundleListView.swift`, `DepthComparisonView.swift`, `ContentView.swift`, `SoMAnnotationView.swift`, `VQAEvaluationView.swift`
  - `FocusFusionCapture/VLM/DepthPromptFormatter.swift`, `VQAWorkflowCoordinator.swift`, `VLMRunLogStore.swift`, `OnDeviceVLMRunner.swift`
- **Tests (`FocusFusionCaptureTests`)**:
  - `DffPipelineTests.swift` and `OnDeviceVLMTests.swift`
- **Compatibility**:
  - Existing `Scene Bundle v1` directories, `calibration_lut.json`, `som_markers.json`, and `ondevice_vlm_runs.json` remain backwards-compatible via optional `Codable` fields (`decodeIfPresent`).
