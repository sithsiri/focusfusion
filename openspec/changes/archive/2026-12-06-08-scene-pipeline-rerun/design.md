## Context

`FocusFusionCapture` stores each capture as an on-disk `Scene Bundle v1` directory under `Documents/scene_<YYYYMMDD_HHMMSS>_<id>/`. Currently:
- `CameraSessionCoordinator.computeDepthPreview(for:)` guards `MetalDffPipeline.processSceneBundle(at:lut:)` behind `if !FileManager.default.fileExists(atPath: dffURL.path)`, preventing recomputation once `dff_depth.bin` exists.
- `DepthComparisonView` is a passive view over a single `DepthPreviewPackage` without a rerun trigger or `bundleURL`.
- `BundleListView` lacks DfF status indicators, explicit single-scene rerun, and batch rerun controls.
- `ContentView` displays `coordinator.lastDepthPreview` (which is also cleared by `releaseResourcesForVLM()`), with no rerun button.
- `DepthPromptFormatter.resolveMarkerDepthsIfNeeded` preserves `marker.dffDepthM` via `??`, which causes stale `som_markers.json` values to persist into `metric_prompt (DfF)` after `dff_depth.bin` is overwritten.
- `VQAEvaluationView` lists `OnDeviceVLMRunRecord` entries from `ondevice_vlm_runs.json`, but `VLMModelPreset` has no reverse lookup from `modelId`, and there is no one-tap rerun or run comparison UI.

All reruns must run safely within the iPhone 13 Pro 6 GB RAM Jetsam budget (`CaptureBufferReleasing`) and strictly preserve raw capture inputs (`rgb_frames/`, `rgb_reference.png`, `lidar_depth.bin`, `lidar_confidence.bin`, `metadata.json`).

## Goals / Non-Goals

**Goals:**
- Allow explicit single-scene Classical DfF reruns from `BundleListView`, `DepthComparisonView`, and `ContentView` with immediate preview and metric refresh.
- Allow sequential batch Classical DfF reruns across all or selected bundles with live progress, cancellation, per-bundle error isolation, and a summary report.
- Persist derived DfF run metadata (active LUT info, timestamp, latencies, memory snapshot, accuracy metrics) in a separate `dff_run_metadata.json` sidecar without touching `metadata.json`.
- Allow one-tap VLM VQA reruns of prior `VLMRunLogStore` entries and fresh 5-condition evaluations against recomputed `dff_depth.bin` across all 4 `VLMModelPreset` models (`fastVLM0_5B`, `fastVLM1_5B`, `smolVLM2_500M`, `smolVLM2_2_2B`), with fresh marker depth resampling and inline run comparison.
- Guarantee byte-level immutability of all raw capture inputs during DfF and VLM reruns.

**Non-Goals:**
- Re-running or modifying camera capture/sweep hardware settings on existing bundles.
- Changing the `Scene Bundle v1` `metadata.json` schema or modifying Python offline calibration scripts.
- Running VLM and Metal DfF concurrently (staged memory handoff via `CaptureBufferReleasing` remains strictly sequential).

## Decisions

1. **Derived `dff_run_metadata.json` sidecar instead of modifying `metadata.json`**:
   - *Choice*: Introduce `DffRunMetadata` & `DffRunMetadataStore` writing `dff_run_metadata.json` atomically alongside `dff_depth.bin`. Decode optional `createdAtIso8601: String?` on `CalibrationLUT` and record LUT fingerprint (`modelType`, `focusOperator`, `filterMode`, `workingResolution`, `coefficients`, `createdAtIso8601`), run `timestampIso8601`, `DffReconstructionResult` latencies/memory/confidence/fallback count, and optional `DepthComparisonMetrics`.
   - *Rationale*: Preserves strict immutability of `metadata.json` (Requirement 4) and enables `BundleListView` / `DepthComparisonView` / `SoMAnnotationView` / `VLMRunLogStore` to inspect when and with which LUT `dff_depth.bin` was last generated.
   - *Alternative considered*: Embedding DfF run info inside `metadata.json` — rejected because `metadata.json` is a raw capture artifact.

2. **Explicit `forceRerun: Bool` in `CameraSessionCoordinator` + Sequential Batch Runner**:
   - *Choice*: Refactor `computeDepthPreview(for bundle: SavedSceneBundle, forceRerun: Bool = false)` and add `rerunDffBatch(for bundles: [SavedSceneBundle], ...)` (or a dedicated `@MainActor` `DffBatchRerunState` / coordinator method) that checks `!phase.isBusy`, pauses live capture preview buffers if needed or runs sequentially on `Task.detached(priority: .userInitiated)` reusing one `MetalDffPipeline`, writing `dff_depth.bin` + `dff_run_metadata.json` per bundle inside `autoreleasepool` and updating `lastDepthPreview` when `bundle.id == lastSavedBundle?.id || bundle.id == lastDepthPreview?.sceneId`.
   - *Rationale*: Reusing one `MetalDffPipeline` avoids recompiling the 16 `MTLComputePipelineState` objects per scene, while per-scene `DfFScratchContext.releaseAll()` and `autoreleasepool` keep peak footprint bounded for 24-frame stacks on 6 GB devices.

3. **Fresh Depth Resampling via Opt-In Flag + Resample-on-Load**:
   - *Choice*: Add `preferLiveBundleDepths: Bool = false` to `DepthPromptFormatter.format(...)` (defaulting to `false` so existing `OnDeviceVLMTests` assertions with synthetic marker overrides remain untouched). `VQAWorkflowCoordinator.run(...)` and `VQAEvaluationView.refreshFormattedPreview()` pass `preferLiveBundleDepths: true` (or call `bundleInput.resampleMarkers(markers)`), overwriting `dffDepthM` (and filling missing `lidarDepthM`) from the current `dff_depth.bin` on disk. Additionally, `SoMAnnotationViewModel.load()` compares `DffRunMetadataStore` / `dff_depth.bin` timestamp against `som_markers.json`'s `updatedAtIso8601` and resamples stale `dffDepthM` values with a status notice.
   - *Rationale*: Prevents silent stale-depth leaks into `metric_prompt (DfF)` while keeping deterministic unit tests 100% green.

4. **Reverse Model Resolution & Backward-Compatible Lineage in `VLMRunLogStore`**:
   - *Choice*: Add `VLMModelPreset.preset(forModelId:)` and `VLMRunnerFactory.makeRunner(forModelId:)` (matching `VLMModelPreset.allCases` `huggingFaceId`, falling back to `MLXFastVLMRunner(.custom(modelId:))` or `MLXSmolVLM2Runner(.custom(modelId:))` based on model ID). Extend `OnDeviceVLMRunRecord` with optional `maxTokens: Int?`, `parentRunId: String?`, and `dffRunTimestampIso8601: String?` (using `decodeIfPresent` so existing `ondevice_vlm_runs.json` logs remain readable).
   - *Rationale*: Enables one-tap rerun of any historical record in `VQAEvaluationView`—even for custom/older HuggingFace IDs—and lets users compare a rerun directly against its `parentRunId` or across DfF iterations.

5. **Direct VQA Access & Memory Handoff Safety**:
   - *Choice*: Add a direct VQA button/shortcut on `BundleListView` rows (when `som_markers.json` exists, opening `VQAEvaluationView` directly; otherwise opening `SoMAnnotationView`) and a **"Run VQA"** button in `DepthComparisonView`. Both `SoMAnnotationView` and `VQAEvaluationView` accept `onDismissResumeCapture: (() -> Void)?` and invoke `VLMResourceCoordinator` (`CaptureBufferReleasing.releaseResourcesForVLM()`) before loading weights. Also verify `CameraSessionCoordinator.areCaptureAndDffBuffersReleased` accounts for any cached DfF state.

## Risks / Trade-offs

- **RAM pressure during batch DfF while `AVCaptureSession` is active**: Running `MetalDffPipeline.processSceneBundle` on 24-frame PNG stacks while the live camera preview is running could spike memory. *Mitigation*: Stop or pause `AVCaptureSession` during batch DfF rerun (via `releaseResourcesForVLM()`-style stop + `resumeCaptureSessionIfNeeded()` on completion/dismiss) or guard `MetalDffPipeline` teardown strictly per bundle.
- **Unpersisted `som_markers.json` after auto-resample**: If `SoMAnnotationView` auto-resamples stale `dffDepthM` on load without saving, `som_markers.json` on disk would still hold old values until saved; conversely, silently overwriting `som_markers.json` on open might surprise a user inspecting old state. *Mitigation*: Always resample at VQA execution time (`preferLiveBundleDepths: true`), and in `SoMAnnotationView` auto-resample in memory with a clear banner and save when tapping Save or Evaluate VLM.
- **Incompatible `CalibrationLUT` on older bundles**: If `calibration_lut.json` is updated for the same device (`iPhone14,2`, `back_wide`), reruns succeed; if a bundle from a different `machineId` is present on disk, `isCompatible` will reject it cleanly and report the error in single/batch results.
