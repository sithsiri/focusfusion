## Context

Currently, `CalibrationLUT.swift` only decodes the static `Resources/calibration_lut.json` via `CalibrationLUT.loadBundledDefault()`, and omits the `fit_diagnostics` and `created_at_iso8601` fields produced by `python/focusfusion_dff/calibration.py`. Both `CameraSessionCoordinator.executeCapturePipeline()` and `CameraSessionCoordinator.computeDepthPreview(for:)` call `CalibrationLUT.loadBundledDefault()`, and `executeCapturePipeline()` requires a compatible LUT before it can schedule a focal sweep via `DiopterSchedule.build(...)`. In addition, `FocalStackRegistration.estimateStackWarps(...)` accepts a `breathingPrior` tuple and echoes it back in `RegisteredLumaStack` without fitting `s(u) = slope * u + intercept` from the successfully registered `FrameWarpMatrix.scale` values, and `MetalDffPipeline` discards `lensMapTex` and `confMapTex` after running `evaluateLutWorking` rather than exposing focus-peak maps for calibration sampling.

The iOS app runs on iPhone 13 Pro (6 GB RAM budget) with staged VLM execution, so multi-bundle calibration extraction must process one bundle at a time and release all intermediate Metal/CPU stack allocations between bundles.

## Goals / Non-Goals

**Goals:**
- Allow users to launch Focus Calibration from `ContentView` and `BundleListView` at any idle/ready time.
- Support calibration from newly captured guided Near/Mid/Far scenes, existing saved `Scene Bundle v1` directories, or both, including cold-start devices with no compatible LUT.
- Implement on-device Swift/Metal/Accelerate calibration fitting matching `python/focusfusion_dff/calibration.py` (`sample_paired_calibration_pixels`, `_balance_samples_by_diopter`, forward-unbiased affine regression, regularized quadratic fit + monotonicity validation, `compute_fit_metrics`) and `registration.py` (`_fit_breathing_model`).
- Persist active user calibrations to `Documents/calibration_lut.json`, support preview-before-activate, `ShareSheet` export, and reset to bundled default, and ensure `DiopterSchedule` and `MetalDffPipeline` automatically select the active compatible LUT.

**Non-Goals:**
- Multi-camera calibration beyond `(machineId, cameraPosition)` (e.g., ultra-wide/telephoto sweeps).
- Persistent per-session calibration history store beyond the active `Documents/calibration_lut.json` (individual calibration `Scene Bundle v1` folders remain in `Documents/`).
- Rewriting `DffShaders.metal` core focus/guided-filter math; only minimal boundary-flag output is needed for parity with Python's `~is_boundary_peak` mask.

## Decisions

### 1. Active Calibration Storage & Compatibility Resolution (`CalibrationLUT.swift`)
- **Storage location**: `Documents/calibration_lut.json` (`CalibrationLUT.userOverrideURL(in:)` defaulting to `SceneBundleWriter.documentsDirectory()`). Writes use `Data.write(to:options:.atomic)`.
- **Active resolution API**:
  - `CalibrationLUT.loadActive(overrideDirectory:)` returns the decoded user override if present and valid, else `loadBundledDefault()`.
  - `CalibrationLUT.loadActive(machineId:cameraPosition:overrideDirectory:)` checks the user override first and returns it only if `isCompatible(machineId:cameraPosition:)`; otherwise checks `loadBundledDefault()` for compatibility; otherwise returns `nil`. Also expose `activeSource(machineId:cameraPosition:)` returning `.userOverride`, `.bundledDefault`, or `.none` for UI status display.
  - `saveActive(_:to:)`, `resetActive(in:)`, and `exportData()` manage persistence, deletion, and JSON export.
- **Schema parity**: Add optional `fitDiagnostics: FitDiagnostics?` (or typed `Codable` struct + flexible dictionary fields matching `calibration.py`'s `fit_diagnostics`) and `createdAtIso8601: String?` to `CalibrationLUT` with `decodeIfPresent` so existing unit-test JSON strings (which omit `fit_diagnostics` and `created_at_iso8601`) continue to decode cleanly.

### 2. Automatic Active LUT Pickup in `DiopterSchedule` & `MetalDffPipeline`
- **`DiopterSchedule`**:
  - Keep `DiopterSchedule.build(frameCount:nearDiopter:farDiopter:calibration:)` throwing `calibrationUnavailable` when `calibration == nil` so existing tests remain intact.
  - Add `DiopterSchedule.buildActive(frameCount:nearDiopter:farDiopter:machineId:cameraPosition:overrideDirectory:)` which resolves `CalibrationLUT.loadActive(machineId:cameraPosition:)` and delegates to `build(...)`.
  - Add `DiopterSchedule.buildCalibrationSweep(frameCount:uMin:uMax:)` (default `24` frames, `0.0...1.0`) generating monotonic uniform `lensPosition` steps without requiring an existing `CalibrationLUT`. Note: `targetDiopter` in `DiopterStep` during a raw calibration sweep can carry a nominal estimate (from `loadActive` if available, or `0.0`) while `lensPosition` and `actualLensPosition` record the authoritative actuator positions.
- **`MetalDffPipeline`**:
  - Keep explicit `lut: CalibrationLUT` parameters for deterministic testing and candidate-LUT previews.
  - Add overload / optional `lut: CalibrationLUT? = nil` on `processSceneBundle(at:lut:config:)` so when `lut == nil`, it reads `metadata.json` (`device.machineId`, camera position `"back_wide"`), resolves `CalibrationLUT.loadActive(machineId:cameraPosition:)`, and throws `DffPipelineError.invalidCalibrationDomain` (or missing calibration error) if none is compatible.
- **`CameraSessionCoordinator`**:
  - Update `executeCapturePipeline()` and `computeDepthPreview(for:)` to call `CalibrationLUT.loadActive(machineId:cameraPosition:)` instead of `loadBundledDefault()`.
  - Add `captureCalibrationBundle(frameCount:)` which runs a `buildCalibrationSweep` sweep using the existing AE/AWB lock, `SweepExposurePolicy`, and `SceneBundleWriter.StagingSession`, saving a standard `Scene Bundle v1` and returning it to the calibration workflow without requiring a pre-existing `CalibrationLUT`.

### 3. On-Device Breathing Fit & Focus Peak Extraction
- **Focus-breathing regression (`FocalStackRegistration.swift`)**:
  - Add `fitBreathingModel(lensPositions:frameWarps:defaultSlope:)` matching Python `_fit_breathing_model`: filter `frameWarps` where `!usedFallback`; if `>= 3` valid frames with `max(u) - min(u) > 1e-3`, fit ordinary least squares `s = slope * u + intercept` and accept when `-0.25 <= slope <= 0.10`; else if `>= 1` valid frame, anchor `intercept = median(s) - defaultSlope * median(u)`; else anchor `intercept = 1.0 - defaultSlope * median(u)`. Populate `RegisteredLumaStack.breathingSlope` / `breathingIntercept` with the fitted values when running in calibration/adaptive mode (while keeping existing `breathingPrior` behavior for fixed inference).
- **Focus peak extraction (`DffShaders.metal` + `MetalDffPipeline.swift`)**:
  - In `DffShaders.metal` (`wtaQuadraticPeak`), emit `isBoundary` alongside `conf` via an explicit `boundaryMapTex` (`.r8Uint`/`.r32Float`) so `confMapTex` semantics for inference stay unchanged.
  - Add `MetalDffPipeline.extractFocusPeakMaps(at:breathingPrior:config:)` returning `FocusPeakExtractionResult` (`lensPositionMap: [Float]`, `confidenceMap: [Float]`, `isBoundaryPeak: [Bool]`, `workingWidth`, `workingHeight`, `breathingSlope`, `breathingIntercept`, `validWarpCount`). Run inside `autoreleasepool` with `DfFScratchContext.releaseAll()` so processing N calibration bundles sequentially never retains GPU volumes in RAM.

### 4. On-Device LiDAR Erosion, Sampling & Curve Fitting (`FocusCalibrationFitter.swift`)
- **Native LiDAR erosion & gradient filtering**:
  - Load `lidar_depth.bin`, `lidar_confidence.bin`, and `metadata.json`.
  - Compute native validity mask: `conf >= 2`, `isFinite`, `0.25 <= d <= 5.0`.
  - Compute 3x3 Sobel gradient magnitude `hypot(gx, gy) < 0.08` on native LiDAR depth (replacing non-finite with `0.0` before Sobel, matching `calibration.py`).
  - Erode `valid && smooth` with a `5x5` structuring element (pixel kept iff all `5x5` neighbors are `valid && smooth`).
  - Zero out eroded-away pixels' confidence before calling `DepthMetricsAndPreview.projectLidarToRGBGrid(...)` at `(workW, workH)`.
- **Calibration sample pairing & diopter binning**:
  - Pair eroded projected LiDAR with `FocusPeakExtractionResult` (`!isBoundaryPeak`, `conf >= 0.40`, relaxing to `>= 0.15` if `< 200` samples in that bundle).
  - Pool `(u, invD = 1/d)` across all selected bundles, group into `0.10 D` bins, and deterministically subsample to at most `1000` samples per bin.
- **Curve fitting (Swift + Accelerate)**:
  - **Affine (`model_type = "affine_inv_depth"`, `c = 0`)**: Fit forward Huber IRLS regression `u = alpha * (1/d) + beta` (and optional RANSAC consensus comparison across deterministic sample pairs) so noise on DfF `u` does not attenuate slope; invert via `a = 1 / alpha`, `b = -beta / alpha`, enforcing physical constraint `a < 0`.
  - **Quadratic (`model_type = "quadratic_inv_depth"`)**: Solve Ridge-regularized normal equations `(X^T X + lambda * diag(1, 0, 1)) [a, b, c]^T = X^T y` with `X = [u, 1, u^2]`, `y = 1/d`, `lambda = 1e-2` (unpenalized intercept `b`) via `Double` 3x3 solve.
  - **Usable coverage & monotonicity check**: Evaluate `deriv(u) = a + 2*c*u` on a dense grid over `[0, 1]` and over observed `[uObsMin, uObsMax]`. For quadratic curves, if `deriv(u) < -1e-6` on `[uObsMin, uObsMax]` but turns non-monotonic near `0` or `1`, clamp `[uMin, uMax]` to the largest contiguous monotonic sub-interval containing `[uObsMin, uObsMax]` (or reject quadratic if non-monotonic over the observed range, falling back to affine). Compute `minDiopter`/`maxDiopter` and `minDepthM`/`maxDepthM` consistent with `CalibrationLUT.calibratedDiopterRange`.
  - **Diagnostics**: Compute `r2Diopter`, `rmseDiopter`, `rmseMeters`, `absRel` (using clamped `1/d` for meter metrics, matching `compute_fit_metrics`), `sampleCountRaw`, `sampleCountBalanced`, `uCoverageMin/Max`, `diopterCoverageMin/Max`, `isMonotonic`, `affineMetrics`, `quadraticMetrics`, and `recommendedModelType`.

### 5. Guided Calibration UI & Capture Integration (`FocusCalibrationView.swift`)
- Accessible from a `"Calibrate"` button in `ContentView` (disabled while `coordinator.phase.isBusy`) and from `BundleListView` toolbar.
- Two complementary input modes in one unified flow:
  1. **Guided Capture**: Step prompt cards for **Near (0.3–0.6 m)**, **Mid (1.0–2.0 m)**, and **Far (2.5–4.5 m)** textured targets, triggering `coordinator.captureCalibrationBundle()` and updating live diopter-band coverage pills (`Near > 2.0 D`, `Mid 0.7–2.0 D`, `Far 0.2–0.7 D`).
  2. **Saved Bundles**: Multi-select checklist of compatible `SavedSceneBundle`s from `Documents/`, showing frame count, capture mode, and date.
- **Fit & Diagnostics Panel**:
  - Model picker (`Auto` / `Affine` / `Quadratic`), showing `R^2`, `RMSE_D`, `RMSE_m`, `AbsRel`, raw/balanced sample count, usable `lensPosition` span `[uMin, uMax]`, calibrated diopter/meter range, breathing prior `(slope, intercept)`, and monotonicity badge.
  - **Preview Before Activate**: Re-evaluates `MetalDffPipeline` + `DepthMetricsAndPreview` on a selected bundle using the candidate LUT (without modifying `Documents/calibration_lut.json`), presenting `DepthComparisonView` or before/after `AbsRel`/`RMSE_m` delta.
  - **Actions**: `Activate Calibration` (writes `Documents/calibration_lut.json`), `Export LUT` (`ShareSheet` sharing temporary or active `calibration_lut.json`), `Reset to Bundled Default` (removes `Documents/calibration_lut.json`).

## Risks / Trade-offs

- **[Single-session vs. sequential-handoff calibration captures]** On devices using `.sequentialHandoff`, the focal sweep runs on `builtInWideAngleCamera` and LiDAR runs after handoff, so slight handheld motion between sweep and reference frame is compensated by `FocalStackRegistration`. Guiding the user to hold steady on textured targets mitigates registration residuals.
- **[Quadratic extrapolation outside observed `u`]** Unconstrained quadratics can bend back and become non-monotonic near `u = 0` or `u = 1`. Enforcing Ridge regularization, checking `d(1/d)/du < 0` across a dense grid, and clamping `[uMin, uMax]` to the monotonic observed/safe domain prevents `DiopterSchedule` or `calibratedDiopterRange` failures.
- **[Memory spikes when fitting many bundles]** Processing 5–10 saved 24-frame bundles sequentially could accumulate memory if textures or luma arrays linger. Running each bundle through `extractFocusPeakMaps` inside its own `autoreleasepool` and keeping only downsampled `(u, 1/d)` pairs keeps peak RAM well below the 6 GB ceiling.

## Migration Plan

- No breaking changes to existing `Scene Bundle v1` files or `calibration_lut.json` `schema_version: "1.0"`.
- Existing apps without `Documents/calibration_lut.json` continue using the bundled `Resources/calibration_lut.json` transparently via `CalibrationLUT.loadActive()`.
- Removing `Documents/calibration_lut.json` (via the Reset button) cleanly restores bundled behavior.
