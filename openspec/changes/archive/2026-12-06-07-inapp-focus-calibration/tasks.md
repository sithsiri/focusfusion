## 1. Active Calibration Storage, Schema & Automatic Resolution

- [x] 1.1 Update `FocusFusionCapture/FocusFusionCapture/DfF/CalibrationLUT.swift` to add optional backward-compatible `fitDiagnostics` and `createdAtIso8601` fields matching `python/focusfusion_dff/calibration.py`, plus `userOverrideURL(in:)`, `loadActive(overrideDirectory:)`, `loadActive(machineId:cameraPosition:overrideDirectory:)`, `activeSource(machineId:cameraPosition:overrideDirectory:)`, `saveActive(_:to:)`, and `resetActive(in:)`.
- [x] 1.2 Update `FocusFusionCapture/FocusFusionCapture/Capture/DiopterSchedule.swift` to add `buildActive(frameCount:nearDiopter:farDiopter:machineId:cameraPosition:overrideDirectory:)` and `buildCalibrationSweep(frameCount:uMin:uMax:)` (uniform `lensPosition` sweep without requiring an existing `CalibrationLUT`), while preserving existing `build(..., calibration:)` behavior.
- [x] 1.3 Update `FocusFusionCapture/FocusFusionCapture/DfF/MetalDffPipeline.swift` so `processSceneBundle(at:lut:config:)` accepts an optional `lut: CalibrationLUT? = nil` and automatically resolves `CalibrationLUT.loadActive(machineId:cameraPosition:)` when `lut` is omitted, while retaining explicit `lut:` injection for deterministic tests and candidate previews.
- [x] 1.4 Update `FocusFusionCapture/FocusFusionCapture/Capture/CameraSessionCoordinator.swift` (`executeCapturePipeline()` and `computeDepthPreview(for:)`) to resolve `CalibrationLUT.loadActive(machineId:cameraPosition:)` instead of `CalibrationLUT.loadBundledDefault()`.

## 2. On-Device Breathing Regression & Focus Peak Extraction

- [x] 2.1 Update `FocusFusionCapture/FocusFusionCapture/DfF/FocalStackRegistration.swift` to implement `fitBreathingModel(lensPositions:frameWarps:defaultSlope:)` matching Python `_fit_breathing_model` and expose fitted `(breathingSlope, breathingIntercept)` + valid warp counts on `RegisteredLumaStack`.
- [x] 2.2 Update `FocusFusionCapture/FocusFusionCapture/DfF/DffShaders.metal` (`wtaQuadraticPeak`) and `MetalDffPipeline.swift` to record per-pixel boundary-peak flags (`bestIdx == 0 || bestIdx + 1 >= n`) and expose `extractFocusPeakMaps(at:breathingPrior:config:)` returning `lensPositionMap`, `confidenceMap`, `isBoundaryPeak`, working dimensions, and registration breathing stats, with strict `autoreleasepool` + `DfFScratchContext.releaseAll()` teardown.

## 3. On-Device LiDAR Erosion, Diopter Binning & Robust Curve Fitter

- [x] 3.1 Create `FocusFusionCapture/FocusFusionCapture/DfF/FocusCalibrationFitter.swift` implementing native LiDAR validity + Sobel 3x3 smoothness (`< 0.08 m`) + `5x5` morphological erosion, intrinsics projection to the working RGB grid via `DepthMetricsAndPreview.projectLidarToRGBGrid`, and DfF peak confidence filtering (`>= 0.40`, fallback `>= 0.15` if `< 200` samples, always excluding `isBoundaryPeak`).
- [x] 3.2 Implement `0.10 D` diopter-bin sample balancing (max `1000` samples/bin, deterministic seed), per-band coverage counts (`Near > 2.0 D`, `Mid 0.7–2.0 D`, `Far 0.2–0.7 D`), forward-unbiased Huber IRLS (and RANSAC comparison) affine regression (`1/d = a*u + b`, `a < 0`), and Accelerate-solved Ridge-regularized quadratic regression (`1/d = a*u + b + c*u^2`) with strict negative monotonicity validation and safe `uMin`/`uMax` domain computation.
- [x] 3.3 Implement `computeFitMetrics` (`r2Diopter`, `rmseDiopter`, `rmseMeters`, `absRel`), pooled focus-breathing prior aggregation, and candidate `CalibrationLUT` assembly with full `FitDiagnostics`.

## 4. Calibration Capture Sweep & In-App Guided UI

- [x] 4.1 Add `captureCalibrationBundle(frameCount:)` to `CameraSessionCoordinator.swift` using `DiopterSchedule.buildCalibrationSweep`, AE/AWB lock, `SweepExposurePolicy`, paired LiDAR+reference capture, and `SceneBundleWriter` export without requiring an existing `CalibrationLUT`.
- [x] 4.2 Create `FocusFusionCapture/FocusFusionCapture/Views/FocusCalibrationView.swift` (and view model) with: active LUT status banner, guided Near/Mid/Far target capture controls, saved `Scene Bundle v1` multi-selector, diopter-band coverage summary, affine vs. monotonic quadratic fit runner and diagnostics display, candidate preview (`DepthComparisonView` / before-after error metrics), `Activate Calibration`, `Export LUT` (`ShareSheet`), and `Reset to Bundled Default`.
- [x] 4.3 Wire entry points into `ContentView.swift` (HUD/controls button + active LUT badge) and `BundleListView.swift` (toolbar button), ensuring capture session pause/resume safety, and register new Swift files in `FocusFusionCapture/FocusFusionCapture.xcodeproj/project.pbxproj`.

## 5. Verification, Parity & Automated Tests

- [x] 5.1 Add unit tests in `FocusFusionCapture/FocusFusionCaptureTests/FocusFusionCaptureTests.swift` covering `CalibrationLUT.loadActive()` override/compatibility/fallback/reset, `DiopterSchedule.buildActive(...)` and `buildCalibrationSweep(...)`, and `MetalDffPipeline` automatic active LUT resolution.
- [x] 5.2 Add unit/parity tests in `FocusFusionCapture/FocusFusionCaptureTests/DffPipelineTests.swift` covering focus-breathing slope/intercept regression, LiDAR edge erosion + Sobel smoothness masking, affine vs. monotonic quadratic fitting accuracy and non-monotonic rejection/clamping, and fit diagnostics parity on the bundled test fixture.
- [ ] 5.3 Run `openspec validate "07-inapp-focus-calibration"` and Xcode unit tests (`xcodebuild test` for `FocusFusionCaptureTests`), and verify on-device guided capture, candidate preview, activation (`Documents/calibration_lut.json`), export, and reset.
