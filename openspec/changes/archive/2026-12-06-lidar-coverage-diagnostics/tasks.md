# Tasks

## 1. Depth Coverage Telemetry & Models

- [x] 1.1 Add `LidarCoverageDiagnostics` (`validCount`, `totalCount`, `validFraction`, `minMeters`, `medianMeters`) and a zero-allocation `DepthBufferConverter.measureCoverage` helper supporting `Float32` and `Float16` depth buffers (`CVPixelBuffer` and converted `[Float]`/`Data`), and verify unit tests in `FocusFusionCaptureTests` pass for all-`NaN`, sparse-edge, and normal depth buffers.
- [x] 1.2 Compute `LidarCoverageDiagnostics` in `DepthMetricsAndPreview.buildPreviewPackage` (attaching it to `DepthPreviewPackage`) and on `CapturedLidarSnapshot` (with optional additive fields on `LidarMetadata`), and verify existing Scene Bundle v1 decoding remains backwards-compatible via unit tests.

## 2. Live Preview & Capture Pipeline Diagnostics

- [x] 2.1 Throttle live `AVDepthData` coverage sampling (~2 Hz, skipped during active sweeps) in `CameraSessionCoordinator.depthDataOutput(_:didOutput:timestamp:connection:)` with 2-sample hysteresis (`< 15%` low-coverage threshold), publishing `liveLidarCoverage` and `isLiveLidarLowCoverage` on `@MainActor`, and verify in `FocusFusionCaptureTests` that hysteresis suppresses single-frame flicker.
- [x] 2.2 Log captured LiDAR coverage stats after `capturePairedLidarAndReference` and publish a non-blocking post-capture warning (`< 5%` valid pixels) in `CameraSessionCoordinator` without failing RGB focal-stack export or DfF execution, plus a diagnostic-only `isLidarFilteringEnabled` toggle (default `false`) for testing `depthOutput.isFilteringEnabled`, verified via unit/integration tests and simulator/device build.

## 3. UI Warnings & Diagnostics Surface

- [x] 3.1 Update `ContentView` to show a non-blocking live LiDAR coverage HUD warning pill/banner when `isLiveLidarLowCoverage` is true (advising `> 0.75 m` target distance or checking for sensor obstruction) and a post-capture warning when the last capture had `< 5%` valid LiDAR pixels; verify `ContentView` builds cleanly.
- [x] 3.2 Update `DepthComparisonView`, `BundleListView`, and `DiagnosticsLogSheet` to display observed valid LiDAR pixel count/percentage, explain the `~0.70 m` floor / specular-edge artifact when `validFraction < 0.05` (or `metrics == nil`), badge missing/low LiDAR bundles in `BundleListView`, and expose live LiDAR stats + the diagnostic `isFilteringEnabled` toggle in `DiagnosticsLogSheet`; verify Xcode build succeeds.

## 4. Calibration Guidance & Diopter Band Alignment

- [x] 4.1 Align `DiopterBandCoverage` in `FocusCalibrationFitter.swift` and `CalibrationTargetBand` hints in `FocusCalibrationView.swift` so Near targets `~0.75–1.0 m` (`1.0–1.4 D`, above the `~0.70 m` `AVCaptureDepthDataOutput` floor) instead of `~0.3–0.6 m` (`> 2.0 D`), warn when a newly captured calibration bundle has `< 5%` valid LiDAR pixels, and update/run `DffPipelineTests` and `FocusFusionCaptureTests` to verify all tests pass.
