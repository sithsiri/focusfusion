# Tasks

## 1. Infinity (`0.0 D`) Support in CalibrationLUT & DiopterSchedule

- [x] 1.1 Update `CalibrationLUT` (`calibratedDiopterRange`, `decode(from:)`, `saveActive`, and `Resources/calibration_lut.json`) to allow `minDiopter >= 0.0` (while requiring `maxDiopter > minDiopter`), and add unit tests in `FocusFusionCaptureTests` verifying `0.0 D` decoding, range bounds, and `lensPosition(forDiopter: 0.0)` mapping.
- [x] 1.2 Update `DiopterSchedule.build` to accept `farDiopter >= 0.0` (with `nearDiopter > farDiopter`) and verify via unit tests that `0.0 D` schedules cleanly without division-by-zero or clamping above `0.0 D` when covered by the LUT domain.

## 2. Diopter-Space Metal Upsampling & Downstream `Float.greatestFiniteMagnitude` Guards

- [x] 2.1 Update `DffShaders.metal` (`evaluateLutWorking` and `upsampleDepthToFloatBuffer`) and `MetalDffPipeline.swift` so working-resolution LUT evaluation outputs clamped `invD` (`>= 0.0`), `upsampleDepthToFloatBuffer` bilinearly samples `invD` first, and converts `invD <= 0.0` to `Float.greatestFiniteMagnitude` (`FLT_MAX`) at the output pixel; verify via `MetalDffPipeline` unit tests that `0.0 D` pixels produce `Float.greatestFiniteMagnitude` without `NaN` or bleed into finite neighbors.
- [x] 2.2 Update `DffDepthBinary.swift`, `DepthMetricsAndPreview.swift`, and `FocusRendering.swift` to handle `Float.greatestFiniteMagnitude` pixels safely (excluding extreme infinity values from LiDAR error metrics and colormap min/max scaling while keeping them valid for far-infinity rendering/refocus), and verify with unit tests covering mixed finite + `Float.greatestFiniteMagnitude` depth maps.

## 3. Per-Camera LUT Storage & DfF Gating

- [x] 3.1 Update `CalibrationLUT` storage helpers (`userOverrideURL`, `loadUserOverride`, `saveActive`, `loadActive`, `activeSource`) and `FocusCalibrationView` reset/activation flows to store user LUTs per `cameraPosition` (`Documents/calibration_lut_<cameraPosition>.json`, with `Documents/calibration_lut.json` fallback for `back_wide`), and verify with unit tests that saving/resetting one camera's LUT does not overwrite or remove another camera's LUT.
- [x] 3.2 Update `MetalDffPipeline`, `CameraSessionCoordinator`, `BundleListView`, and `DepthComparisonView` to gate Classical DfF depth execution on having a compatible `CalibrationLUT` for the bundle's `(machineId, cameraPosition)` and surface a clear prompt to calibrate that camera first when missing (while keeping all-in-focus/refocus rendering available); verify via unit tests and UI state inspection.

## 4. Non-Fixed-Focus Camera Discovery & Multi-Camera Capture

- [x] 4.1 Add runtime discovery of on-board non-fixed-focus cameras (`isFocusModeSupported(.locked) && isLockingFocusWithCustomLensPositionSupported`) in `CameraSessionCoordinator`, mapping each lens to a stable `cameraPosition` (`back_wide`, `back_telephoto`, `back_ultrawide`, `front_wide`, etc.) and switching live preview/capture sessions cleanly; verify by building for iOS and inspecting discovered device list on device.
- [x] 4.2 Update `CameraSessionCoordinator` and `SceneBundleWriter` so cameras without paired LiDAR or without a compatible `CalibrationLUT` can still capture valid `Scene Bundle v1` directories (using a uniform `lensPosition` sweep when uncalibrated, and omitting `lidar_depth.bin`/`lidar_confidence.bin` when LiDAR is unavailable), and verify saved bundles load cleanly in `BundleListView` and `FocusRendering`.

## 5. Capture HUD UI for Frame Count, Focal Range, and Camera Selection

- [x] 5.1 Redesign `controlsPanel` in `ContentView.swift` to display a compact summary of the active camera, frame count, and diopter/meter range (showing `∞` for `0.0 D`), plus an expandable settings sheet/popover with a camera selector (showing LiDAR and LUT status badges), frame count stepper (`10–24`), and near/far diopter controls (including `0.0 D` / `∞` and quick range presets); verify by building cleanly in Xcode (`xcodebuild`) and testing interactions on physical device.

## 6. Integration Verification

- [x] 6.1 Run the full `FocusFusionCaptureTests` unit test suite via `xcodebuild test` and verify all existing and newly added tests pass.
