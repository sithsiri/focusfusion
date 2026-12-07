# Proposal

## Why

Currently, the capture HUD only lets the user adjust the focal stack frame count (`10–24`), while the focal sweep range is hardcoded to `4.0–0.2 D` (`0.25–5.0 m`) and the camera is hardcoded to `builtInLiDARDepthCamera` (`back_wide`). Stopping at `0.2 D` leaves distant backgrounds slightly out of focus for RGB capture and all-in-focus/refocus rendering, and users have no UI to trade near-field coverage for precision, extend the far bound to infinity (`0.0 D`), or capture focal stacks with other on-board autofocus cameras (such as telephoto or front cameras).

## What Changes

- **Capture UI Controls (`ContentView`)**: Add compact HUD/popover controls allowing the user to configure:
  - **Frame count** (`10–24`, existing stepper integrated with the new sweep controls).
  - **Focal range** (`nearDiopter` and `farDiopter`), including allowing `farDiopter` down to `0.0 D` (optical infinity) so distant detail stays sharp in RGB and all-in-focus outputs, while letting users narrow the range when they want higher precision in a closer band.
  - **Camera selector** listing all on-board cameras that support custom locked lens position (non-fixed-focus), showing whether each camera has a compatible `CalibrationLUT` and/or LiDAR pairing.
- **Infinity (`0.0 D`) Support in Calibration & DfF**:
  - Relax `CalibrationLUT` and `DiopterSchedule` domain validation from `minDiopter > 0` to `minDiopter >= 0` (when `lensPosition(forDiopter: 0.0)` lies within `[uMin, uMax]` or clamped safely to the lens actuator domain).
  - Update Metal DfF depth evaluation so upsampling happens in diopter (`invD`) space before converting `invD -> meters`, avoiding division-by-zero and bilinear bleed; map `invD <= 0` (infinity) to `Float.greatestFiniteMagnitude` and guard downstream depth consumers (`DffDepthBinary`, `DepthMetricsAndPreview`, `FocusRendering`, colormaps) against extreme finite values.
- **Multi-Camera Capture & Per-Camera Calibration Gating**:
  - Allow `CameraSessionCoordinator` to run focal-stack sweeps on any selected non-fixed-focus camera (using `DiopterSchedule` when a compatible LUT exists, or a uniform `lensPosition` sweep when no LUT is present yet, and omitting paired LiDAR when the selected camera is not `builtInLiDARDepthCamera`).
  - Store user-calibrated LUTs per camera (`calibration_lut_<cameraPosition>.json`, keeping `calibration_lut.json` as fallback for `back_wide`).
  - Gate Classical DfF reconstruction on bundles whose `camera_position` lacks a compatible `CalibrationLUT`, surfacing a clear prompt directing the user to calibrate that camera before running DfF (while still allowing focal-stack capture and all-in-focus/refocus rendering).

## Capabilities

### New Capabilities
<!-- None; all changes extend existing capture and DfF capabilities. -->

### Modified Capabilities
- `multimodal-capture`: Add user-configurable near/far diopter range (down to `0.0 D` infinity), frame count (`10–24`), and on-board non-fixed-focus camera selection with LUT-optional focal stack capture.
- `classical-dff`: Support `0.0 D` (infinity) in `CalibrationLUT`, `DiopterSchedule`, and Metal diopter-space upsampling (`Float.greatestFiniteMagnitude` for `0.0 D` meters with safe downstream handling), plus per-camera LUT storage and gating DfF execution when a camera lacks a compatible LUT.

## Impact

- **UI**: `FocusFusionCapture/Views/ContentView.swift`, `FocusFusionCapture/Views/FocusCalibrationView.swift`, `FocusFusionCapture/Views/BundleListView.swift`, `FocusFusionCapture/Views/DepthComparisonView.swift`.
- **Capture**: `FocusFusionCapture/Capture/CameraSessionCoordinator.swift`, `FocusFusionCapture/Capture/DiopterSchedule.swift`, `FocusFusionCapture/Models/SceneBundleMetadata.swift`, `FocusFusionCapture/Models/CaptureModels.swift`.
- **DfF & Calibration**: `FocusFusionCapture/DfF/CalibrationLUT.swift`, `FocusFusionCapture/DfF/MetalDffPipeline.swift`, `FocusFusionCapture/DfF/DffShaders.metal`, `FocusFusionCapture/DfF/DffDepthBinary.swift`, `FocusFusionCapture/DfF/DepthMetricsAndPreview.swift`, `FocusFusionCapture/DfF/FocusRendering.swift`.
- **Resources & Tests**: `FocusFusionCapture/Resources/calibration_lut.json` (domain `min_diopter` if updated or runtime handling), unit tests for `DiopterSchedule`, `CalibrationLUT`, and `MetalDffPipeline`.
