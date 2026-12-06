# Change: In-App Focus Calibration Workflow

## Why

FocusFusion currently relies on an offline Python script (`python/focusfusion_dff/calibration.py`) to fit the metric `lensPosition -> 1/d` calibration curve (`calibration_lut.json`) from exported `Scene Bundle v1` captures, and the iOS app only loads the static `Resources/calibration_lut.json` bundled at build time. Recalibrating for unit-to-unit lens variance, calibrating a new `(machineId, cameraPosition)` device, or adopting a monotonic quadratic curve currently requires exporting bundles to a Mac, running Python offline, and rebuilding in Xcode. Moving calibration on-device makes metric DfF self-contained, guided, and immediately verifiable on the phone.

## What Changes

- **Active Calibration Storage & Resolution (`CalibrationLUT`)**: Add `Documents/calibration_lut.json` persistence, `CalibrationLUT.loadActive()` / `CalibrationLUT.loadActive(machineId:cameraPosition:)`, export/share URL helpers, reset-to-bundled-default, and backward-compatible `fit_diagnostics` + `created_at_iso8601` Codable metadata.
- **Automatic Active LUT Selection (`DiopterSchedule`, `MetalDffPipeline`, `CameraSessionCoordinator`)**: Update capture scheduling, live/bundle DfF reconstruction, and depth preview evaluation to automatically resolve the active user calibration when present and compatible with `(machineId, cameraPosition)`, falling back cleanly to the bundled default otherwise.
- **Calibration-Mode Focal Sweep (`DiopterSchedule`, `CameraSessionCoordinator`)**: Support uniform `lensPosition` sweeps across `[0.0, 1.0]` for calibration captures without requiring a pre-existing compatible `CalibrationLUT`, while preserving motion-limited exposure via `SweepExposurePolicy`, AE/AWB lock, and `Scene Bundle v1` export.
- **On-Device Focus Peak, Breathing Prior, and Curve Fitting (`FocalStackRegistration`, `MetalDffPipeline`, `FocusCalibrationFitter`)**:
  - Fit the linear focus-breathing scale prior `s(u) = slope * u + intercept` from valid non-fallback registered frame warps in `FocalStackRegistration` (matching `_fit_breathing_model` in `python/focusfusion_dff/registration.py`).
  - Expose per-pixel continuous `lensPosition`, peak confidence, and boundary-peak flags from `MetalDffPipeline` while preserving strict post-run Metal/CPU buffer reclamation.
  - Erode smooth, high-confidence native LiDAR pixels, project onto the working RGB grid, filter non-boundary high-confidence DfF peaks, balance across diopter bins, and fit both forward-unbiased affine (`huber_unbiased` / `ransac_unbiased`) and regularized monotonic quadratic `1/d` curves using Swift + Accelerate.
  - Compute fit diagnostics (`r2_diopter`, `rmse_diopter`, `rmse_meters`, `abs_rel`, raw/balanced sample counts, calibrated usable `lensPosition` and diopter coverage, and monotonicity check).
- **Guided In-App Focus Calibration UI (`FocusCalibrationView`, `ContentView`, `BundleListView`)**: Add a calibration sheet accessible from the main camera HUD and bundle list supporting guided Near/Mid/Far target capture, selection of existing `Scene Bundle v1` captures on device, diopter-band coverage feedback, affine vs. monotonic quadratic curve comparison and depth preview before activation, activation to `Documents/calibration_lut.json`, `ShareSheet` export, and reset to bundled default.

## Capabilities

### New Capabilities
- None (extends `classical-dff` with on-device calibration capture, fitting, diagnostics, and active LUT management).

### Modified Capabilities
- `classical-dff`: Add requirements for the in-app guided calibration workflow, on-device affine and monotonic quadratic LUT fitting with focus-breathing prior and diagnostics, `Documents/calibration_lut.json` override/export/reset lifecycle, calibration-mode sweeps without a pre-existing LUT, and automatic active compatible LUT resolution in `DiopterSchedule` and `MetalDffPipeline`.

## Impact

- **iOS Capture & DfF Code**: `CalibrationLUT.swift`, `DiopterSchedule.swift`, `FocalStackRegistration.swift`, `MetalDffPipeline.swift`, `DffShaders.metal`, `CameraSessionCoordinator.swift`, `ContentView.swift`, `BundleListView.swift`, plus new `FocusCalibrationFitter.swift` and `FocusCalibrationView.swift`, registered in `FocusFusionCapture.xcodeproj/project.pbxproj`.
- **Unit & Parity Tests**: New XCTest coverage in `FocusFusionCaptureTests` and `DffPipelineTests` verifying `loadActive()` override/fallback/compatibility, calibration sweep scheduling, focus-breathing regression, LiDAR erosion + robust affine/monotonic quadratic fitting parity against Python fixtures, and `DiopterSchedule` / `MetalDffPipeline` automatic active LUT pickup.
- **Python Compatibility**: Emitted `Documents/calibration_lut.json` conforms to `schema_version: "1.0"` and `python/focusfusion_dff/calibration.py` (`CalibrationLUT.from_dict`), keeping exported LUTs interchangeable with the Python evaluation toolkit.
