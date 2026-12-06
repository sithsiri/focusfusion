# classical-dff Delta Specification

## MODIFIED Requirements

### Requirement: Metric Lens-Position Calibration from Paired LiDAR
The system SHALL fit a reciprocal-distance (`1/d`) metric calibration curve mapping continuous `lensPosition` to distance in meters using paired high-confidence LiDAR depth samples from Scene Bundle v1 captures—both in the offline Python pipeline and on-device in Swift/Metal/Accelerate—and SHALL persist the fitted model, focus-breathing scale prior, usable domain, and diagnostics in `calibration_lut.json`.

#### Scenario: Calibration fit filters noisy LiDAR samples and writes calibration_lut.json
- **WHEN** calibration runs over one or more Scene Bundle v1 captures containing `lidar_depth.bin` and `lidar_confidence.bin`
- **THEN** the system selects pixels with high LiDAR confidence, valid LiDAR range, low native LiDAR depth gradient, morphological edge erosion, non-boundary DfF peaks, and high DfF peak confidence, balances samples across diopter bins, fits a robust `1/d` vs. `lensPosition` curve, and writes the curve parameters, lens identifier, focus-breathing prior, and fit residual metrics to `calibration_lut.json`

#### Scenario: On-device fitter evaluates affine and monotonic quadratic curves with diagnostics
- **WHEN** on-device calibration fitting runs over selected Scene Bundle v1 captures
- **THEN** the system extracts focus-peak `lensPosition`, confidence, and boundary flags from the DfF pipeline, fits a linear focus-breathing scale prior `s(u) = slope * u + intercept` from valid registered frame warps, fits both a forward-unbiased affine `1/d` curve (`c = 0`) and a regularized quadratic `1/d` curve (`a*u + b + c*u^2`), verifies strict negative monotonicity (`d(1/d)/du < 0`) across the calibrated `lensPosition` interval, and reports `R^2` in diopters, `RMSE_D`, `RMSE_m`, `AbsRel`, raw and balanced sample counts, calibrated usable `lensPosition` and diopter coverage, and the monotonicity check result

### Requirement: Standalone Metric DfF Depth Export
At inference time, the system MUST map continuous `lensPosition` estimates to metric depth in meters using the active compatible `CalibrationLUT` (`Documents/calibration_lut.json` when present and compatible with `(machineId, cameraPosition)`, otherwise the bundled `Resources/calibration_lut.json`) without requiring LiDAR input, and SHALL export `dff_depth.bin` as a float32 meter array aligned to the reference RGB frame.

#### Scenario: Inference produces dff_depth.bin without LiDAR
- **WHEN** a compatible `calibration_lut.json` is loaded for the active camera lens and a focal stack is processed
- **THEN** the system outputs `dff_depth.bin` containing row-major float32 depth values in meters aligned to the reference RGB frame without reading `lidar_depth.bin`

#### Scenario: MetalDffPipeline automatically uses active user calibration when compatible
- **WHEN** `Documents/calibration_lut.json` exists and matches the bundle's `(machineId, cameraPosition)` and `MetalDffPipeline` runs without an explicit override LUT
- **THEN** `MetalDffPipeline` automatically evaluates the user-calibrated LUT instead of the bundled default

#### Scenario: Incompatible or corrupt user calibration falls back to bundled default
- **WHEN** `Documents/calibration_lut.json` is corrupt or targets a different `(machineId, cameraPosition)` than the active camera or bundle
- **THEN** the system ignores the incompatible user override and falls back to the bundled `calibration_lut.json` if compatible, or reports an incompatible/missing calibration error

### Requirement: Calibrated Focal Sweep Scheduling
The system MUST schedule inference focus samples within the active camera's calibrated usable lens-position interval using the active compatible calibration (`Documents/calibration_lut.json` when present and compatible with `(machineId, cameraPosition)`, otherwise the bundled default), mapping requested reciprocal-distance samples without extrapolating beyond that interval. The default stack SHALL contain 24 frames, and supported stack sizes SHALL range from 10 through 24 frames. For calibration captures, the system SHALL additionally support scheduling uniform `lensPosition` sweeps across the lens actuator range without requiring an existing `CalibrationLUT`.

#### Scenario: Room-range sweep uses the calibrated lens interval
- **WHEN** a user requests a distance range covered by the active compatible camera calibration
- **THEN** the system resolves `CalibrationLUT.loadActive(machineId:cameraPosition:)`, maps samples uniformly in reciprocal distance to monotonic lens positions inside the calibrated interval, and captures the configured number of frames without spending steps outside the requested range

#### Scenario: Requested range exceeds calibrated coverage
- **WHEN** a requested distance range cannot be represented within the active camera's calibrated lens-position interval
- **THEN** the system does not extrapolate the calibration and reports the supported range or clamps the schedule to calibrated coverage

#### Scenario: Maximum supported focal stack is processed
- **WHEN** a 24-frame focal stack is captured
- **THEN** every frame is retained, registered, and processed as a distinct focus slice without truncation

#### Scenario: Calibration capture sweeps lens positions without an existing LUT
- **WHEN** the user initiates a calibration scene capture on a device with no compatible `CalibrationLUT` (or while recalibrating from scratch)
- **THEN** the system schedules a uniform sweep across the lens-position domain `[0.0, 1.0]` with motion-limited exposure and locked AE/AWB, captures the paired LiDAR + reference RGB snapshot, and saves a valid `Scene Bundle v1`

## ADDED Requirements

### Requirement: In-App Focus Calibration Workflow
The iOS app SHALL provide an in-app Focus Calibration workflow accessible directly from the app UI whenever the capture pipeline is not busy, enabling users to calibrate from newly captured guided focal-sweep + LiDAR scenes, existing saved `Scene Bundle v1` captures on device, or a combination of both without external Python tooling.

#### Scenario: User launches calibration workflow from app UI
- **WHEN** the user opens Focus Calibration from the main camera view or bundle list
- **THEN** the app presents the current active calibration summary (source, model type, `(machineId, cameraPosition)`, and usable range), a guided capture workflow for Near (~0.3–0.6 m), Mid (~1.0–2.0 m), and Far (~2.5–4.5 m) textured targets, and a selectable list of compatible saved `Scene Bundle v1` captures on device

#### Scenario: Guided calibration capture reports diopter-band coverage
- **WHEN** the user captures or selects one or more calibration bundles
- **THEN** the calibration workflow summarizes valid sample counts across Near (`> 2.0 D`), Mid (`0.7–2.0 D`), and Far (`0.2–0.7 D`) distance bands so the user can capture missing depth ranges before fitting or proceed with fitting

### Requirement: Active Calibration Storage, Preview, Export, and Reset
The system SHALL support previewing candidate calibration fit diagnostics and depth reconstruction results before activation, activating a calibrated `CalibrationLUT` in `Documents/calibration_lut.json` so `CalibrationLUT.loadActive()` overrides the bundled `Resources/calibration_lut.json`, exporting/sharing the active or candidate `calibration_lut.json`, and resetting back to the bundled default LUT.

#### Scenario: User previews and activates a newly calibrated LUT
- **WHEN** on-device fitting completes and the user selects a monotonic fit (`affine_inv_depth` or `quadratic_inv_depth`) and taps Activate
- **THEN** the system atomically writes `Documents/calibration_lut.json`, `CalibrationLUT.loadActive(machineId:cameraPosition:)` returns the newly activated LUT, and subsequent focal-sweep captures and DfF reconstructions use it automatically

#### Scenario: User previews candidate LUT against a saved bundle before activating
- **WHEN** the user requests a preview comparison on a calibration or saved bundle using the newly fitted candidate LUT
- **THEN** the app computes DfF depth and error metrics (`AbsRel`, `RMSE_m`) with the candidate LUT without overwriting `Documents/calibration_lut.json` until the user explicitly activates it

#### Scenario: User exports or resets the active calibration
- **WHEN** the user chooses Export LUT or Reset to Bundled Default
- **THEN** Export opens the iOS share sheet with the serialized `calibration_lut.json` file, and Reset deletes `Documents/calibration_lut.json` so `CalibrationLUT.loadActive()` reverts to the bundled `Resources/calibration_lut.json`
