# Spec Delta: classical-dff

## MODIFIED Requirements

### Requirement: Standalone Metric DfF Depth Export
At inference time, the system MUST map continuous `lensPosition` estimates to metric depth in meters using the active compatible `CalibrationLUT` for the bundle's `(machineId, cameraPosition)` (`Documents/calibration_lut_<cameraPosition>.json` or legacy `Documents/calibration_lut.json` for `back_wide` when present and compatible, otherwise `Resources/calibration_lut.json`) without requiring LiDAR input, and SHALL export `dff_depth.bin` as a float32 meter array aligned to the reference RGB frame. When a bundle's `cameraPosition` lacks a compatible `CalibrationLUT`, the system MUST reject DfF depth execution and instruct the user to calibrate that camera first. When the evaluated reciprocal distance is `<= 0.0 D` (optical infinity), the system SHALL upsample in diopter space before depth conversion and export `Float.greatestFiniteMagnitude` without division-by-zero or neighbor bleed.

#### Scenario: Inference produces dff_depth.bin without LiDAR
- **WHEN** a compatible `CalibrationLUT` is loaded for the active camera lens and a focal stack is processed
- **THEN** the system outputs `dff_depth.bin` containing row-major float32 depth values in meters aligned to the reference RGB frame without reading `lidar_depth.bin`

#### Scenario: MetalDffPipeline automatically uses active user calibration when compatible
- **WHEN** a per-camera user override (`Documents/calibration_lut_<cameraPosition>.json` or legacy `Documents/calibration_lut.json` for `back_wide`) exists and matches the bundle's `(machineId, cameraPosition)` and `MetalDffPipeline` runs without an explicit override LUT
- **THEN** `MetalDffPipeline` automatically evaluates the user-calibrated LUT instead of the bundled default

#### Scenario: Incompatible or corrupt user calibration falls back to bundled default
- **WHEN** a user override LUT is corrupt or targets a different `(machineId, cameraPosition)` than the active camera or bundle
- **THEN** the system ignores the incompatible user override and falls back to the bundled `calibration_lut.json` if compatible, or reports an incompatible/missing calibration error

#### Scenario: Compatible LUT exports metric depth including infinity pixels
- **GIVEN** a bundle captured with a `cameraPosition` that has a compatible `CalibrationLUT` whose `minDiopter >= 0.0`
- **WHEN** `MetalDffPipeline` evaluates `lensPosition -> invD -> meters`
- **THEN** upsampling occurs in diopter space before `1 / invD` conversion, pixels with `invD <= 0.0` map to `Float.greatestFiniteMagnitude` without `NaN` or bilinear bleed into finite neighbors, and `dff_depth.bin` is exported as `Float32` meters

#### Scenario: Missing LUT for bundle camera gates DfF execution
- **GIVEN** a saved Scene Bundle v1 captured with a camera whose `(machineId, cameraPosition)` has no compatible `CalibrationLUT`
- **WHEN** the user attempts to run or rerun Classical DfF on that bundle
- **THEN** the system declines to run DfF depth reconstruction and surfaces a clear message prompting the user to create/activate a `CalibrationLUT` for that camera first (while still allowing all-in-focus / refocus rendering)

### Requirement: Calibrated Focal Sweep Scheduling
The system MUST schedule inference samples within the active compatible calibration's usable lens-position interval, without extrapolation, allowing `farDiopter` down to `0.0 D` (optical infinity) when `0.0 D` lies within the calibrated actuator domain `[u_min, u_max]`. The default stack SHALL contain 24 frames; supported sizes range from 10 to 24 frames. Calibration captures and uncalibrated camera sweeps SHALL also support uniform sweeps across the lens actuator range without an existing `CalibrationLUT`.

#### Scenario: Room-range sweep uses the calibrated lens interval
- **WHEN** a user requests a distance range covered by the active compatible camera calibration (including `farDiopter = 0.0 D` when `lensPosition(forDiopter: 0.0)` is within `[u_min, u_max]`)
- **THEN** the system resolves `CalibrationLUT.loadActive(machineId:cameraPosition:)`, maps samples uniformly in reciprocal distance to monotonic lens positions inside the calibrated interval, and captures the configured number of frames without spending steps outside the requested range and without division by zero

#### Scenario: Requested range exceeds calibrated coverage
- **WHEN** a requested distance range cannot be represented within the active camera's calibrated lens-position interval
- **THEN** the system does not extrapolate the calibration and reports the supported range or clamps the schedule to calibrated coverage

#### Scenario: Maximum supported focal stack is processed
- **WHEN** a 24-frame focal stack is captured
- **THEN** every frame is retained, registered, and processed as a distinct focus slice without truncation

#### Scenario: Calibration capture sweeps lens positions without an existing LUT
- **WHEN** the user initiates a calibration scene capture on a device with no compatible `CalibrationLUT` (or while recalibrating from scratch)
- **THEN** the system schedules a uniform sweep across the lens-position domain `[0.0, 1.0]` with motion-limited exposure and locked AE/AWB, captures the paired LiDAR + reference RGB snapshot when available, and saves a valid `Scene Bundle v1`

### Requirement: Active Calibration Storage, Preview, Export, and Reset
The system SHALL support previewing candidate calibration fit diagnostics and depth reconstruction results before activation, activating a calibrated `CalibrationLUT` per `cameraPosition` in `Documents/calibration_lut_<cameraPosition>.json` (preserving `Documents/calibration_lut.json` as fallback for `back_wide`) so `CalibrationLUT.loadActive(machineId:cameraPosition:)` overrides any bundled default without overwriting other cameras' LUTs, exporting/sharing the active or candidate LUT, and resetting back to the bundled default LUT (or removing the override when no bundled LUT exists for that camera).

#### Scenario: User previews and activates a newly calibrated LUT
- **WHEN** on-device fitting completes for a `cameraPosition` and the user selects a monotonic fit (`affine_inv_depth` or `quadratic_inv_depth`) and taps Activate
- **THEN** the system atomically writes `Documents/calibration_lut_<cameraPosition>.json`, `CalibrationLUT.loadActive(machineId:cameraPosition:)` returns the newly activated LUT without disturbing other cameras' overrides, and subsequent focal-sweep captures and DfF reconstructions for that camera use it automatically

#### Scenario: User previews candidate LUT against a saved bundle before activating
- **WHEN** the user requests a preview comparison on a calibration or saved bundle using the newly fitted candidate LUT
- **THEN** the app computes DfF depth and error metrics (`AbsRel`, `RMSE_m`) with the candidate LUT without overwriting the stored override until the user explicitly activates it

#### Scenario: User exports or resets the active calibration
- **WHEN** the user chooses Export LUT or Reset to Bundled Default for the active camera
- **THEN** Export opens the iOS share sheet with the serialized LUT file, and Reset deletes the per-camera override (and legacy `Documents/calibration_lut.json` for `back_wide`) so `CalibrationLUT.loadActive(machineId:cameraPosition:)` reverts to the bundled default or `nil`
