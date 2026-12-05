# classical-dff Specification

## Purpose

Define the Classical Depth-from-Focus (DfF) reconstruction, metric `lensPosition -> meters` calibration, on-device Swift/Metal execution, live LiDAR comparison UI, and post-DfF memory reclamation requirements for FocusFusion.

## Requirements

### Requirement: Focal Stack Registration and Focus Breathing Compensation
The system MUST register all frames in a captured focal stack to a selected reference frame to compensate for both handheld tremor (translation, rotation, and planar perspective drift) and focus-breathing magnification changes across swept `lensPosition` values.

#### Scenario: Handheld focal stack with focus breathing is aligned
- **WHEN** a Scene Bundle v1 focal stack containing frames captured across swept `lensPosition` values is loaded
- **THEN** the system selects a reference frame and warps every other frame into the reference frame coordinate space using an affine-plus-scale or homography transform

#### Scenario: Low-texture frame fails registration confidence check
- **WHEN** pairwise registration for a frame fails convergence or yields an invalid/degenerate warp
- **THEN** the system flags the frame or falls back to the calibrated focus-breathing scale model without corrupting the aligned stack

### Requirement: 3D Focus Cost Volume and Edge-Aware Filtering
The system SHALL compute per-pixel focus sharpness scores across the registered focal stack using a spatial focus measure operator (Modified Laplacian or Tenengrad) to form a 3D focus cost volume, and SHALL apply edge-aware filtering guided by the reference RGB frame before peak selection.

#### Scenario: Focus cost volume is constructed and filtered
- **WHEN** the focal stack frames are aligned to the reference frame
- **THEN** the system computes luminance-based focus scores per frame slice and filters each slice with a joint bilateral or guided filter guided by the reference frame to suppress textureless noise while preserving depth edges

### Requirement: Sub-Frame Peak Interpolation to Continuous Lens Position
The system SHALL identify the discrete Winner-Take-All focus peak per pixel and perform quadratic sub-frame interpolation around neighboring focus slices to recover a continuous `lensPosition` estimate and an associated focus-peak confidence score.

#### Scenario: Interior focus peak is interpolated
- **WHEN** the filtered cost volume peak index `k*` for a pixel lies strictly between the first and last stack indices
- **THEN** the system fits a quadratic parabola through `(k* - 1, k*, k* + 1)` to compute a sub-frame index and maps it to a continuous `lensPosition` value alongside a peak sharpness confidence score

#### Scenario: Boundary focus peak is clamped safely
- **WHEN** the filtered cost volume peak index `k*` occurs at index `0` or `N - 1`
- **THEN** the system skips interior parabolic extrapolation, clamps the estimate to the boundary frame's `lensPosition`, and marks reduced peak confidence

### Requirement: Metric Lens-Position Calibration from Paired LiDAR
The system SHALL fit a reciprocal-distance (`1/d`) metric calibration curve mapping continuous `lensPosition` to distance in meters using paired high-confidence LiDAR depth samples from Scene Bundle v1 captures, and SHALL persist the fitted model and diagnostics in `calibration_lut.json`.

#### Scenario: Calibration fit filters noisy LiDAR samples and writes calibration_lut.json
- **WHEN** calibration runs over one or more Scene Bundle v1 captures containing `lidar_depth.bin` and `lidar_confidence.bin`
- **THEN** the system selects pixels with high LiDAR confidence, valid LiDAR range, and high DfF peak confidence, fits a robust `1/d` vs. `lensPosition` curve, and writes the curve parameters, lens identifier, and fit residual metrics to `calibration_lut.json`

### Requirement: Standalone Metric DfF Depth Export
At inference time, the system MUST map continuous `lensPosition` estimates to metric depth in meters using `calibration_lut.json` without requiring LiDAR input, and SHALL export `dff_depth.bin` as a float32 meter array aligned to the reference RGB frame.

#### Scenario: Inference produces dff_depth.bin without LiDAR
- **WHEN** `calibration_lut.json` is loaded for the active camera lens and a focal stack is processed
- **THEN** the system outputs `dff_depth.bin` containing row-major float32 depth values in meters aligned to the reference RGB frame without reading `lidar_depth.bin`

### Requirement: Python Prototype and On-Device Swift/Metal Parity
The classical DfF reconstruction and metric calibration pipeline SHALL first be validated in a Python prototype on exported Scene Bundle v1 datasets and then implemented on-device in Swift using Metal compute shaders and Accelerate, completing on-device reconstruction within 500 ms (target 250-500 ms) on iPhone 13 Pro.

#### Scenario: On-device Metal pipeline meets latency budget and matches Python reference
- **WHEN** an iPhone 13 Pro processes a captured focal stack on-device
- **THEN** the Swift/Metal/Accelerate pipeline produces `dff_depth.bin` in under 500 ms (target 250-500 ms) and agrees with the Python prototype output within numerical tolerance

### Requirement: On-Device Side-by-Side Preview and Live Error Readout
When paired LiDAR data is available on-device, the iOS app SHALL display a side-by-side colorized metric depth preview comparing `dff_depth.bin` against `lidar_depth.bin` along with live `AbsRel` and `RMSE` readouts computed over valid high-confidence LiDAR pixels.

#### Scenario: Side-by-side preview renders depth maps and live metrics
- **WHEN** on-device DfF reconstruction finishes for a capture that includes paired LiDAR depth and confidence maps
- **THEN** the UI renders `dff_depth.bin` and `lidar_depth.bin` side by side with a shared metric color scale and displays the computed `AbsRel` and `RMSE` (meters) values

### Requirement: Post-DfF Focal Stack Memory Reclamation
Immediately after `dff_depth.bin` and its derived preview/metrics are computed on-device, the iOS app MUST release all intermediate focal-stack image buffers, Metal textures, and 3D focus cost-volume allocations to preserve the 6 GB iPhone 13 Pro RAM budget for downstream VLM stages.

#### Scenario: Intermediate buffers are released after DfF completes
- **WHEN** `dff_depth.bin` export and preview generation complete on-device
- **THEN** all focal-stack `CVPixelBuffer`s, aligned frame textures, and 3D focus cost-volume buffers are deallocated so resident memory returns near pre-stack baseline

### Requirement: Calibrated Focal Sweep Scheduling
The system MUST schedule focus samples within the active camera's calibrated usable lens-position interval, mapping requested reciprocal-distance samples without extrapolating beyond that interval. The default stack SHALL contain 24 frames, and supported stack sizes SHALL range from 10 through 24 frames.

#### Scenario: Room-range sweep uses the calibrated lens interval
- **WHEN** a user requests a distance range covered by the active camera calibration
- **THEN** the system maps samples uniformly in reciprocal distance to monotonic lens positions inside the calibrated interval and captures the configured number of frames without spending steps outside the requested range

#### Scenario: Requested range exceeds calibrated coverage
- **WHEN** a requested distance range cannot be represented within the active camera's calibrated lens-position interval
- **THEN** the system does not extrapolate the calibration and reports the supported range or clamps the schedule to calibrated coverage

#### Scenario: Maximum supported focal stack is processed
- **WHEN** a 24-frame focal stack is captured
- **THEN** every frame is retained, registered, and processed as a distinct focus slice without truncation

### Requirement: Motion-Limited Focal Sweep Exposure
During a focal sweep, the system MUST lock exposure at 1/60 second or faster when supported by the active camera, keep ISO within the camera's supported range, and record the actual exposure used for every frame.

#### Scenario: Auto-exposure settles slower than the sweep limit
- **WHEN** auto-exposure settles on a duration longer than 1/60 second and the camera supports a duration of 1/60 second or faster
- **THEN** the system locks a duration no longer than 1/60 second, adjusts ISO only within the camera's supported range, and records the resulting exposure metadata

#### Scenario: Camera cannot meet the sweep limit
- **WHEN** the active camera cannot expose at 1/60 second or faster
- **THEN** the system uses its fastest supported exposure and records that actual duration for each captured frame

### Requirement: Low-Texture Focus Confidence
The system MUST prevent near-noise-floor focus measurements from producing confident boundary-depth estimates; spatial refinement in weak-texture regions SHALL be weighted by focus confidence and SHALL preserve depth discontinuities.

#### Scenario: Flat region has no reliable focus peak
- **WHEN** focus scores across the focal stack remain near the noise floor in a low-texture region
- **THEN** the system assigns low confidence to the region and does not report a confident near- or far-boundary depth solely because of noise

#### Scenario: Weak-texture region is refined from neighboring evidence
- **WHEN** a low-confidence region is adjacent to a confident focus boundary
- **THEN** refinement may propagate the neighboring estimate within that boundary but does not let low-confidence pixels override the confident depth edge
