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
The system SHALL fit a reciprocal-distance (`1/d`) metric calibration curve mapping continuous `lensPosition` to distance in meters using paired high-confidence LiDAR depth samples from Scene Bundle v1 captures—both in the offline Python pipeline and on-device in Swift/Metal/Accelerate—and SHALL persist the fitted model, focus-breathing scale prior, usable domain, and diagnostics in `calibration_lut.json`.

#### Scenario: Calibration fit filters noisy LiDAR samples and writes calibration_lut.json
- **WHEN** calibration runs over one or more Scene Bundle v1 captures containing `lidar_depth.bin` and `lidar_confidence.bin`
- **THEN** the system selects pixels with high LiDAR confidence, valid LiDAR range, low native LiDAR depth gradient, morphological edge erosion, non-boundary DfF peaks, and high DfF peak confidence, balances samples across diopter bins, fits a robust `1/d` vs. `lensPosition` curve, and writes the curve parameters, lens identifier, focus-breathing prior, and fit residual metrics to `calibration_lut.json`

#### Scenario: On-device fitter evaluates affine and monotonic quadratic curves with diagnostics
- **WHEN** on-device calibration fitting runs over selected Scene Bundle v1 captures
- **THEN** the system extracts focus-peak `lensPosition`, confidence, and boundary flags from the DfF pipeline, fits a linear focus-breathing scale prior `s(u) = slope * u + intercept` from valid registered frame warps, fits both a forward-unbiased affine `1/d` curve (`c = 0`) and a regularized quadratic `1/d` curve (`a*u + b + c*u^2`), verifies strict negative monotonicity (`d(1/d)/du < 0`) across the calibrated `lensPosition` interval, and reports `R^2` in diopters, `RMSE_D`, `RMSE_m`, `AbsRel`, raw and balanced sample counts, calibrated usable `lensPosition` and diopter coverage, and the monotonicity check result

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

### Requirement: Python Prototype and On-Device Swift/Metal Parity
The classical DfF reconstruction and metric calibration pipeline SHALL first be validated in a Python prototype on exported Scene Bundle v1 datasets and then implemented on-device in Swift using Metal compute shaders and Accelerate, completing on-device reconstruction within 500 ms (target 250-500 ms) on iPhone 13 Pro.

#### Scenario: On-device Metal pipeline meets latency budget and matches Python reference
- **WHEN** an iPhone 13 Pro processes a captured focal stack on-device
- **THEN** the Swift/Metal/Accelerate pipeline produces `dff_depth.bin` in under 500 ms (target 250-500 ms) and agrees with the Python prototype output within numerical tolerance

### Requirement: On-Device Side-by-Side Preview and Live Error Readout
When paired LiDAR data is available on-device, the iOS app SHALL display a side-by-side colorized metric depth preview comparing `dff_depth.bin` against `lidar_depth.bin` along with live `AbsRel` and `RMSE` readouts computed over valid high-confidence LiDAR pixels. The preview SHALL also provide an overlay view that uses the reference RGB image as its base and independently adjusts the opacity of the DfF and LiDAR colorized depth layers from 0% to 100%, with both layers initially at 0% opacity.

#### Scenario: Side-by-side preview renders depth maps and live metrics
- **WHEN** on-device DfF reconstruction finishes for a capture that includes paired LiDAR depth and confidence maps
- **THEN** the UI renders `dff_depth.bin` and `lidar_depth.bin` side by side with a shared metric color scale and displays the computed `AbsRel` and `RMSE` (meters) values

#### Scenario: Overlay view starts with the reference image visible
- **WHEN** a user opens the overlay view for a capture with a reference RGB image and paired DfF and LiDAR depth maps
- **THEN** the reference RGB image is shown as the base image and both depth layers start at 0% opacity

#### Scenario: User adjusts depth layer opacity independently
- **WHEN** a user moves the DfF or LiDAR opacity slider
- **THEN** only that depth layer's opacity changes from 0% through 100%, while the reference image remains the base and the other layer retains its selected opacity

#### Scenario: Both depth overlays are visible together
- **WHEN** a user sets nonzero opacity for both the DfF and LiDAR layers
- **THEN** both colorized depth maps are composited over the reference image at their respective selected opacities

### Requirement: Post-DfF Focal Stack Memory Reclamation
Immediately after `dff_depth.bin` and its derived preview/metrics are computed on-device, the iOS app MUST release all intermediate focal-stack image buffers, Metal textures, and 3D focus cost-volume allocations to preserve the 6 GB iPhone 13 Pro RAM budget for downstream VLM stages.

#### Scenario: Intermediate buffers are released after DfF completes
- **WHEN** `dff_depth.bin` export and preview generation complete on-device
- **THEN** all focal-stack `CVPixelBuffer`s, aligned frame textures, and 3D focus cost-volume buffers are deallocated so resident memory returns near pre-stack baseline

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

### Requirement: Explicit Single-Scene DfF Rerun and Preview Refresh
When viewing any saved Scene Bundle v1 in `BundleListView`, `DepthComparisonView`, or `ContentView`'s last-captured preview, the system SHALL allow the user to explicitly rerun Classical DfF (`MetalDffPipeline.processSceneBundle`) even when `dff_depth.bin` already exists on disk, atomically overwriting `dff_depth.bin` and immediately refreshing the displayed side-by-side depth preview, `AbsRel`, `RMSE`, `delta1`, reconstruction latency, and `MemorySnapshot` metrics.

#### Scenario: Rerun DfF overwrites existing dff_depth.bin and refreshes DepthComparisonView
- **WHEN** a user triggers **Rerun DfF** for a saved Scene Bundle that already contains `dff_depth.bin` (from `BundleListView`, `DepthComparisonView`, or `ContentView`)
- **THEN** the system executes `MetalDffPipeline.processSceneBundle` using the active `CalibrationLUT`, atomically overwrites `dff_depth.bin`, rebuilds `DepthPreviewPackage`, and updates `DepthComparisonView` (and `CameraSessionCoordinator.lastDepthPreview` when applicable) with the new colorized preview, `AbsRel`, `RMSE`, `delta1`, latency, and memory metrics

#### Scenario: Viewing existing depth without explicit rerun uses cached dff_depth.bin
- **WHEN** a user opens Depth Preview (`forceRerun == false`) for a saved Scene Bundle that already contains `dff_depth.bin`
- **THEN** the system loads the existing `dff_depth.bin` without re-running `MetalDffPipeline.processSceneBundle` unless the user explicitly triggers a rerun

#### Scenario: Rerun rejected while capture or another DfF/VLM task is busy
- **WHEN** a capture sweep or another DfF/VLM run is currently active
- **THEN** the UI disables or rejects starting a concurrent DfF rerun without corrupting active buffers or `dff_depth.bin`

### Requirement: Batch DfF Rerun Across Saved Bundles
The system SHALL allow users to rerun Classical DfF sequentially across all saved Scene Bundle v1 directories or a user-selected subset in `BundleListView`, reporting per-scene progress, supporting cancellation, isolating per-scene errors, and reclaiming intermediate Metal and focal-stack buffers between scenes.

#### Scenario: Batch rerun processes selected bundles sequentially with live progress
- **WHEN** a user triggers **Rerun All** or **Rerun Selected** across multiple saved bundles
- **THEN** the system processes one bundle at a time in a background task reusing a single `MetalDffPipeline` instance, releases `DfFScratchContext` and frame luma arrays after each bundle completes, and updates live progress (`completed / total` and active `scene_id`)

#### Scenario: Single corrupt bundle does not abort the batch
- **WHEN** one bundle in a batch fails (such as missing frames, invalid `metadata.json`, or incompatible calibration)
- **THEN** the system records the error for that `scene_id`, continues processing all remaining selected bundles, and presents a completion summary listing succeeded and failed bundles with their metrics or error reasons

#### Scenario: User cancels an in-progress batch rerun
- **WHEN** the user taps Cancel during a batch DfF rerun
- **THEN** the batch stops before starting the next queued bundle, preserves already-completed `dff_depth.bin` overwrites, and reports completed vs. cancelled counts

### Requirement: Derived DfF Run Metadata Sidecar and Raw Capture Immutability
The system SHALL record derived DfF run metadata (run timestamp, active `CalibrationLUT` version/timestamp/model parameters, reconstruction latency breakdown, `MemorySnapshot`, and LiDAR accuracy metrics when paired LiDAR is present) in a separate derived sidecar file `dff_run_metadata.json`, and MUST NEVER modify raw immutable capture inputs (`rgb_frames/`, `rgb_reference.png`, `lidar_depth.bin`, `lidar_confidence.bin`, or `metadata.json`) during single-scene or batch reruns.

#### Scenario: Rerun persists dff_run_metadata.json without touching raw capture inputs
- **WHEN** Classical DfF reruns on a saved Scene Bundle v1
- **THEN** `dff_depth.bin` and `dff_run_metadata.json` are updated atomically while `rgb_frames/`, `rgb_reference.png`, `lidar_depth.bin`, `lidar_confidence.bin`, and `metadata.json` remain byte-for-byte unchanged

### Requirement: In-App Focus Calibration Workflow
The iOS app SHALL provide an in-app Focus Calibration workflow accessible directly from the app UI whenever the capture pipeline is not busy, enabling users to calibrate from newly captured guided focal-sweep + LiDAR scenes, existing saved `Scene Bundle v1` captures on device, or a combination of both without external Python tooling. Near-range calibration guidance MUST target `>= 0.75 m` (`~0.75–1.0 m`) so captured scenes fall above the `~0.70 m` `AVCaptureDepthDataOutput` LiDAR minimum depth floor.

#### Scenario: User launches calibration workflow from app UI
- **WHEN** the user opens Focus Calibration from the main camera view or bundle list
- **THEN** the app presents the current active calibration summary (source, model type, `(machineId, cameraPosition)`, and usable range), a guided capture workflow for Near (`~0.75–1.0 m`), Mid (`~1.2–2.0 m`), and Far (`~2.5–4.5 m`) textured targets, and a selectable list of compatible saved `Scene Bundle v1` captures on device

#### Scenario: Guided calibration capture reports diopter-band coverage
- **WHEN** the user captures or selects one or more calibration bundles
- **THEN** the calibration workflow summarizes valid sample counts across Near (`1.0–1.4 D`, i.e., `~0.70–1.0 m`), Mid (`0.5–1.0 D`), and Far (`0.2–0.5 D`) distance bands (and highlights when a captured bundle yielded insufficient valid LiDAR pixels) so the user can capture missing depth ranges before fitting or proceed with fitting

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

### Requirement: Low-LiDAR-Coverage Banner in Depth Comparison and Bundle List
When a Scene Bundle v1 has `0%` or critically low (`< 5%`) valid finite LiDAR pixels, `DepthComparisonView` and `BundleListView` SHALL explicitly surface the observed LiDAR valid-pixel coverage percentage and cause guidance (minimum `~0.70 m` LiDAR range or occluded/reflective surface) instead of showing only a black depth image or silently omitting metrics.

#### Scenario: DepthComparisonView explains missing or sparse LiDAR depth
- **WHEN** a user opens `DepthComparisonView` for a scene with `0%` or `< 5%` valid LiDAR pixels (such as a `< 0.70 m` capture or edge-only specular artifact)
- **THEN** `DepthComparisonView` displays the exact valid LiDAR pixel count/percentage (e.g., `0%` or `2.3%`) and explains that targets closer than `~0.70 m` or specular/occluded surfaces produce `NaN` LiDAR pixels

#### Scenario: BundleListView distinguishes missing LiDAR from valid LiDAR metrics
- **WHEN** `BundleListView` renders a row whose `dff_run_metadata.json` has `lidar_metrics == nil` or whose `lidar_depth.bin` has critically low valid pixel coverage
- **THEN** the row displays a subtle `No LiDAR` or low-coverage indicator rather than appearing identical to an un-evaluated bundle
