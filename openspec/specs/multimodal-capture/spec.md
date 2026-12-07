# multimodal-capture Specification

## Purpose

Defines the minimal iOS multimodal capture capability for FocusFusion on iPhone 13 Pro: verifying AVFoundation focus-locking vs. LiDAR compatibility, executing a locked-AE/AWB diopter-spaced focal sweep paired with LiDAR depth, and exporting self-contained Scene Bundle v1 directories.

## Requirements

### Requirement: Hardware Capability Probe and Capture Mode Selection
The capture app MUST probe `AVCaptureDevice.DeviceType.builtInLiDARDepthCamera` on iPhone 13 Pro for concurrent `setFocusModeLocked(lensPosition:)` and `AVCaptureDepthDataOutput` support, and SHALL select `single_session` or `sequential_handoff` accordingly.

#### Scenario: Single-session focus locking is supported on builtInLiDARDepthCamera
- **GIVEN** the app runs on a physical iPhone 13 Pro with camera permission granted
- **WHEN** the capability probe checks `builtInLiDARDepthCamera` with `AVCaptureDepthDataOutput` attached and verifies `isFocusModeSupported(.locked)` and `isLockingFocusWithCustomLensPositionSupported` across near-to-far `lensPosition` values
- **THEN** the app selects `capture_mode = "single_session"` and records the probe results in `metadata.json`

#### Scenario: Sequential handoff fallback when concurrent focus lock is unsupported
- **GIVEN** `builtInLiDARDepthCamera` rejects `setFocusModeLocked(lensPosition:)`, clamps/ignores `lensPosition`, or fails alongside `AVCaptureDepthDataOutput`
- **WHEN** the capability probe detects the incompatibility
- **THEN** the app selects `capture_mode = "sequential_handoff"`, runs the focal sweep on `builtInWideAngleCamera`, transitions to `builtInLiDARDepthCamera` for the LiDAR snapshot, and logs handoff latency in `metadata.json`

### Requirement: Locked Exposure and White Balance Before Sweep
The capture pipeline MUST lock exposure via `setExposureModeCustom` and white balance via `setWhiteBalanceModeLocked` prior to starting the focal sweep, and SHALL maintain those locked values across all focal frames.

#### Scenario: AE and AWB locked before first focal frame
- **GIVEN** an active preview session where AE and AWB have settled or manual values are chosen
- **WHEN** the user triggers a scene capture
- **THEN** the app locks exposure duration, ISO, and white balance gains before stepping focus and records the locked parameters in `metadata.json`

#### Scenario: Exposure and white balance remain unchanged during sweep
- **GIVEN** exposure and white balance have been locked for a capture
- **WHEN** the pipeline steps through all 10–15 focal positions
- **THEN** no AE/AWB adjustments occur between frames and the same locked values apply to every frame in `rgb_frames/`

### Requirement: Diopter-Spaced Focal Sweep and Paired LiDAR Acquisition
The capture pipeline SHALL capture 10–24 RGB frames across a user-configurable near-to-far diopter range (supporting `farDiopter` down to `0.0 D` for optical infinity) when a compatible `CalibrationLUT` is active, or across a uniform `lensPosition` sweep when capturing on a camera without a compatible `CalibrationLUT`, together with paired LiDAR depth (`Float32` meters), confidence (`UInt8` `0`/`1`/`2`), `cameraIntrinsicMatrix`, and monotonic `timestamp_ns` when the active camera supports paired LiDAR.

#### Scenario: Uniform diopter focal stack capture
- **GIVEN** a configured frame count N in `[10, 24]` and near-to-far diopter bounds `[D_far, D_near]` with `D_far >= 0.0` and `D_near > D_far`
- **WHEN** the focal sweep executes on a camera with a compatible `CalibrationLUT`
- **THEN** the app computes uniformly spaced `target_diopter` steps (including `0.0 D` when selected, mapped within `[u_min, u_max]` without division by zero), sets each mapped `lens_position`, waits for lens settle, and saves `rgb_frames/frame_00.png` through `frame_(N-1).png` with per-frame `lens_position`, `target_diopter`, and `timestamp_ns`

#### Scenario: Paired LiDAR depth, confidence, and intrinsics capture
- **GIVEN** a capture run on `builtInLiDARDepthCamera` (in `single_session` or `sequential_handoff` mode)
- **WHEN** the LiDAR snapshot is captured
- **THEN** the app saves `rgb_reference.png`, little-endian `Float32` meters in `lidar_depth.bin`, `UInt8` confidence (`0`, `1`, or `2`) in `lidar_confidence.bin`, and records `cameraIntrinsicMatrix` and `timestamp_ns` in `metadata.json`

#### Scenario: Focal sweep capture on an uncalibrated or non-LiDAR camera
- **GIVEN** the user selects an on-board non-fixed-focus camera without a compatible `CalibrationLUT` (or without concurrent/paired LiDAR)
- **WHEN** the focal sweep executes
- **THEN** the app captures `N` frames across a uniform `lens_position` sweep with locked AE/AWB, saves `rgb_frames/frame_00.png` through `frame_(N-1).png`, `rgb_reference.png`, and `metadata.json` recording the selected camera's `camera_position`, and omits `lidar_depth.bin`/`lidar_confidence.bin` if LiDAR is unavailable

### Requirement: Scene Bundle v1 Export and Off-Device Sharing
The app MUST write every completed capture into a self-contained directory named `scene_<YYYYMMDD_HHMMSS>_<id>/` conforming to `schema_version` `"1.0"` and SHALL expose bundles for transfer via iOS Files and share export.

#### Scenario: Complete Scene Bundle v1 directory written atomically
- **GIVEN** all focal frames, the reference RGB frame, LiDAR depth/confidence buffers, and metadata have been captured in memory or staging
- **WHEN** the capture finishes
- **THEN** the app writes `metadata.json`, `rgb_frames/frame_XX.png`, `rgb_reference.png`, `lidar_depth.bin`, and `lidar_confidence.bin` into `Documents/scene_<YYYYMMDD_HHMMSS>_<id>/`

#### Scenario: Exporting a scene bundle via iOS Share Sheet or Files app
- **GIVEN** a saved `scene_<YYYYMMDD_HHMMSS>_<id>/` bundle in the app Documents directory
- **WHEN** the user opens the Files app or triggers the in-app Share action
- **THEN** the bundle directory (or archived bundle) is accessible for AirDrop, Files transfer, or macOS inspection

### Requirement: Live LiDAR Coverage Telemetry and Close-Range Warning
When `AVCaptureDepthDataOutput` is active in `single_session` preview mode, the capture pipeline SHALL periodically compute valid LiDAR pixel coverage (valid fraction, min meters, and median meters) without stalling the capture queue, and SHALL surface a non-blocking HUD warning whenever valid coverage falls below `15%`.

#### Scenario: Live preview detects too-close or occluded LiDAR field
- **WHEN** the active `single_session` preview receives `AVDepthData` frames whose valid finite pixel fraction is below `15%`
- **THEN** the capture HUD displays a non-blocking LiDAR coverage warning (showing valid coverage percentage and advising to move back to `> 0.75 m` or check for LiDAR sensor obstruction) while still allowing capture to proceed

#### Scenario: Live preview recovers when target moves into LiDAR range
- **WHEN** the user pulls the device back to `>= 0.75 m` and valid LiDAR pixel coverage rises at or above `15%`
- **THEN** the live HUD warning clears automatically without restarting the capture session

### Requirement: Captured LiDAR Coverage Diagnostics Recording
During paired LiDAR acquisition, the capture pipeline SHALL compute and expose LiDAR coverage statistics (valid finite positive pixel count, total pixel count, valid coverage fraction, and finite depth min/median when available) on the captured snapshot and session diagnostics log, and SHALL emit a clear post-capture warning if valid LiDAR coverage is `0%` or below `5%`.

#### Scenario: Capture with zero valid LiDAR pixels logs and flags empty LiDAR coverage
- **WHEN** a capture completes and `lidar_depth.bin` contains zero finite positive pixels
- **THEN** the capture pipeline records `0%` valid LiDAR coverage in session diagnostics, still writes the Scene Bundle v1 directory without failing the RGB focal sweep, and surfaces a post-capture warning explaining that no valid LiDAR depth was returned (`< 0.70 m` target distance or blocked sensor)

### Requirement: Capture Sweep Range and Camera Selection UI
The capture HUD SHALL provide interactive controls for configuring the focal stack frame count (`10–24`), the near and far diopter bounds (including `0.0 D` / infinity on the far bound), and the active capture camera from all on-board non-fixed-focus cameras.

#### Scenario: Adjusting frame count and diopter range in the capture HUD
- **WHEN** the capture pipeline is idle and the user adjusts the frame count or near/far diopter controls (including setting the far bound to `0.0 D` / ∞)
- **THEN** the HUD updates the active sweep parameters immediately, displays the effective range in diopters and meters (showing `∞` for `0.0 D`), and subsequent captures use the configured values

#### Scenario: Enumerating and switching non-fixed-focus on-board cameras
- **WHEN** the user opens the camera selector in the capture HUD
- **THEN** the app lists only on-board cameras that support locked custom `lensPosition` (excluding fixed-focus lenses), indicates whether each camera has a compatible `CalibrationLUT`, and switches the live preview and capture session to the chosen camera when selected
