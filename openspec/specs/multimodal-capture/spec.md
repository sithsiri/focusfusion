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
The capture pipeline SHALL capture 10–15 RGB frames sampled uniformly in diopters (`1/d`) across a near-to-far range, together with paired LiDAR depth (`Float32` meters), confidence (`UInt8` `0`/`1`/`2`), `cameraIntrinsicMatrix`, and monotonic `timestamp_ns`.

#### Scenario: Uniform diopter focal stack capture
- **GIVEN** a configured frame count N in `[10, 15]` and near-to-far diopter bounds `[D_min, D_max]`
- **WHEN** the focal sweep executes
- **THEN** the app computes uniformly spaced `target_diopter` steps, sets each mapped `lens_position`, waits for lens settle, and saves `rgb_frames/frame_00.png` through `frame_(N-1).png` with per-frame `lens_position`, `target_diopter`, and `timestamp_ns`

#### Scenario: Paired LiDAR depth, confidence, and intrinsics capture
- **GIVEN** a capture run in `single_session` or `sequential_handoff` mode
- **WHEN** the LiDAR snapshot is captured
- **THEN** the app saves `rgb_reference.png`, little-endian `Float32` meters in `lidar_depth.bin`, `UInt8` confidence (`0`, `1`, or `2`) in `lidar_confidence.bin`, and records `cameraIntrinsicMatrix` and `timestamp_ns` in `metadata.json`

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
