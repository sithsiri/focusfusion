# Spec Delta: multimodal-capture

## MODIFIED Requirements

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

## ADDED Requirements

### Requirement: Capture Sweep Range and Camera Selection UI
The capture HUD SHALL provide interactive controls for configuring the focal stack frame count (`10–24`), the near and far diopter bounds (including `0.0 D` / infinity on the far bound), and the active capture camera from all on-board non-fixed-focus cameras.

#### Scenario: Adjusting frame count and diopter range in the capture HUD
- **WHEN** the capture pipeline is idle and the user adjusts the frame count or near/far diopter controls (including setting the far bound to `0.0 D` / ∞)
- **THEN** the HUD updates the active sweep parameters immediately, displays the effective range in diopters and meters (showing `∞` for `0.0 D`), and subsequent captures use the configured values

#### Scenario: Enumerating and switching non-fixed-focus on-board cameras
- **WHEN** the user opens the camera selector in the capture HUD
- **THEN** the app lists only on-board cameras that support locked custom `lensPosition` (excluding fixed-focus lenses), indicates whether each camera has a compatible `CalibrationLUT`, and switches the live preview and capture session to the chosen camera when selected
