# Proposal

## Why

FocusFusion aims to fuse a diopter-spaced Depth-from-Focus (DfF) focal stack with sparse LiDAR depth on iPhone 13 Pro (A15 Bionic, 6 GB RAM). Before building DfF optimization or ML inference, we must resolve a critical AVFoundation hardware unknown on physical iPhone 13 Pro hardware: whether `AVCaptureDevice.DeviceType.builtInLiDARDepthCamera` supports `setFocusModeLocked(lensPosition:)` alongside `AVCaptureDepthDataOutput` in a single session, or whether a fast sequential session handoff between `builtInWideAngleCamera` and `builtInLiDARDepthCamera` is required.

## What Changes

- **Hardware Capability Spike**: Build a minimal Swift/AVFoundation iOS capture app for physical iPhone 13 Pro that probes and logs whether `builtInLiDARDepthCamera` supports locked manual lens positions across a diopter-spaced sweep while streaming `AVCaptureDepthDataOutput`, with an automated fallback to a sequential `builtInWideAngleCamera` sweep followed by a `builtInLiDARDepthCamera` depth snapshot.
- **Locked Multimodal Capture Pipeline**: Lock exposure (`setExposureModeCustom`) and white balance (`setWhiteBalanceModeLocked`) prior to sweeping, capture 10–15 RGB frames sampled uniformly in diopters (`1/d`) across a near-to-far range, and capture paired LiDAR depth (`Float32` meters), confidence (`UInt8` `0`/`1`/`2`), `cameraIntrinsicMatrix`, and frame timestamps (`timestamp_ns`).
- **Scene Bundle v1 Export**: Persist each capture to a self-contained directory `scene_<YYYYMMDD_HHMMSS>_<id>/` (`metadata.json`, `rgb_frames/frame_XX.png`, `rgb_reference.png`, `lidar_depth.bin`, `lidar_confidence.bin`) and expose bundles via iOS Files / share export.
- **Bundle Verification Plan**: Specify a small Python sanity-check script (implemented during apply) to validate exported Scene Bundle v1 directories on macOS.

## Capabilities

### New Capabilities
- `multimodal-capture`: Manual diopter-spaced RGB focal stack capture with locked AE/AWB, paired LiDAR depth and confidence acquisition (`single_session` or `sequential_handoff`), and Scene Bundle v1 export on iPhone 13 Pro.

### Modified Capabilities
<!-- None -->

## Impact

- **Target Hardware**: Requires a physical iPhone 13 Pro (A15 Bionic, 6 GB RAM, Rear Wide + LiDAR); iOS Simulator cannot verify focus locking or LiDAR capture.
- **Codebase Footprint**: Establishes the initial Swift/AVFoundation iOS app target, `Info.plist` camera/Files-sharing permissions, and a macOS bundle validation script under `scripts/` (created during implementation, not planning).
- **Downstream Contract**: Locks in the `Scene Bundle v1` schema (`schema_version: "1.0"`) and empirical `capture_mode` decision required before DfF and sensor-fusion development.
