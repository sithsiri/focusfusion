# Tasks

## 1. iOS Project Scaffold & Permissions

- [x] 1.1 Create the minimal Swift/SwiftUI iOS app project (`FocusFusionCapture`) targeting iOS 16+ / iPhone 13 Pro, with camera usage (`NSCameraUsageDescription`) and Files sharing (`UIFileSharingEnabled`, `LSSupportsOpeningDocumentsInPlace`) configured in `Info.plist`. Verify by building the target cleanly in Xcode for an iOS device destination.
- [x] 1.2 Implement a live camera preview view (`AVCaptureVideoPreviewLayer`) and minimal capture HUD showing current probe status, `capture_mode`, locked AE/AWB state, sweep progress, and last exported scene ID. Verify by launching on physical iPhone 13 Pro and confirming live preview renders without runtime permission errors.

## 2. AVFoundation Hardware Capability Probe

- [x] 2.1 Implement the startup capability probe for `AVCaptureDevice.DeviceType.builtInLiDARDepthCamera` with `AVCaptureDepthDataOutput` attached: log `isFocusModeSupported(.locked)`, `isLockingFocusWithCustomLensPositionSupported`, whether `setFocusModeLocked(lensPosition:)` physically changes `device.lensPosition` across `[0.1, 0.5, 0.9]`, and whether `AVDepthData` callbacks remain active. Verify by running on physical iPhone 13 Pro and inspecting logged probe diagnostics.
- [x] 2.2 Implement automatic capture-mode selection (`single_session` if concurrent locked focus + depth succeeds, else `sequential_handoff` with measured `handoff_duration_ms`). Verify by running on device and confirming `metadata.json` records the deterministic `probe` object and `capture_mode`.

## 3. Locked AE/AWB & Diopter-Spaced Capture Pipeline

- [x] 3.1 Implement pre-sweep exposure locking (`setExposureModeCustom(duration:iso:)`) and white balance locking (`setWhiteBalanceModeLocked(with:)`) using current settled AE/AWB values, and verify via frame-by-frame inspection that exposure/WB values remain constant across all frames in a capture.
- [x] 3.2 Implement uniform diopter (`1/d`) sweep scheduling for 10–15 frames across near-to-far range, calling `setFocusModeLocked(lensPosition:)`, waiting for lens settle, capturing each frame inside an `autoreleasepool`, and recording `lens_position`, `actual_lens_position`, `target_diopter`, and monotonic `timestamp_ns`. Verify on device by checking that focus visibly shifts near-to-far across `frame_00.png`..`frame_XX.png` and `actual_lens_position` tracks commanded targets.
- [x] 3.3 Implement paired LiDAR acquisition (`AVCaptureDepthDataOutput`) converting depth to `kCVPixelFormatType_DepthFloat32` (little-endian `Float32` meters), extracting/mapping `UInt8` confidence (`0`/`1`/`2`), and capturing `rgb_reference.png`, `cameraIntrinsicMatrix` (RGB + LiDAR), and `timestamp_ns` (via either `single_session` or `sequential_handoff` from `builtInWideAngleCamera` to `builtInLiDARDepthCamera`). Verify on device that depth buffers have non-zero valid metric readings and matching dimensions.

## 4. Scene Bundle v1 Serializer & iOS Export

- [x] 4.1 Implement atomic `Scene Bundle v1` writer outputting `Documents/scene_<YYYYMMDD_HHMMSS>_<id>/` with `metadata.json` (`schema_version: "1.0"`), `rgb_frames/frame_XX.png`, `rgb_reference.png`, `lidar_depth.bin`, and `lidar_confidence.bin`. Verify on device that a completed capture creates all expected files with no partial/corrupt staging folders left behind.
- [x] 4.2 Add iOS Files visibility and an in-app Share / Export action (`ShareLink` or `UIActivityViewController`) for any saved `scene_*` bundle. Verify by transferring a captured bundle from iPhone 13 Pro to macOS via AirDrop or Finder File Sharing.

## 5. Offline Bundle Verification Script & On-Device Sign-Off

- [x] 5.1 Implement a small Python sanity-check script (`scripts/verify_scene_bundle.py`) that takes a `scene_*` directory path, validates `metadata.json` against `schema_version == "1.0"`, checks all `rgb_frames/frame_XX.png` and `rgb_reference.png` files exist and have consistent dimensions, checks `lidar_depth.bin` (`width * height * 4` bytes, finite positive meter range) and `lidar_confidence.bin` (`width * height` bytes, values in `{0, 1, 2}`), and verifies monotonic `target_diopter` and `timestamp_ns`. Verify by running the script against a real bundle exported from iPhone 13 Pro with exit code `0`.
