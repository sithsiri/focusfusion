# Design

## Context

FocusFusion requires tightly paired, photometrically consistent focal-stack RGB frames and metric LiDAR depth from an iPhone 13 Pro (A15 Bionic, 6 GB RAM). In AVFoundation, `AVCaptureDevice.DeviceType.builtInLiDARDepthCamera` pairs the wide camera with LiDAR depth streaming (`AVCaptureDepthDataOutput`), whereas `AVCaptureDevice.DeviceType.builtInWideAngleCamera` exposes full manual focus control (`setFocusModeLocked(lensPosition:)`). It is an empirical device/OS question whether `builtInLiDARDepthCamera` permits arbitrary `lensPosition` locking while `AVCaptureDepthDataOutput` is active, or whether changing lens position is disallowed/ignored on that virtual device. Resolving this with real measurements on an iPhone 13 Pro prevents building downstream DfF or sensor fusion on invalid hardware assumptions.

## Goals / Non-Goals

**Goals:**
- Empirically determine on physical iPhone 13 Pro whether `builtInLiDARDepthCamera` supports `setFocusModeLocked(lensPosition:)` alongside `AVCaptureDepthDataOutput` (`single_session`) or requires a sequential handoff (`sequential_handoff`).
- Capture 10–15 RGB frames uniformly spaced in diopters (`1/d`) with locked exposure (`setExposureModeCustom`) and locked white balance (`setWhiteBalanceModeLocked`).
- Capture paired LiDAR depth (`Float32` meters), confidence (`UInt8` `0`/`1`/`2`), `cameraIntrinsicMatrix`, and `timestamp_ns`.
- Export a self-contained `Scene Bundle v1` directory (`schema_version: "1.0"`) transferable via iOS Files / Share Sheet, with an offline Python sanity-check script specified for macOS verification.

**Non-Goals:**
- Implementing Depth-from-Focus (DfF), focus-measure operators, optical calibration fitting, or neural depth fusion.
- Real-time 30+ fps capture, continuous video recording, or multi-scene batching.
- Android or iOS Simulator support (hardware spike targets physical iPhone 13 Pro only).
- Complex UI/UX beyond live preview, capability diagnostics readout, capture trigger, progress state, and export action.

## Decisions

### 1. Dual-Path Capture Coordinator with Upfront Capability Probe
- **Probe on session setup**: Inspect `builtInLiDARDepthCamera` for `isFocusModeSupported(.locked)`, `isLockingFocusWithCustomLensPositionSupported`, and run a short active test sweep (`lensPosition` e.g. `0.1`, `0.5`, `0.9`) while `AVCaptureDepthDataOutput` is attached, verifying that `device.lensPosition` actually moves and `AVDepthData` callbacks continue delivering valid frames.
- **Path A (`single_session`)**: Keep one `AVCaptureSession` on `builtInLiDARDepthCamera` with `AVCaptureVideoDataOutput` (or `AVCapturePhotoOutput`) + `AVCaptureDepthDataOutput`. Lock AE/AWB once, step `setFocusModeLocked(lensPosition:)` across N diopter steps, capture each settled RGB frame, and record the paired LiDAR depth frame + `rgb_reference.png`.
- **Path B (`sequential_handoff`)**: If Path A is unsupported or `lensPosition` does not move/settle reliably, run Step 1 on `builtInWideAngleCamera` (lock AE/AWB, execute the N-frame diopter sweep), then perform a fast session reconfiguration (`beginConfiguration()` / swap input to `builtInLiDARDepthCamera` + attach `AVCaptureDepthDataOutput` / `commitConfiguration()`) and capture the LiDAR depth snapshot + paired `rgb_reference.png`. Record `handoff_duration_ms` in `metadata.json`.
- **Alternative considered**: Using `ARSession` (`ARWorldTrackingConfiguration` with `.sceneDepth`) exclusively. Rejected for the primary spike because `ARSession` owns camera focus/AE policies and restricts manual `setFocusModeLocked(lensPosition:)` across arbitrary diopter ranges. However, note that `AVCaptureDepthDataOutput` exposes `AVDepthData` (`depthDataMap` convertible to `kCVPixelFormatType_DepthFloat32`) and frame-level `depthDataQuality` / `depthDataAccuracy`; if per-pixel confidence auxiliary data is absent from `AVDepthData` on the target iOS version, the capture coordinator will either read the depth confidence attachment if available or populate `lidar_confidence.bin` (`UInt8` `0`/`1`/`2`) deterministically from `AVDepthData.depthDataQuality` (e.g., `0` for invalid/NaN/zero depth, `1` for `.low`, `2` for `.high`) and record `"confidence_source"` in `metadata.json`.

### 2. Uniform Diopter Sampling & Focus Settle Strategy
- Sample N in `[10, 15]` targets uniformly in diopters `D_k = D_near - k * (D_near - D_far) / (N - 1)` (e.g., `D_near = 4.0 m^-1` [0.25 m] to `D_far = 0.2 m^-1` [5.0 m] or `0.0` infinity, mapped monotonically to `lensPosition` in `[0.0, 1.0]` using a configurable/linear or device-calibrated table recorded in `metadata.json`).
- Use `setFocusModeLocked(lensPosition:)` completion handler plus a small settle check (`abs(device.lensPosition - target) < eps` or configurable settle delay) before grabbing the next `CVPixelBuffer` from `AVCaptureVideoDataOutput` to avoid motion/focus-actuator blur while keeping total sweep time low (~1–2 s).
- Express all timestamps in monotonic nanoseconds (`CMTimeGetSeconds` relative or `clock_gettime_nsec_np(CLOCK_UPTIME_RAW)` mapped to `CMSampleBufferGetPresentationTimeStamp`) so RGB frames and LiDAR depth timestamps share a single monotonic clock domain.

### 3. Scene Bundle v1 On-Disk Layout & Schema
Every capture writes to `Documents/scene_<YYYYMMDD_HHMMSS>_<id>/` (staging in a temp folder and moving into place on completion):

```text
scene_<YYYYMMDD_HHMMSS>_<id>/
├── metadata.json
├── rgb_reference.png
├── lidar_depth.bin
├── lidar_confidence.bin
└── rgb_frames/
    ├── frame_00.png
    ├── frame_01.png
    └── ... (10 to 15 frames)
```

**`metadata.json` (`schema_version`: `"1.0"`)**:
- `schema_version`: `"1.0"`
- `scene_id`: `"scene_<YYYYMMDD_HHMMSS>_<id>"`
- `created_at_iso8601`: UTC timestamp string
- `device`: `{ "model": "iPhone 13 Pro", "machine_id": "iPhone14,2", "os_version": "...", "ram_bytes": ... }`
- `probe`: `{ "lidar_device_supports_locked_focus": bool, "lidar_lens_position_moved": bool, "concurrent_depth_active": bool, "notes": "..." }`
- `capture_mode`: `"single_session"` | `"sequential_handoff"`
- `handoff_duration_ms`: number | null
- `intrinsics`:
  - `rgb`: `{ "width": int, "height": int, "matrix_3x3_row_major": [9 floats], "reference_dimensions": [w, h] }`
  - `lidar`: `{ "width": int, "height": int, "matrix_3x3_row_major": [9 floats], "reference_dimensions": [w, h] }`
- `locked_exposure`: `{ "duration_seconds": float, "iso": float }`
- `locked_white_balance`: `{ "red_gain": float, "green_gain": float, "blue_gain": float }`
- `focal_sweep`:
  - `frame_count`: int (10–15)
  - `diopter_range`: `[d_near, d_far]`
  - `frames`: array of `{ "frame_index": int, "file": "rgb_frames/frame_XX.png", "lens_position": float, "actual_lens_position": float, "target_diopter": float, "timestamp_ns": int }`
- `lidar`:
  - `depth_file`: `"lidar_depth.bin"`
  - `confidence_file`: `"lidar_confidence.bin"`
  - `reference_rgb_file`: `"rgb_reference.png"`
  - `width`: int, `height`: int
  - `depth_dtype`: `"float32_le"`, `depth_unit`: `"meters"`
  - `confidence_dtype`: `"uint8"`, `confidence_values`: `[0, 1, 2]`
  - `confidence_source`: `"per_pixel"` | `"depth_data_quality_mapped"`
  - `depth_quality`: `"low"` | `"high"`
  - `depth_accuracy`: `"relative"` | `"absolute"`
  - `is_filtered`: bool
  - `timestamp_ns`: int

**Binary formats**:
- `lidar_depth.bin`: raw row-major little-endian `Float32` array of length `width * height` (`width * height * 4` bytes) in meters.
- `lidar_confidence.bin`: raw row-major `UInt8` array of length `width * height` (`width * height` bytes), values restricted to `{0, 1, 2}`.
- `rgb_frames/frame_XX.png` & `rgb_reference.png`: lossless 8-bit sRGB PNGs (orientation normalized or explicitly documented, dimensions matching `intrinsics.rgb`).

### 4. Memory & Export Strategy (6 GB RAM Budget)
- Stream/encode each `CVPixelBuffer` to PNG incrementally (or keep at most 10–15 frames buffered cleanly in an `autoreleasepool`) rather than retaining uncompressed BGRA buffers indefinitely, avoiding memory pressure on the 6 GB iPhone 13 Pro.
- Enable `UIFileSharingEnabled` and `LSSupportsOpeningDocumentsInPlace` in `Info.plist` so `Documents/scene_*/` appears in the iOS Files app and Finder; provide an in-app Share button (`UIActivityViewController` / `ShareLink`) for quick AirDrop transfer to macOS.

## Risks / Trade-offs

- [User or camera motion during `sequential_handoff` introduces parallax/pose offset between RGB sweep and LiDAR snapshot] -> Minimize handoff reconfiguration latency (target < 500 ms), capture `rgb_reference.png` simultaneously with the LiDAR snapshot so downstream alignment can register the focal stack to `rgb_reference.png`, and warn the user to hold steady during capture.
- [`lensPosition` `[0.0, 1.0]` to physical diopter `[1/d]` mapping is non-linear and varies slightly with temperature/unit] -> Log both `target_diopter` and commanded/actual `lens_position` in `metadata.json` so downstream calibration can refine the diopter curve without re-capturing.
- [`AVDepthData` in `AVCaptureDepthDataOutput` may not provide a separate per-pixel confidence map (unlike `ARFrame.sceneDepth.confidenceMap`)] -> Check for auxiliary confidence data at runtime; if unavailable, derive `UInt8` (`0`/`1`/`2`) from finite/valid depth mask + `AVDepthData.depthDataQuality` and record `confidence_source` explicitly in `metadata.json`.
- [PNG encoding of 15 high-res frames on-device could stall or spike memory] -> Wrap each frame conversion in `autoreleasepool`, select a spike-appropriate RGB preset (e.g., 1920x1440 / `.photo` or `.hd1920x1080` 4:3 binned mode matching sensor aspect), and measure total capture + export time on device.
