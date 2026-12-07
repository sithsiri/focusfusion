# Design

## Context

See `proposal.md` for motivation. In the current codebase:
- `DiopterSchedule` (`defaultNearDiopter = 4.0`, `defaultFarDiopter = 0.2`) and `CalibrationLUT` (`minDiopter > 0`) prevent scheduling `0.0 D` (infinity).
- `DffShaders.metal` (`evaluateLutWorking` followed by `upsampleDepthToFloatBuffer`) converts `invD -> 1.0f / invD` at working resolution and then bilinearly samples the resulting depth texture, which would bleed `Float.greatestFiniteMagnitude` or `inf` into finite neighbors if `0.0 D` were converted before upsampling.
- `CameraSessionCoordinator` hardcodes `builtInLiDARDepthCamera` / `builtInWideAngleCamera`, and `CalibrationLUT` persists overrides to a single `Documents/calibration_lut.json` file.

## Goals / Non-Goals

**Goals:**
- Expose frame count (`10–24`), near/far diopter range (supporting `0.0 D` / `∞` far bound), and non-fixed-focus camera selection in `ContentView`.
- Support `0.0 D` in `CalibrationLUT`, `DiopterSchedule`, `DffShaders.metal`, and downstream depth consumers (`DffDepthBinary`, `DepthMetricsAndPreview`, `FocusRendering`) without division-by-zero or bilinear interpolation artifacts.
- Support capturing focal-stack bundles on any on-board non-fixed-focus camera (falling back to a uniform `lensPosition` sweep when uncalibrated, and omitting LiDAR when unavailable) while gating DfF depth execution on a compatible per-camera `CalibrationLUT`.
- Store user-calibrated LUTs per `cameraPosition` without clobbering other cameras.

**Non-Goals:**
- Reprojecting `builtInLiDARDepthCamera` depth maps onto `telephoto` or `ultraWide` intrinsics for automatic cross-lens LiDAR calibration (out of scope for this change; non-wide cameras can capture focal stacks + all-in-focus immediately, and run DfF once a compatible LUT is created/imported for that `cameraPosition`).
- Supporting fixed-focus cameras that reject `setFocusModeLocked(lensPosition:)`.

## Decisions

### 1. Diopter-Space Upsampling and `0.0 D -> Float.greatestFiniteMagnitude`
- **Decision:** In `DffShaders.metal`, compute and clamp `invD` at working resolution (`evaluateLutWorking` -> `invDWorking` texture), bilinearly upsample `invDWorking` in `upsampleDepthToFloatBuffer`, and perform the `invD -> meters` conversion at the final full-resolution pixel:
  - If `invD <= 0.0f`, write `FLT_MAX` (`Float.greatestFiniteMagnitude`).
  - Otherwise, write `1.0f / invD`.
- **Rationale:** Bilinearly interpolating reciprocal distance (`1/d`, which is linear in `lensPosition`) is physically well-behaved and avoids `FLT_MAX` / `inf` bleed into adjacent finite pixels. Using `Float.greatestFiniteMagnitude` preserves `isFinite == true` while representing "infinity" in `Float32`.
- **Downstream guards:**
  - `DepthMetricsAndPreview`: filter ground-truth comparison and colormap normalization to a finite display/metric ceiling (e.g., `<= maxDisplayDepthM` such as `20.0 m` or `50.0 m`) so `Float.greatestFiniteMagnitude` pixels render cleanly as the far end of the colormap without skewing `AbsRel`/`RMSE` or histogram min/max.
  - `FocusRendering`: update the `(0.1...20).contains(depth)` validity check so `Float.greatestFiniteMagnitude` pixels are treated as valid far-infinity pixels rather than rejected as invalid.
  - `DffDepthBinary`: report `maxDepthM` or cap summary stats cleanly when `Float.greatestFiniteMagnitude` pixels exist.
- **Alternatives considered:** Clamping `minDiopter` to `0.01 D` (100 m) everywhere; rejected because the user explicitly wants `0.0 D` to map to `Float.greatestFiniteMagnitude` (`∞`) and avoid arbitrary finite caps in the exported depth array.

### 2. Relaxing `CalibrationLUT` and `DiopterSchedule` for `0.0 D`
- **Decision:**
  - In `CalibrationLUT.calibratedDiopterRange` and `CalibrationLUT.decode(from:)`, allow `minDiopter >= 0.0` (while still requiring `minDiopter < maxDiopter` and `maxDiopter > 0`).
  - When `domain.minDiopter > 0` in a legacy LUT (like the bundled `0.2 D` LUT) or when `0.0 D` is requested, allow `CalibrationLUT` to report whether `0.0 D` is reachable within `[uMin, uMax]` (since `reciprocalDistance(at: 0.8343) == 0.0` on the bundled `back_wide` curve), and update `Resources/calibration_lut.json` `min_diopter` to `0.0` (or compute the lower diopter bound as `max(0.0, min(invD(uMin), invD(uMax)))` when `domain.minDiopter == 0.0`).
  - `DiopterSchedule.build` validates `nearDiopter > farDiopter >= 0.0`.
- **Rationale:** On the bundled iPhone 13 Pro `back_wide` LUT (`a = -15.7434, b = 13.1352`), `u = 0.8343` already corresponds to `0.0 D` within `[0.0, 1.0]`, so no extrapolation is required.

### 3. On-Board Non-Fixed-Focus Camera Discovery & Capture Flow
- **Decision:**
  - Discover candidate cameras via `AVCaptureDevice.DiscoverySession` for `.back` and `.front` video devices (covering `.builtInLiDARDepthCamera`, `.builtInWideAngleCamera`, `.builtInTelephotoCamera`, `.builtInUltraWideCamera`, etc.), filtering to devices where `device.isFocusModeSupported(.locked) && device.isLockingFocusWithCustomLensPositionSupported`.
  - Deduplicate `builtInLiDARDepthCamera` and `builtInWideAngleCamera` into a single user-facing "Back Wide (LiDAR)" option (with `cameraPosition = "back_wide"`), while exposing other non-fixed-focus cameras with stable `cameraPosition` IDs (`back_telephoto`, `back_ultrawide`, `front_wide`, etc.).
  - When the selected camera is **not** `builtInLiDARDepthCamera`:
    - `CameraSessionCoordinator` runs in an RGB-only focal-sweep session (no `AVCaptureDepthDataOutput`), omitting `lidar_depth.bin` and `lidar_confidence.bin` from the Scene Bundle (or recording `lidar: nil` / unavailable in `metadata.json` — verify `SceneBundleWriter` optionality).
    - If `CalibrationLUT.loadActive(machineId:cameraPosition:)` returns a LUT, use `DiopterSchedule.build(...)`; otherwise, fall back to `DiopterSchedule.buildCalibrationSweep(frameCount:uMin:0.0,uMax:1.0)` so the user can still capture focal stacks and run all-in-focus/refocus rendering.

### 4. Per-Camera LUT Storage & DfF Gating
- **Decision:**
  - Store user-activated LUTs at `Documents/calibration_lut_<cameraPosition>.json`. For `back_wide`, `CalibrationLUT.loadUserOverride` checks `calibration_lut_back_wide.json` first and falls back to legacy `calibration_lut.json`.
  - Before running `MetalDffPipeline.processSceneBundle`, check `CalibrationLUT.loadActive(machineId: metadata.device.machineId, cameraPosition: metadata.cameraPosition)`. If `nil`, throw a descriptive `DffPipelineError.calibrationUnavailableForCamera(cameraPosition)` and surface a clear UI prompt in `ContentView`, `BundleListView`, and `DepthComparisonView` directing the user to calibrate that camera first.

### 5. Capture HUD UI (`ContentView`)
- **Decision:** Keep the main HUD compact by showing a summary pill/row in `controlsPanel` (e.g. `Back Wide • 24f • 4.0–0.0 D (0.25m–∞)`) that expands a clean popover/sheet or inline drawer with:
  - Camera picker (showing lens name, LiDAR badge if applicable, and LUT status badge).
  - Frame count stepper (`10–24`).
  - Near Diopter & Far Diopter controls (sliders/steppers + quick presets such as `Macro/Tabletop`, `Room`, `Full to ∞`, with `0.0 D` displayed as `∞`).

## Risks / Trade-offs

- **Risk:** `SceneBundleWriter` / `SceneBundleMetadata` or `verify_scene_bundle.py` may assume `lidar_depth.bin` is always present. → **Mitigation:** Audit `SceneBundleWriter` and `SavedSceneBundle` during implementation to ensure non-LiDAR bundles are cleanly supported and clearly labeled in `BundleListView` / `DepthComparisonView`.
- **Risk:** `FocusRendering` depth-band masking or `DepthMetricsAndPreview` colormap scaling could misbehave on `Float.greatestFiniteMagnitude`. → **Mitigation:** Add explicit `isFinite` + `<= maxFiniteDisplayDepth` caps in rendering/metrics/colormap helpers and unit-test `0.0 D` end-to-end.
- **Risk:** `builtInUltraWideCamera` or `front_wide` may report `isLockingFocusWithCustomLensPositionSupported == false` on some devices. → **Mitigation:** Capability-filter dynamically at runtime so fixed-focus cameras are never offered.
