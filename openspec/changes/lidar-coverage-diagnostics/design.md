# Design

## Context

Empirical inspection of 14 `Scene Bundle v1` captures on the connected iPhone 13 Pro (`iPhone14,2`, iOS 27.2.1) showed that `AVCaptureDepthDataOutput` with `builtInLiDARDepthCamera` and `isFilteringEnabled = false` enforces a hard minimum depth floor at `0.7004 m` (`~0.70 m`). Any target closer than `~0.70 m` produces `NaN` depth pixels (mapped to confidence `0` in `DepthBufferConverter`), which caused two close-range desk captures (`~0.32–0.56 m`) to record `0 / 76,800` valid pixels and a third capture (`~0.27–0.55 m`) to record only `1,733 / 76,800` (`2.3%`) specular/edge-artifact pixels on an adjacent laptop bezel. Meanwhile, `FocusCalibrationView` currently tells users to capture Near calibration targets at `~0.3–0.6 m`, guaranteeing empty LiDAR data. See `proposal.md` for motivation.

## Goals / Non-Goals

**Goals:**
- Provide real-time, low-overhead LiDAR coverage feedback during `single_session` preview so users know before pressing shutter if the scene is inside the `< 0.70 m` blind zone or the LiDAR sensor is blocked.
- Compute and surface clear post-capture LiDAR coverage warnings in `ContentView`, `DepthComparisonView`, `BundleListView`, and `DiagnosticsLogSheet` without failing or blocking RGB focal-stack capture.
- Expose a diagnostic-only `isFilteringEnabled` toggle (defaulting to `false`) in `DiagnosticsLogSheet` / coordinator for hardware testing without changing default `Scene Bundle v1` capture semantics.
- Align `FocusCalibrationView` Near-band target guidance (`~0.75–1.0 m`) with the `~0.70 m` LiDAR floor.

**Non-Goals:**
- Switching `CameraSessionCoordinator` from `AVCaptureDepthDataOutput` to `ARKit` (`ARSession` / `sceneDepth`) — `ARKit` cannot lock arbitrary `AVCaptureDevice.lensPosition` sweeps concurrently with `AVCaptureSession`.
- Rejecting or failing captures when LiDAR coverage is `0%` (standalone DfF captures should still succeed even without LiDAR).
- Retroactively modifying existing `Scene Bundle v1` files on disk.

## Decisions

### 1. Throttled Live Depth Coverage Sampling in `CameraSessionCoordinator` / `DepthBufferConverter`
- **Decision:** Add a lightweight `DepthCoverageSummary` helper (`validCount`, `totalCount`, `validFraction`, `minMeters`, `medianMeters` or `p10Meters`) that scans `Float32` (or `Float16` directly via `Float16` / `vImage` / strided sampling) depth buffers at a throttled cadence (e.g., every `~500 ms` during `.ready` preview when `captureMode == .singleSession`, skipped during active focal sweeps) on a background queue, publishing `liveLidarCoverage: LidarCoverageDiagnostics?` on `@MainActor`.
- **Rationale:** At `320×240` (`76,800` pixels), scanning every 4th pixel (`19,200` pixels) or full `76,800` pixels at 2 Hz takes `< 0.2 ms` and avoids allocating `Data` buffers (unlike `DepthBufferConverter.convert(_:)`). Skipping during `.sweeping` avoids any extra CPU load during focal sweeps.
- **Alternative considered:** Running `DepthBufferConverter.convert(_:)` on every depth callback (30 Hz). Rejected due to unnecessary `Data` allocations (`300 KB + 75 KB` per frame) and main-actor publish churn.

### 2. Non-Blocking Warning Thresholds and Hysteresis
- **Decision:** Trigger live HUD warning when `validFraction < 0.15` (`15%`), and post-capture critical warning when `validFraction < 0.05` (`5%`). Require 2 consecutive low or normal samples (simple 1-second hysteresis) before flipping the live warning banner to avoid flicker on borderline `~0.70 m` surfaces.
- **Rationale:** Normal unobstructed scenes at `0.75–3.5 m` in our 11 valid captures ranged from `53%` to `99.6%` (`40,781` to `76,525` of `76,800` pixels), whereas failed/artifact captures were `0%` and `2.3%`.

### 3. Additive Metadata & Computed Bundle Diagnostics
- **Decision:** Compute `LidarCoverageDiagnostics` directly from `ConvertedDepthBuffers` during capture (`CapturedLidarSnapshot`) and from `lidar_depth.bin` + `lidar_confidence.bin` when building `DepthPreviewPackage` (`DepthMetricsAndPreview.buildPreviewPackage`). Keep `metadata.json` schema backwards-compatible (optionally add `valid_pixel_count` / `valid_fraction` to `LidarMetadata` as optional `Codable` fields if persisted, while `DepthPreviewPackage` always computes coverage for both old and new bundles).
- **Rationale:** Computing coverage in `DepthMetricsAndPreview` ensures existing bundles already on the iPhone (`dd7eb5`, `d58b12`, `3bcac2`) immediately display accurate coverage diagnostics in `DepthComparisonView` without migration.

### 4. Calibration Band Alignment
- **Decision:** Update `CalibrationTargetBand.near` guidance in `FocusCalibrationView.swift` from `~0.3–0.6 m` (`> 2.0 D`) to `~0.75–1.0 m` (`1.0–1.4 D`), Mid to `~1.2–2.0 m` (`0.5–0.85 D`), and Far to `~2.5–4.5 m` (`0.2–0.4 D`)—or align `DiopterBandCoverage` in `FocusCalibrationFitter.swift` cleanly with a single shared band definition so UI hints and sample counters match.
- **Rationale:** `FocusCalibrationFitter` relies on paired high-confidence LiDAR pixels; directing users to `< 0.70 m` guarantees zero Near samples.

## Risks / Trade-offs

- **Risk:** Switching `isFilteringEnabled` via a diagnostics toggle changes `session` / `depthOutput` behavior for subsequent captures → **Mitigation:** Keep default `false` on app launch, label the toggle clearly as diagnostic-only in `DiagnosticsLogSheet`, and record `is_filtered` in `metadata.json` (already persisted).
- **Risk:** Updating Near diopter band thresholds could affect existing `FocusCalibrationFitter` unit tests → **Mitigation:** Inspect `DffPipelineTests.swift` and `FocusCalibrationFitter.swift` when applying so band definitions and tests stay consistent.
