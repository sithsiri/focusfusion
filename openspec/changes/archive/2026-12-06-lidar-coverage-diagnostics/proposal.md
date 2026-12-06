# Proposal

## Why

On iPhone Pro devices using `AVCaptureDepthDataOutput` with `builtInLiDARDepthCamera` and `isFilteringEnabled = false`, LiDAR depth returns `NaN` (mapped to confidence `0`) for targets closer than ~`0.70 m`. When a user captures a close-range tabletop or near-field calibration scene (`< 0.70 m`), FocusFusionCapture currently proceeds silently without warning, producing `0%` (or tiny edge-artifact) LiDAR coverage, omitting `lidar_metrics` from `dff_run_metadata.json`, and showing a blank black LiDAR preview after capture—while `FocusCalibrationView` explicitly instructs users to shoot Near targets at `~0.3–0.6 m` inside that blind zone.

## What Changes

- Compute lightweight live LiDAR valid-pixel coverage (`validFraction`, `minMeters`, `medianMeters`) from incoming `AVDepthData` frames during preview (in `single_session` mode) and display a non-blocking HUD warning pill/banner in `ContentView` when valid LiDAR coverage falls below a threshold (e.g., `< 15%`) or when the scene appears too close (`< 0.70 m`).
- Record LiDAR valid-pixel coverage diagnostics (`valid_pixel_count`, `total_pixel_count`, `valid_fraction`, and observed depth min/median when non-empty) on the captured snapshot and surface a post-capture warning banner in `ContentView`, `BundleListView`, and `DepthComparisonView` whenever a capture has zero or critically low (`< 5%`) valid LiDAR coverage (explaining the `~0.70 m` minimum range or possible LiDAR obstruction).
- Add an optional diagnostic toggle / configuration investigation note in `CameraSessionCoordinator` (and Diagnostics sheet) to inspect `AVCaptureDepthDataOutput.isFilteringEnabled` behavior and expose live LiDAR valid-pixel stats in the Diagnostics sheet without altering the default unfiltered (`isFilteringEnabled = false`) capture contract unless explicitly toggled.
- Update `FocusCalibrationView` Near-band guidance from `~0.3–0.6 m` to `~0.75–1.0 m` (with clear explanation of the `~0.70 m` `AVCaptureDepthDataOutput` floor) so calibration captures actually produce valid LiDAR ground-truth samples.

## Capabilities

### New Capabilities
- None (extends existing capture and calibration/preview capabilities).

### Modified Capabilities
- `multimodal-capture`: Add live preview LiDAR valid-pixel coverage telemetry and low-coverage / close-range warning state during `single_session` preview and post-capture bundle creation.
- `classical-dff`: Surface explicit low-LiDAR-coverage diagnostics in `DepthComparisonView` / `BundleListView` and align `FocusCalibrationView` Near-band distance guidance (`>= 0.75 m`) with `builtInLiDARDepthCamera` minimum range.

## Impact

- Affected iOS files: `CameraSessionCoordinator.swift`, `DepthBufferConverter.swift`, `DepthMetricsAndPreview.swift`, `ContentView.swift`, `DepthComparisonView.swift`, `BundleListView.swift`, `FocusCalibrationView.swift`, `CaptureModels.swift`, and unit tests in `FocusFusionCaptureTests/`.
- Backward compatibility: Existing `Scene Bundle v1` schema (`metadata.json`, `lidar_depth.bin`, `lidar_confidence.bin`) and `dff_run_metadata.json` remain backwards-compatible; any added coverage fields in `metadata.json` (`lidar` block) are optional/additive.
