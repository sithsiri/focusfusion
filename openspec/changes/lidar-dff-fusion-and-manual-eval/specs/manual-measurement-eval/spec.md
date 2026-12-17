# Spec Delta

## Purpose

Defines retroactive Set-of-Mark physical distance entry (`manual_depth_m`) and non-circular evaluation scorecards comparing DfF, LiDAR, fused depth, and VLM answers against tape or laser measurements.

## ADDED Requirements

### Requirement: Retroactive SoM Marker Physical Measurement Persistence
The system SHALL allow users to record, edit, and clear physical ground-truth distances (`manual_depth_m` in meters, plus optional measurement method, slant-distance flag, and notes) on individual markers in `som_markers.json` while preserving `schema_version` `"1.0"` and backward compatibility with existing marker consumers.

#### Scenario: Recording a retroactive physical measurement on a tapped marker
- **WHEN** a user selects or taps a marker `[N]` in `SoMAnnotationView` on a saved Scene Bundle and enters a physical distance in meters (`m`) or centimeters (`cm`)
- **THEN** the system converts the value to positive meters (`manual_depth_m`) and persists it on marker `[N]` in `som_markers.json` without altering existing `dff_depth_m`, `lidar_depth_m`, or markers without manual measurements

#### Scenario: Backward compatibility when manual measurements are absent
- **WHEN** iOS or Python readers load a legacy `som_markers.json` that omits `manual_depth_m` and related manual metadata fields
- **THEN** decoding succeeds with `manual_depth_m` treated as `null`/`None` and all existing workflows behave unchanged

### Requirement: Optional Slant-to-Planar Depth Conversion
When a user marks a manual measurement as a Euclidean line-of-sight distance from the camera rather than planar Z-depth, the system SHALL convert the slant distance `r` to planar depth `Z` using the marker's normalized coordinates and `intrinsics.rgb`.

#### Scenario: Off-axis slant measurement converts to planar Z-depth
- **WHEN** a user enters a slant measurement `r > 0` for an off-center marker `(nx, ny)` and enables slant-to-Z conversion with valid `intrinsics.rgb`
- **THEN** the system computes `Z = r / sqrt(1 + ((u - cx) / fx)^2 + ((v - cy) / fy)^2)` in meters, stores the converted `manual_depth_m`, and records `manual_is_slant_distance: true`

### Requirement: In-App Manual Measurement Evaluation Scorecard
When one or more markers in a Scene Bundle have `manual_depth_m` recorded, the iOS app SHALL present a **Manual Measurement Evaluation** scorecard comparing `DfF`, `LiDAR`, `Fused` (when present), and logged VLM responses against `manual_depth_m`.

#### Scenario: Evaluating depth sources on markers where LiDAR is null
- **WHEN** a marker `[1]` has `manual_depth_m = 0.48` and `lidar_depth_m = null` (e.g., macro range) while `dff_depth_m` and `fused_depth_m` are finite positive
- **THEN** the scorecard displays `LiDAR: N/A`, reports per-marker absolute and percentage errors for `DfF` and `Fused` against `0.48 m`, and computes summary `MAE`, `RMSE`, `±10%`, and `±0.2m` pass rates across all manually measured markers

#### Scenario: Evaluating logged VLM predictions against manual ground truth
- **WHEN** `ondevice_vlm_runs.json` contains completed `metric_distance` or `depth_gap` runs for markers with `manual_depth_m`
- **THEN** the scorecard parses numeric meter predictions when available and reports each VLM run's error against `manual_depth_m` alongside the underlying depth-sensor errors
