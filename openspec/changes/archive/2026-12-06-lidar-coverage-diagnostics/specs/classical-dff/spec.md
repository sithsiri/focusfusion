# Spec Delta

## ADDED Requirements

### Requirement: Low-LiDAR-Coverage Banner in Depth Comparison and Bundle List
When a Scene Bundle v1 has `0%` or critically low (`< 5%`) valid finite LiDAR pixels, `DepthComparisonView` and `BundleListView` SHALL explicitly surface the observed LiDAR valid-pixel coverage percentage and cause guidance (minimum `~0.70 m` LiDAR range or occluded/reflective surface) instead of showing only a black depth image or silently omitting metrics.

#### Scenario: DepthComparisonView explains missing or sparse LiDAR depth
- **WHEN** a user opens `DepthComparisonView` for a scene with `0%` or `< 5%` valid LiDAR pixels (such as a `< 0.70 m` capture or edge-only specular artifact)
- **THEN** `DepthComparisonView` displays the exact valid LiDAR pixel count/percentage (e.g., `0%` or `2.3%`) and explains that targets closer than `~0.70 m` or specular/occluded surfaces produce `NaN` LiDAR pixels

#### Scenario: BundleListView distinguishes missing LiDAR from valid LiDAR metrics
- **WHEN** `BundleListView` renders a row whose `dff_run_metadata.json` has `lidar_metrics == nil` or whose `lidar_depth.bin` has critically low valid pixel coverage
- **THEN** the row displays a subtle `No LiDAR` or low-coverage indicator rather than appearing identical to an un-evaluated bundle

## MODIFIED Requirements

### Requirement: In-App Focus Calibration Workflow
The iOS app SHALL provide an in-app Focus Calibration workflow accessible directly from the app UI whenever the capture pipeline is not busy, enabling users to calibrate from newly captured guided focal-sweep + LiDAR scenes, existing saved `Scene Bundle v1` captures on device, or a combination of both without external Python tooling. Near-range calibration guidance MUST target `>= 0.75 m` (`~0.75–1.0 m`) so captured scenes fall above the `~0.70 m` `AVCaptureDepthDataOutput` LiDAR minimum depth floor.

#### Scenario: User launches calibration workflow from app UI
- **WHEN** the user opens Focus Calibration from the main camera view or bundle list
- **THEN** the app presents the current active calibration summary (source, model type, `(machineId, cameraPosition)`, and usable range), a guided capture workflow for Near (`~0.75–1.0 m`), Mid (`~1.2–2.0 m`), and Far (`~2.5–4.5 m`) textured targets, and a selectable list of compatible saved `Scene Bundle v1` captures on device

#### Scenario: Guided calibration capture reports diopter-band coverage
- **WHEN** the user captures or selects one or more calibration bundles
- **THEN** the calibration workflow summarizes valid sample counts across Near (`1.0–1.4 D`, i.e., `~0.70–1.0 m`), Mid (`0.5–1.0 D`), and Far (`0.2–0.5 D`) distance bands (and highlights when a captured bundle yielded insufficient valid LiDAR pixels) so the user can capture missing depth ranges before fitting or proceed with fitting
