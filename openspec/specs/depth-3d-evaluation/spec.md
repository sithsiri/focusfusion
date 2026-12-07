# depth-3d-evaluation Specification

## Purpose

Defines the Depth & 3D Benchmark over Scene Bundle v1 datasets, comparing on-device classical DfF, offline neural DfF, and monocular depth foundation models against LiDAR ground truth while exporting `mono_fm_depth.bin` for the Spatial Reasoning Benchmark.

## Requirements

### Requirement: Multi-Scene Bundle Ingestion and Validation

The evaluation pipeline MUST ingest Scene Bundle v1 directories (`metadata.json`, `rgb_reference.png`, `rgb_frames/`, `lidar_depth.bin`, `lidar_confidence.bin`, `dff_depth.bin`), validate RGB and LiDAR grid dimensions alongside `intrinsics.rgb` and `intrinsics.lidar`, project LiDAR ground truth onto the canonical RGB grid `(H_rgb, W_rgb)` via `project_lidar_to_grid`, and construct valid ground-truth masks stratified by `lidar_confidence >= 1` and `lidar_confidence == 2`.

#### Scenario: Valid Scene Bundle v1 ingestion
- **WHEN** the evaluator loads a directory containing all required Scene Bundle v1 files with matching RGB (`(H_rgb, W_rgb)`) and LiDAR (`(H_d, W_d)`) dimensions and valid intrinsics
- **THEN** it yields the RGB reference image, focal stack frame paths, float32 depth arrays (`dff_depth.bin` at `(H_rgb, W_rgb)` and native `lidar_depth.bin` at `(H_d, W_d)`), intrinsics (`intrinsics.rgb`, `intrinsics.lidar`), and separate boolean masks on `(H_rgb, W_rgb)` for projected `lidar_confidence >= 1` and `lidar_confidence == 2`

#### Scenario: Missing or malformed Scene Bundle artifact
- **WHEN** a Scene Bundle is missing a required file, has a mismatched binary buffer size, or lacks valid `intrinsics.rgb` / `intrinsics.lidar` in `metadata.json`
- **THEN** the pipeline records a structured validation error for that scene and skips corrupt metrics computation without crashing the batch run

### Requirement: Multi-Method Depth Estimation Execution

The pipeline SHALL execute or load depth predictions on the `(H_rgb, W_rgb)` grid for on-device classical DfF (`dff_depth.bin`), offline neural DfF on `rgb_frames/`, relative monocular foundation models with median-scaled and affine-aligned evaluation, and metric monocular models using `intrinsics.rgb`.

#### Scenario: Classical DfF and neural DfF execution
- **WHEN** a scene contains `dff_depth.bin` and focal stack images in `rgb_frames/`
- **THEN** the pipeline loads `dff_depth.bin` directly as metric meters at `(H_rgb, W_rgb)` and runs the configured neural DfF model over `rgb_frames/` to obtain a dense depth map resized to `(H_rgb, W_rgb)`

#### Scenario: Relative and metric Mono-FM alignment
- **WHEN** a relative Mono-FM (such as Depth Anything V2 Small/Large) and a metric Mono-FM (such as Apple Depth Pro) are evaluated on `rgb_reference.png`
- **THEN** the relative model is evaluated under both median-scaling and least-squares affine alignment to projected LiDAR valid pixels, while the metric model uses saved `intrinsics.rgb` without per-scene LiDAR scaling

### Requirement: Standardized Mono-FM Depth Export for Spatial Reasoning Benchmark

For every evaluated Scene Bundle, the pipeline MUST export a standardized `mono_fm_depth.bin` file containing float32 depth values in meters aligned to the canonical RGB reference grid `(H_rgb, W_rgb)` (matching `dff_depth.bin`) for downstream Spatial Reasoning Benchmark VQA consumption.

#### Scenario: Writing mono_fm_depth.bin to Scene Bundle
- **WHEN** the Mono-FM backend designated for the Spatial Reasoning Benchmark finishes predicting depth for a scene
- **THEN** the pipeline writes `<scene_dir>/mono_fm_depth.bin` as little-endian float32 meters with exact byte size `H_rgb * W_rgb * 4` matching `rgb_reference.png` and `dff_depth.bin`

#### Scenario: Preventing corrupt Spatial Reasoning Benchmark export
- **WHEN** a Mono-FM prediction contains non-finite values or unexpected spatial dimensions
- **THEN** the exporter rejects writing `mono_fm_depth.bin` and logs the validation failure for that scene

### Requirement: Stratified 2D Depth Accuracy and Failure-Mode Benchmarking

The evaluator SHALL compute AbsRel, SqRel, RMSE, RMSE_log, and `delta < 1.25`, `delta < 1.25^2`, `delta < 1.25^3` per scene and across the dataset, stratified by `lidar_confidence` level, range (`<0.5m` vs `0.5-3.0m`), and failure-mode tags (low-texture, handheld motion).

#### Scenario: Confidence and range stratification
- **WHEN** 2D metrics are computed for a scene with valid LiDAR pixels across near and mid ranges
- **THEN** the evaluator outputs separate metric rows for `lidar_confidence >= 1` and `lidar_confidence == 2`, as well as `<0.5m` near-field and `0.5-3.0m` mid-range subsets

#### Scenario: Failure-mode tag breakdown
- **WHEN** scenes carry metadata or computed attributes for low-texture surfaces or handheld inter-frame motion
- **THEN** aggregate summary tables include grouped accuracy metrics across each failure-mode stratum alongside overall dataset means and medians

### Requirement: 3D Point Cloud Back-Projection and Geometric Evaluation

The 3D evaluator MUST back-project RGB and depth maps into 3D point clouds using scaled `intrinsics.rgb` (and `intrinsics.lidar` for the native LiDAR reference cloud), compute Chamfer Distance and F-score against the LiDAR reference cloud, and export inspectable `.ply` files.

#### Scenario: Back-projection and 3D metric computation
- **WHEN** a predicted metric depth map on `(H_rgb, W_rgb)` and `rgb_reference.png` are back-projected with `intrinsics.rgb` on valid mask pixels
- **THEN** the evaluator produces colored 3D point clouds and computes symmetric Chamfer Distance and F-score at configured distance thresholds against the LiDAR ground-truth point cloud (back-projected with `intrinsics.lidar`)

#### Scenario: Inspectable PLY export
- **WHEN** 3D evaluation completes for a scene and method
- **THEN** binary or ASCII `.ply` point cloud files containing XYZ coordinates and RGB colors are saved for visual inspection in MeshLab or CloudCompare

### Requirement: Benchmark Aggregation, Reporting, and Optional On-Device Profiling

The benchmark runner SHALL emit reproducible CSV and JSON summary tables alongside diagnostic comparison plots, and SHALL support ingesting optional iPhone 13 Pro CoreML Depth Anything V2 Small latency, peak RAM, and thermal state logs for systems comparison.

#### Scenario: Summary table and plot generation
- **WHEN** evaluation finishes across the multi-scene dataset
- **THEN** the runner writes per-scene CSV/JSON records, method-level aggregate tables (including failure-mode and range splits), and visual comparison charts

#### Scenario: Optional mobile CoreML systems profiling integration
- **WHEN** an optional CoreML Depth Anything V2 Small profiling run on iPhone 13 Pro is executed and logged
- **THEN** the benchmark summary includes inference latency (ms), peak memory (MB), and thermal state alongside on-device classical DfF systems numbers
