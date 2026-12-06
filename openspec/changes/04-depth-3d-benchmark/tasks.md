# Tasks

## 1. Scene Bundle v1 Ingestion & Validation

- [x] 1.1 Implement Scene Bundle v1 dataset loader reading `metadata.json`, `rgb_reference.png`, `rgb_frames/`, `lidar_depth.bin`, `lidar_confidence.bin`, and `dff_depth.bin`, with scaled `intrinsics.rgb` / `intrinsics.lidar`, `project_lidar_to_grid` projection onto `(H_rgb, W_rgb)`, and stratified masks (`lidar_confidence >= 1`, `lidar_confidence == 2`). Verify by running unit tests on synthetic and sample Scene Bundle fixtures checking array shapes, dtypes, and validation error handling for missing/corrupt files.
- [x] 1.2 Implement failure-mode attribute extraction and metadata tagging (`<0.5m` vs `0.5-3.0m` depth masks, low-texture score from `rgb_reference.png` gradient statistics, and handheld motion score across `rgb_frames/`). Verify by running unit tests on controlled low-texture and shifted-stack synthetic fixtures and confirming deterministic tag outputs.

## 2. Depth Method Adapters & Alignment

- [x] 2.1 Implement the `ClassicalDfFAdapter` loading `dff_depth.bin` and the `NeuralDfFAdapter` wrapper supporting pretrained offline neural DfF inference (DFV / FocusMamba / AiF-DepthNet) over `rgb_frames/` resized to `(H_rgb, W_rgb)`. Verify by running adapter unit tests with mock checkpoints and verifying a single-scene smoke run produces finite `float32` meter predictions of shape `(H_rgb, W_rgb)`.
- [x] 2.2 Implement `RelativeMonoFMAdapter` (Depth Anything V2 Small/Large) with disparity-to-depth conversion plus median-scaled and least-squares affine alignment modes, and `MetricMonoFMAdapter` (Apple Depth Pro using `intrinsics.rgb`). Verify via unit tests confirming exact recovery under synthetic scale/shift transforms and verifying metric output shapes without LiDAR leakage for Depth Pro.

## 3. Spatial Reasoning Benchmark `mono_fm_depth.bin` Exporter

- [x] 3.1 Implement atomic `mono_fm_depth.bin` exporter writing little-endian `float32` depth in meters into each Scene Bundle directory with pre-write checks for shape `(H_rgb, W_rgb)`, finite values, and valid depth range. Verify by running round-trip write/read tests confirming byte length `H_rgb * W_rgb * 4` and rejecting NaN/shape-mismatched inputs.

## 4. 2D Metrics, 3D Point Clouds, and Reporting

- [x] 4.1 Implement 2D depth metrics (`AbsRel`, `SqRel`, `RMSE`, `RMSE_log`, `delta < 1.25`, `delta < 1.25^2`, `delta < 1.25^3`) stratified by `lidar_confidence` (`>= 1`, `== 2`), range (`<0.5m`, `0.5-3.0m`), and failure-mode tags. Verify against reference numerical test cases with known analytical metric values.
- [x] 4.2 Implement 3D back-projection using scaled `intrinsics.rgb` (and `intrinsics.lidar` for LiDAR), symmetric Chamfer Distance and F-score evaluation against LiDAR point clouds, and colored `.ply` export. Verify by testing zero-error identity clouds, shifted-plane analytical Chamfer/F-score cases, and parsing exported `.ply` headers/vertices.
- [x] 4.3 Implement multi-scene benchmark CLI runner outputting per-scene and aggregate CSV/JSON tables plus diagnostic comparison plots across all methods and strata. Verify by running end-to-end integration tests over a multi-scene fixture directory and confirming all CSV, JSON, `.ply`, `mono_fm_depth.bin`, and plot artifacts are generated.

## 5. Optional On-Device CoreML Profiling & Multi-Scene Execution

- [x] 5.1 Add optional iPhone 13 Pro CoreML Depth Anything V2 Small profiling script/harness and JSON schema ingestion into the systems comparison table (latency ms, peak RAM MB, thermal state alongside classical DfF). Verify by validating schema ingestion tests with sample device profile JSON logs (and optionally executing on a connected iPhone 13 Pro if available).
- [ ] 5.2 Run the full Depth & 3D Benchmark across the 30–60 captured Scene Bundles, populate `mono_fm_depth.bin` in every bundle for the Spatial Reasoning Benchmark, and archive summary tables/plots. Verify by inspecting the generated aggregate report for completeness (zero missing scenes) and validating `mono_fm_depth.bin` presence across all Scene Bundles.
