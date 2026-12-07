# Proposal

## Why

Hand-held Depth-from-Focus (DfF) produces metric depth directly from focal sweeps without needing LiDAR or learned scale priors, whereas Monocular Depth Foundation Models (Mono-FMs) excel on single RGB frames but differ in metric accuracy, near-field behavior, and runtime cost. Before comparing or fusing depth representations in the downstream Spatial Reasoning Benchmark, we need a rigorous Depth & 3D Benchmark over 30–60 captured handheld indoor, tabletop, and hallway Scene Bundles to quantify where on-device classical DfF, offline neural DfF, relative Mono-FMs, and metric Mono-FMs succeed or fail against high-confidence LiDAR ground truth, and to export standardized metric Mono-FM depth maps into each Scene Bundle.

## What Changes

- Define an offline Depth & 3D Benchmark evaluation pipeline operating on multi-scene Scene Bundle v1 datasets captured from changes `01` and `02`.
- Add standardized inference/loading adapters for four method families:
  1. On-device classical DfF (`dff_depth.bin` from `02`).
  2. Offline neural DfF (pretrained DFV, FocusMamba, or AiF-DepthNet over exported `rgb_frames/` focal stacks).
  3. Relative Monocular Depth Foundation Models (e.g., Depth Anything V2 Small/Large) evaluated with raw/median-scaled and affine least-squares alignment.
  4. Metric Monocular Depth Foundation Models (e.g., Apple Depth Pro using saved `intrinsics.rgb`).
- Add stratified 2D depth metrics (`AbsRel`, `SqRel`, `RMSE`, `RMSE_log`, `delta < 1.25 / 1.25^2 / 1.25^3`) against `lidar_confidence >= 1` and `== 2` projected onto the RGB grid via `intrinsics.lidar` and `intrinsics.rgb`, plus range (`<0.5m` vs `0.5-3.0m`) and failure-mode breakdowns (low-texture surfaces, handheld motion).
- Add 3D point-cloud back-projection via `intrinsics.rgb` (and `intrinsics.lidar` for the native LiDAR reference cloud), Chamfer Distance and F-score evaluation against LiDAR point clouds, and inspectable `.ply` exports.
- Export standardized `mono_fm_depth.bin` (float32 meters aligned to the `(H_rgb, W_rgb)` RGB reference grid matching `dff_depth.bin`) back into each Scene Bundle for Spatial Reasoning Benchmark VQA evaluation alongside CSV/JSON summary tables and comparison plots.
- Optionally profile CoreML Depth Anything V2 Small on iPhone 13 Pro for latency, peak RAM, and thermal state comparison against on-device classical DfF.

## Capabilities

### New Capabilities

- `depth-3d-evaluation`: Multi-scene 2D depth benchmarking, 3D point-cloud reconstruction evaluation, failure-mode stratification, `mono_fm_depth.bin` bundle export for the Spatial Reasoning Benchmark, and optional CoreML mobile systems profiling across Scene Bundle v1 datasets.

### Modified Capabilities

## Impact

- **Scene Bundle v1 datasets**: Reads `metadata.json`, `rgb_reference.png`, `rgb_frames/`, `lidar_depth.bin`, `lidar_confidence.bin`, and `dff_depth.bin`; writes `mono_fm_depth.bin` (float32 meters) into each scene directory without altering existing capture files.
- **Downstream Spatial Reasoning Benchmark**: Unblocks VQA evaluation by providing standardized, metric-calibrated `mono_fm_depth.bin` maps in every Scene Bundle.
- **Evaluation outputs**: Produces per-scene and aggregate CSV/JSON benchmark tables, plots, and `.ply` 3D point clouds in an evaluation output directory.
- **Optional iOS harness**: Adds an isolated optional CoreML benchmark target/script for Depth Anything V2 Small systems metrics on iPhone 13 Pro, without modifying the core capture pipeline.
