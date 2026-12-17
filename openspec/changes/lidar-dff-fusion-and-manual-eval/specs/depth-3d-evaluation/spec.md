# Spec Delta

## ADDED Requirements

### Requirement: Fused Depth Baseline Execution and Evaluation
The Depth & 3D Benchmark MUST support loading or generating `fused_depth.bin` via a `fused` adapter on the canonical `(H_rgb, W_rgb)` grid and reporting its 2D and 3D metrics alongside classical DfF, neural DfF, and monocular depth methods.

#### Scenario: Evaluating precomputed or on-the-fly fused depth
- **WHEN** the benchmark runner executes the `fused` adapter on a Scene Bundle containing `dff_depth.bin` and LiDAR data (with optional `dff_confidence.bin` and `fused_depth.bin`)
- **THEN** it loads `fused_depth.bin` or computes the parity Python fusion output on `(H_rgb, W_rgb)` and emits standard 2D stratified metrics, 3D Chamfer/F-score metrics, and `.ply` exports

### Requirement: Marker-Point Evaluation Against Manual Physical Ground Truth
When Scene Bundles contain `som_markers.json` entries with `manual_depth_m`, the benchmark evaluator SHALL support computing marker-point depth accuracy (`AbsRel`, `MAE`, `RMSE`, `±10%`, `±0.2m`) across all evaluated depth methods—including `lidar`, `classical_dff`, `fused`, and `mono_fm`—against physical ground truth.

#### Scenario: Comparing LiDAR, DfF, and Fused against manual measurements
- **WHEN** marker-point manual evaluation runs across Scene Bundles with `manual_depth_m` populated in `som_markers.json`
- **THEN** the evaluator samples each method's depth map (including projected `lidar_depth.bin` with coverage tracking) at each measured marker patch and emits per-marker and aggregate CSV/JSON error tables against `manual_depth_m`
