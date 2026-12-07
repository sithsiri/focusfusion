# Design

## Context

Changes `01` and `02` establish Scene Bundle v1, capturing 30–60 handheld indoor, tabletop, and hallway scenes on iPhone 13 Pro with synchronized focal sweeps and ARKit/LiDAR depth. Each Scene Bundle contains `metadata.json` (including `cameraIntrinsicMatrix`, capture timestamps, lens/focus metadata, and depth grid dimensions), `rgb_reference.png`, `rgb_frames/` (focus-bracketed sweep frames), `lidar_depth.bin` (float32 meters), `lidar_confidence.bin` (uint8 ARKit confidence `{0, 1, 2}`), and `dff_depth.bin` (float32 meters from on-device classical DfF). The Depth & 3D Benchmark needs an offline Python evaluation harness (plus an optional on-device CoreML micro-benchmark) to compare classical DfF, neural DfF, and Monocular Depth Foundation Models (Mono-FMs) on both 2D accuracy and 3D geometry, and to write a standardized `mono_fm_depth.bin` back into each Scene Bundle for the downstream Spatial Reasoning Benchmark.

## Goals / Non-Goals

**Goals:**
- Benchmark four depth families uniformly against LiDAR ground truth (`lidar_confidence >= 1` and `== 2`) across 30–60 Scene Bundles:
  1. On-device classical DfF (`dff_depth.bin`).
  2. Offline neural DfF (pretrained DFV, FocusMamba, or AiF-DepthNet over `rgb_frames/`).
  3. Relative Mono-FMs (Depth Anything V2 Small/Large) under raw/median-scaled and least-squares affine alignment.
  4. Metric Mono-FMs (Apple Depth Pro using `intrinsics.rgb` focal length).
- Stratify 2D metrics (`AbsRel`, `SqRel`, `RMSE`, `RMSE_log`, `delta < 1.25`, `delta < 1.25^2`, `delta < 1.25^3`) by confidence (`>= 1`, `== 2`), depth range (`<0.5m` near-field vs `0.5-3.0m` mid-range), and failure-mode strata (low-texture surfaces, handheld motion).
- Evaluate 3D reconstruction quality by back-projecting RGB + depth maps via `intrinsics.rgb` (and `intrinsics.lidar` for the LiDAR reference cloud), computing symmetric Chamfer Distance and F-score against LiDAR point clouds, and exporting `.ply` point clouds.
- Export standardized `mono_fm_depth.bin` (little-endian float32 meters matching the `(H_rgb, W_rgb)` grid of `rgb_reference.png` and `dff_depth.bin`) into each Scene Bundle for the Spatial Reasoning Benchmark.
- Support optional iPhone 13 Pro CoreML Depth Anything V2 Small latency/RAM/thermal comparison against classical DfF.

**Non-Goals:**
- Training or fine-tuning neural DfF or Mono-FM weights on captured Scene Bundles (evaluation uses pretrained checkpoints only).
- Implementing VQA reasoning, prompting, or VLM evaluation logic for the Spatial Reasoning Benchmark inside this change.
- Modifying the core iOS capture pipeline or altering existing Scene Bundle v1 input files (`lidar_depth.bin`, `dff_depth.bin`, `rgb_frames/`, `metadata.json`).
- Requiring full-scene SLAM or multi-view pose optimization across separate captures; 3D evaluation compares single-sweep point clouds in the reference camera frame.

## Decisions

1. **Scene Bundle v1 Loader & Coordinate Alignment**:
   - `rgb_reference.png`, `rgb_frames/`, `dff_depth.bin`, and exported `mono_fm_depth.bin` share the canonical RGB reference grid `(H_rgb, W_rgb)` declared in `metadata.json` (`intrinsics.rgb`), with depth files stored as row-major little-endian `float32` meters.
   - `lidar_depth.bin` and `lidar_confidence.bin` are captured at native LiDAR resolution `(H_d, W_d)` with `intrinsics.lidar` (which has a distinct FOV/crop from `intrinsics.rgb`). Using `project_lidar_to_grid(...)` from `focusfusion_dff.bundle`, the loader projects LiDAR depth and confidence onto `(H_rgb, W_rgb)` via `K_lidar_scaled * inv(K_rgb_scaled)` for 2D stratified evaluation, and resizes model predictions bilinearly to `(H_rgb, W_rgb)` before computing 2D/3D metrics or writing `mono_fm_depth.bin`.
   - *Rationale*: Matches `02-classical-dff-calibration` and `03-ondevice-vlm-runner` (`SceneBundleV1Input.swift`), keeps `lidar_depth.bin` unmodified, avoids FOV-crop misalignment, and ensures `mono_fm_depth.bin` is byte-for-byte grid-compatible with `dff_depth.bin` and `rgb_reference.png` for the Spatial Reasoning Benchmark.

2. **Pluggable Depth Method Adapters & Alignment Modes**:
   - Define a uniform adapter interface returning metric `float32` depth maps `(H_rgb, W_rgb)` in meters:
     - `ClassicalDfFAdapter`: reads `dff_depth.bin` directly; zero-inference baseline.
     - `NeuralDfFAdapter`: runs pretrained DFV / FocusMamba / AiF-DepthNet on `rgb_frames/` (using focus distances/metadata when required by the checkpoint, or normalized focal-stack ordering).
     - `RelativeMonoFMAdapter`: runs Depth Anything V2 (Small/Large) on `rgb_reference.png` (inverting relative disparity to depth before scaling) and evaluates two explicit modes: (a) median-scaled (`s * pred`), and (b) affine least-squares (`a * pred + b`) fitted on projected valid LiDAR pixels (`lidar_confidence >= 1`), plus optional raw/uncalibrated disparity diagnostics.
     - `MetricMonoFMAdapter`: runs Apple Depth Pro on `rgb_reference.png` passing `fx` derived from `intrinsics.rgb` so predictions are directly metric without LiDAR fitting.
   - *Rationale*: Separates true metric generalization (Classical DfF, Neural DfF, Depth Pro) from oracle-aligned upper bounds (median/affine-aligned Depth Anything V2).

3. **Canonical Spatial Reasoning Benchmark Export (`mono_fm_depth.bin`)**:
   - Designate the primary metric Mono-FM backend (default: Apple Depth Pro using saved `intrinsics.rgb`; configurable to a fallback calibrated Mono-FM if Depth Pro is unavailable) as the source for `<scene_dir>/mono_fm_depth.bin`.
   - Write via atomic temp-file rename after asserting shape `(H_rgb, W_rgb)`, dtype `float32`, finite values on valid regions, and positive depth bounds.
   - *Rationale*: Spatial Reasoning Benchmark VQA requires metric depth in meters aligned with `rgb_reference.png` and `dff_depth.bin` without leaking LiDAR ground truth into test-time scale fitting.

4. **Stratified 2D & Failure-Mode Evaluation**:
   - Mask valid pixels per stratum on the projected LiDAR grid `(H_rgb, W_rgb)`: `conf >= 1` (`lidar_confidence >= 1` & `0 < lidar_depth < max_depth`), `conf == 2`, near-field (`0 < lidar_depth < 0.5`), and mid-range (`0.5 <= lidar_depth <= 3.0`).
   - Tag scenes with failure-mode attributes (`low_texture`, `handheld_motion`, `indoor_hallway`, `tabletop_near`) derived from `metadata.json` annotations or automated image/stack diagnostics (e.g., mean Sobel/Laplacian gradient variance for texture, optical-flow / homography residual across `rgb_frames/` for handheld motion).
   - *Rationale*: Explicitly surfaces the physical trade-offs between DfF (sensitive to low texture and inter-frame handheld motion) and Mono-FMs (immune to stack motion, potentially weaker on out-of-distribution close-range geometry).

5. **3D Point Cloud Back-Projection & Metrics**:
   - Back-project valid predicted pixels `(u, v, z)` on `(H_rgb, W_rgb)` using `intrinsics.rgb.scaled_to(W_rgb, H_rgb)` (`X = (u - cx) * z / fx`, `Y = (v - cy) * z / fy`, `Z = z`) with RGB colors from `rgb_reference.png`, and back-project native `lidar_depth.bin` using `intrinsics.lidar.scaled_to(W_d, H_d)` for the reference cloud (masked by `lidar_confidence >= 1` or `== 2`).
   - Downsample uniformly (e.g., voxel grid or fixed point budget) before computing symmetric Chamfer Distance and F-score (e.g., `tau = 0.02m` and `0.05m`) against the LiDAR point cloud, and export `.ply` files for visual inspection.
   - *Rationale*: Keeps 3D evaluation fast and geometrically exact across sensors with different crops/resolutions.

6. **Optional On-Device CoreML Profiling**:
   - Provide a standalone optional CoreML benchmark harness/schema for Depth Anything V2 Small on iPhone 13 Pro capturing median/p95 inference latency (ms), peak footprint (MB), and `ProcessInfo.ThermalState`, ingested as JSON alongside classical DfF device logs into the systems comparison table.

## Risks / Trade-offs

- [Focal-stack alignment & handheld motion blur hurt neural DfF] -> Report inter-frame motion magnitude from `rgb_frames/` and stratify metrics by handheld motion so motion sensitivity is measured rather than hidden; support optional homography/ECC pre-alignment check as an ablation flag.
- [Apple Depth Pro or pretrained neural DfF weights have heavy GPU/VRAM requirements or environment conflicts] -> Isolate model runners behind lazy-imported adapter modules with mock/smoke-test fixtures and configurable batch/subset execution so the benchmark harness runs cleanly on CPU/MPS/CUDA and tests pass without downloading multi-GB weights.
- [ARKit LiDAR depth is inaccurate or sparse below 0.3–0.5m, skewing `<0.5m` ground truth] -> Stratify strictly by `lidar_confidence == 2` alongside `>= 1`, enforce minimum valid-pixel count thresholds per stratum, and flag scenes with sparse near-field LiDAR coverage in reports.
- [Relative Mono-FM affine alignment uses LiDAR ground truth and can overstate real-world metric accuracy] -> Clearly separate oracle-aligned relative Mono-FM columns (`median_scaled`, `affine_aligned`) from zero-shot metric methods (`dff`, `neural_dff`, `depth_pro`) in all tables/plots, and forbid writing LiDAR-fitted maps as `mono_fm_depth.bin`.
- [RGB vs. depth grid aspect ratio or crop mismatch in `cameraIntrinsicMatrix`] -> Assert aspect ratio consistency between `rgb_reference.png`, `cameraIntrinsicMatrix`, and `(H_d, W_d)` during Scene Bundle validation, failing fast on mismatched scenes before back-projection.
