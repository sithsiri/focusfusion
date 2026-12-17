# Spec Delta

## Purpose

Defines cheap confidence-aware sensor fusion combining projected LiDAR depth and confidence with Classical DfF depth and focus-peak confidence to produce a dense, metric, edge-preserving depth map (`fused_depth.bin`).

## ADDED Requirements

### Requirement: Confidence-Aware LiDAR and DfF Depth Fusion
The system MUST produce a dense `H_rgb x W_rgb` metric depth map (`fused_depth.bin`, row-major little-endian IEEE-754 `Float32` meters) by fusing projected LiDAR depth and confidence with `dff_depth.bin` and optional `dff_confidence.bin`, without modifying `metadata.json` or raw capture inputs.

#### Scenario: Fusing paired LiDAR and DfF captures with dff_confidence.bin
- **WHEN** fusion executes on a Scene Bundle v1 containing `dff_depth.bin`, `dff_confidence.bin`, `lidar_depth.bin`, `lidar_confidence.bin`, and valid `intrinsics`
- **THEN** the system outputs `fused_depth.bin` at `(H_rgb, W_rgb)` preserving high-confidence LiDAR metric accuracy and filling LiDAR drop-outs with aligned DfF depth while leaving `rgb_frames/`, `rgb_reference.png`, `lidar_depth.bin`, `lidar_confidence.bin`, and `metadata.json` unchanged

#### Scenario: Legacy bundle without dff_confidence.bin fuses cleanly
- **WHEN** fusion executes on a Scene Bundle v1 that contains `dff_depth.bin` and LiDAR data but lacks `dff_confidence.bin`
- **THEN** the system assigns uniform positive fallback weights to finite positive DfF pixels and completes `fused_depth.bin` generation without error

### Requirement: Per-Scene Inverse-Depth Alignment and RGB-Guided Hole Filling
Before filling missing or low-confidence LiDAR regions, the fusion algorithm SHALL align `dff_depth.bin` to valid high-confidence LiDAR anchors in inverse-depth (`1/d`) space and diffuse the inverse-depth residual using RGB-guided edge-aware filtering so object boundaries stay sharp and LiDAR drop-outs avoid scale seams.

#### Scenario: Near-field or specular LiDAR drop-outs receive aligned DfF depth
- **WHEN** a region contains `NaN` or `lidar_confidence == 0` pixels (such as targets closer than `0.70 m` or specular surfaces) alongside valid LiDAR anchors elsewhere in the frame
- **THEN** `fused_depth.bin` populates those drop-out pixels with smoothly aligned finite positive DfF estimates rather than `NaN` or an uncalibrated scale step

#### Scenario: Sharp object boundaries preserve DfF and RGB edges
- **WHEN** low-resolution LiDAR samples straddle a depth discontinuity against a high-resolution object edge in `rgb_reference.png` and `dff_depth.bin`
- **THEN** RGB-guided residual interpolation suppresses LiDAR flying-pixel bleed along the boundary while anchoring smooth interior surfaces to high-confidence LiDAR

### Requirement: Graceful Degradation Under Zero or Sparse LiDAR Coverage
When a Scene Bundle has zero or insufficient valid LiDAR anchors (`lidar_confidence >= 1`) to fit an alignment model, the fusion stage SHALL fall back deterministically to `dff_depth.bin` and record the fallback mode in `fused_run_metadata.json`.

#### Scenario: Zero valid LiDAR coverage falls back to DfF depth
- **WHEN** fusion runs on a Scene Bundle whose `lidar_depth.bin` has zero valid positive pixels (e.g., an all-macro capture or obstructed LiDAR sensor)
- **THEN** the system writes `fused_depth.bin` using `dff_depth.bin` values and records `fallback_mode: "dff_only"` and `valid_lidar_anchor_count: 0` in `fused_run_metadata.json`

### Requirement: Fusion Metadata Export and On-Device Preview
Each fusion run SHALL atomically write `fused_run_metadata.json` recording source timestamps, valid LiDAR anchor fraction, fallback mode, alignment parameters, and runtime latency, and `DepthComparisonView` SHALL allow inspecting `fused_depth.bin` alongside `DfF` and `LiDAR`.

#### Scenario: Inspecting fused depth in DepthComparisonView
- **WHEN** a Scene Bundle contains `fused_depth.bin` (or the user triggers fusion from `DepthComparisonView`)
- **THEN** the user can view `fused_depth.bin` in colorized preview/overlay mode and compare its `AbsRel`/`RMSE` metrics against LiDAR alongside `dff_depth.bin`
