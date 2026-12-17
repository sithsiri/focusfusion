# Spec Delta

## MODIFIED Requirements

### Requirement: Depth Representation and Input Ablation Matrix
For each model, the evaluator SHALL construct input conditions per Scene Bundle across `rgb_only` and `{dff, mono_fm, lidar, fused} x {visual_colormap, metric_prompt}`, reading `rgb_reference.png`, `dff_depth.bin`, `mono_fm_depth.bin`, `lidar_depth.bin`, and `fused_depth.bin` (with `fused` cells included when `fused` is requested or `fused_depth.bin` is configured).

#### Scenario: Build visual colormap ablation input
- **WHEN** evaluating a `{dff, mono_fm, lidar, fused} x visual_colormap` cell
- **THEN** the evaluator renders the corresponding `.bin` depth map using a fixed perceptually uniform colormap and consistent depth scale legend paired with the SoM-annotated `rgb_reference.png`

#### Scenario: Build compact metric spatial prompt input
- **WHEN** evaluating a `{dff, mono_fm, lidar, fused} x metric_prompt` cell
- **THEN** the evaluator appends a compact structured text block reporting per-marker metric depths and spread from the corresponding `.bin` map to the SoM-annotated `rgb_reference.png` without an extra depth image

#### Scenario: Ingest on-device fused VLM runs
- **WHEN** `ondevice_vlm_runs.json` contains records with `depth_source: "fused"` and condition `visual_colormap` or `metric_prompt`
- **THEN** on-device ingestion maps them cleanly to `fused_visual_colormap` or `fused_metric_prompt` with `device_measured` provenance

## ADDED Requirements

### Requirement: Manual Physical Ground-Truth Selection in VQA Suite Generation
The VQA suite generator SHALL support selecting a ground-truth mode (`lidar`, `manual`, or `manual_preferred`) so markers with `manual_depth_m` in `som_markers.json` can generate non-circular VQA ground truth even when LiDAR pixels are missing or low-confidence.

#### Scenario: Manual-preferred ground truth rescues LiDAR-null markers
- **WHEN** suite generation runs with `gt_source="manual_preferred"` on a Scene Bundle where marker `[1]` has `manual_depth_m = 0.45` and zero high-confidence LiDAR pixels
- **THEN** the generator records `0.45` as marker `[1]`'s ground-truth depth with `gt_source="manual"` and emits valid non-rejected VQA items rather than marking them `audit_rejected`

#### Scenario: Manual-only mode excludes markers without physical measurements
- **WHEN** suite generation runs with `gt_source="manual"` on a Scene Bundle where only markers `[1]` and `[2]` have `manual_depth_m` while marker `[3]` does not
- **THEN** markers `[1]` and `[2]` produce valid items backed by `manual_depth_m` and items referencing marker `[3]` are flagged `audit_rejected` with reason `missing_manual_depth`
