# Design

## Context

See [proposal.md](file:///Users/sithsiri/.t3/projects/focusfusion/openspec/changes/lidar-dff-fusion-and-manual-eval/proposal.md) for motivation. Currently:

- **Confidence persistence already exists via `dff-confidence-overlay`**: `MetalDffPipeline.encodeAndRunDownstreamStages` atomically writes working-resolution `dff_confidence.bin` (`workingWidth x workingHeight`, row-major `Float32` in `[0, 1]`) alongside `dff_depth.bin`, and `DffRunMetadataStore` records `working_width` and `working_height` in `dff_run_metadata.json`.
- **Single-source VLM formatting**: `DepthPromptFormatter.swift` (`DepthSource`: `.rgbOnly`, `.dff`, `.lidar`) and `python/focusfusion_vqa/schemas.py` (`DepthSource`, `AblationCell` with 7 cells) only accept a single depth source per run. When LiDAR is `null` (31.9% of captured markers), `lidar_metric_prompt` emits `[N]: N/A`.
- **Circular LiDAR-only evaluation**: `DepthMetricsAndPreview.swift`, `SoMAnnotationView.swift`, `focusfusion_eval`, and `focusfusion_vqa/ground_truth.py` evaluate everything against projected `lidar_depth.bin`. While `QAAuditMarkerEntry` in `schemas.py` supports an offline `override_depth_m` in `qa_audit_manifest.json`, there is no in-app manual measurement workflow or `som_markers.json` field for physical ground truth.

## Goals / Non-Goals

**Goals:**
- Implement a fast (< 10 ms on-device, < 20 ms Python), deterministic, CPU/Accelerate + NumPy/OpenCV LiDAR+DfF fusion algorithm (`fused_depth.bin`) with identical math across Swift and Python, reusing `dff_confidence.bin` when available.
- Support `fused` as a first-class depth source across `DepthComparisonView`, `SoMAnnotationView`, `DepthPromptFormatter`, `VQAWorkflowCoordinator`, `VQAEvaluationView`, `focusfusion_eval`, and `focusfusion_vqa`.
- Add retroactive physical measurement entry (`manual_depth_m` + optional slant-to-Z conversion) directly on tapped markers in `SoMAnnotationView` (`som_markers.json`), plus an in-app **Manual Measurement Evaluation** scorecard and Python GT bridge.
- Maintain 100% backward compatibility with legacy Scene Bundles lacking `dff_confidence.bin`, `fused_depth.bin`, or `manual_depth_m`, and never mutate `metadata.json` or raw capture inputs (`rgb_frames/`, `rgb_reference.png`, `lidar_depth.bin`, `lidar_confidence.bin`).

**Non-Goals:**
- Training or running a learned neural fusion network on-device (fusion must stay classical, lightweight, and Jetsam-safe).
- Rewriting `MetalDffPipeline`'s Metal cost-volume shaders or changing `dff_depth.bin` / `dff_confidence.bin` generation.
- Building a live capture-time guided ruler/crosshair UI (retroactive tapping on `SoMAnnotationView` is sufficient for this change).
- Replacing LiDAR as the default ground truth for dense 3D point-cloud Chamfer metrics when `manual_depth_m` is absent.

## Decisions

### 1. Cheap Fusion Algorithm: Inverse-Depth Anchoring + Normalized RGB-Guided Residual Interpolation

```text
  [lidar_depth + lidar_conf] ---> projectLidarToRGBGrid ---> Z_lidar (H, W), conf_L in {0,1,2}
  [dff_depth (H, W)] -------------------------------------> D_dff = 1 / Z_dff
  [dff_confidence (wW, wH)] --- bilinear upsample --------> conf_D in [0, 1] (or 1.0 if absent)
                                        |
                                        v
                   Robust Affine Alignment on high-conf anchors:
                         D_aligned = a * D_dff + b   (fallback: median shift if low variance)
                                        |
                                        v
                   Sparse Residual r = D_lidar - D_aligned  (where conf_L >= 1)
                   Normalized Guided Filter (guide = RGB luma):
                         r_hat = GF(w_L * r) / (GF(w_L) + lambda)
                                        |
                                        v
                   D_base = D_aligned + r_hat
                   Blend D_fused = mix(D_base, D_lidar, alpha(conf_L, conf_D))
                   Z_fused = 1 / clamp(D_fused, 1/maxD, 1/minD)  ---> fused_depth.bin
```

- **Choice**: Fuse in reciprocal-depth (diopter `1/d`) space at `(H_rgb, W_rgb)` using:
  1. **Zero/sparse-LiDAR guard**: If fewer than `minAnchors` (64) valid `lidar_conf >= 1` pixels exist, write `dff_depth.bin` directly with `fallback_mode = "dff_only"`.
  2. **Global per-scene inverse-depth alignment**: On joint anchors (`lidar_conf == 2`, falling back to `>= 1`; `dff_conf >= 0.25` when available, relaxing to `> 0` if `< 64` samples), fit Huber-reweighted affine `D_aligned = a * D_dff + b` (`a in [0.25, 4.0]`; if degenerate or `a <= 0`, fall back to `a = 1.0, b = median(D_lidar - D_dff)`).
  3. **Normalized RGB-guided residual interpolation**: Using reference RGB luma `I` as guide (`radius = 16`, `eps = 2e-4`, `lambda = 1e-3`), compute `num = GF(I, w_L * r)` and `den = GF(I, w_L)` where `w_L = 1.0` (`conf_L == 2`), `0.35` (`conf_L == 1`), `0.0` (`conf_L == 0`). `r_hat = num / (den + lambda)` smoothly tracks local LiDAR offsets near anchors and decays cleanly toward `0` (`D_aligned`) inside large `< 0.70 m` or specular drop-out holes, preserving sharp RGB edges.
  4. **Confidence-aware anchor pull**: Blend `D_base = D_aligned + r_hat` with `D_lidar` using `alpha = 0.90` at `conf_L == 2` (`0.45` at `conf_L == 1`, `0.0` at `conf_L == 0`), modulated slightly downward when `dff_conf` is high and `conf_L == 1` so uncertain LiDAR edge pixels do not override sharp DfF edges.
- **Rationale**:
  - Uses `dff_confidence.bin` (from `dff-confidence-overlay`) and existing separable box-filter primitives (`vImageBoxConvolve_PlanarF` in Swift Accelerate; `cv2.boxFilter` in Python `guided_filter_gray`).
  - Avoids scale-jump seams at LiDAR coverage boundaries and preserves LiDAR accuracy on `conf == 2` interiors while sharpening low-res `256x192` LiDAR boundaries.
- **Alternatives considered**:
  - *Raw confidence-gated switch (`conf_L >= 1 ? Z_lidar : Z_dff`)*: Leaves hard depth discontinuities wherever DfF's global LUT drifts from LiDAR (e.g., `2.01 m` vs `2.47 m`).
  - *Multi-image `both` prompt (`LiDAR + DfF` sent separately to VLM)*: Doubles visual tokens for colormaps and risks confusing `SmolVLM2-500M` on conflicting readings; `fused_depth.bin` benefits visual colormaps, metric prompts, and 3D evaluation uniformly.

### 2. Persistence & On-Demand Execution of `fused_depth.bin`

- **Choice**: Store `fused_depth.bin` (`Float32` meters, `(H_rgb, W_rgb)`) and `fused_run_metadata.json` inside the Scene Bundle directory, matching `dff_depth.bin` / `dff_run_metadata.json` conventions. Compute fusion automatically at the end of `CameraSessionCoordinator` DfF capture/rerun when LiDAR data is present (with a manual "Run Fusion" action in `DepthComparisonView` for existing bundles), and add a Python `focusfusion_dff.fusion` module + `FusedDepthAdapter` in `focusfusion_eval` (which loads `fused_depth.bin` or computes it in-memory/to-disk on demand).
- **Rationale**: Keeps `metadata.json` immutable and makes `fused_depth.bin` directly usable by `SceneBundleV1Reader`, `DepthPromptFormatter`, `VQAEvaluationView`, and Python scripts without requiring a separate GPU pass.

### 3. Additive `SoMMarker` Schema for `fused_depth_m` and Manual Measurements

- **Choice**: Keep `som_markers.json` at `schema_version: "1.0"` and add optional nullable fields on each marker:
  - `fused_depth_m: Double?` (sampled from `fused_depth.bin` when present, `null` otherwise)
  - `manual_depth_m: Double?` (planar Z-depth in meters)
  - `manual_raw_value: Double?` and `manual_input_unit: String?` (`"m"` or `"cm"`)
  - `manual_is_slant_distance: Bool?` (whether slant-to-Z conversion was applied)
  - `manual_method: String?` (e.g., `"tape"`, `"laser"`, `"ruler"`)
  - `manual_notes: String?`
- **Rationale**: Both Swift (`Codable`) and Python (`SoMMarkerInput` with `ConfigDict(extra="allow")` in `schemas.py`) decode missing keys as `nil`/`None`. Existing `som_markers.json` files across all 35+ scenes remain 100% valid with zero migration step.
- **Slant-to-Z math**: When `manual_is_slant_distance` is enabled for a marker at pixel `(u, v) = (nx * (W - 1), ny * (H - 1))` with `intrinsics.rgb` scaled to `(W, H)`:
  `Z = r / sqrt(1 + ((u - cx) / fx)^2 + ((v - cy) / fy)^2)`
  If `intrinsics.rgb` is absent, disallow slant correction with an inline note and treat entry as planar `Z`.

### 4. Extending VLM Conditions (`fused`) Without Breaking Existing 5-Condition / 7-Cell Flows

- **Choice**:
  - Swift `DepthSource` adds `.fused = "fused"` (`displayName = "Fused"`). Keep `EvaluationConditionPair.allFive` intact for historical parity and add `EvaluationConditionPair.allSeven` (adding `visual_colormap (Fused)` and `metric_prompt (Fused)`) plus picker/batch toggles in `VQAEvaluationView` (auto-skipping `fused` gracefully or disabling if `fused_depth.bin` is missing, with a one-tap button to generate it if both `dff_depth.bin` and `lidar_depth.bin` exist).
  - Python `schemas.py` adds `DepthSource.FUSED = "fused"` and `AblationCell.FUSED_VISUAL_COLORMAP` / `AblationCell.FUSED_METRIC_PROMPT`, keeping `ALL_SEVEN_ABLATION_CELLS` untouched and adding `ALL_NINE_ABLATION_CELLS` (opt-in via `--include-fused` or explicit `--cells`), so existing 7-cell cached runs and tests remain undisturbed.

### 5. Non-Circular Manual Measurement Evaluation (In-App + Python)

- **Choice**:
  - **In-App**: Inside `SoMAnnotationView`, tapping a marker row (or toggling "Measure" mode) opens an inline/sheet editor for `manual_depth_m` (meters or cm, optional slant-to-Z toggle, method picker, notes). A **Manual Eval** button opens `ManualEvaluationView` displaying:
    - Per-marker comparison table: `Manual GT` vs `DfF`, `LiDAR`, `Fused` (showing absolute error `|pred - gt|`, signed error, relative `%` error, or `N/A`).
    - Aggregate sensor metrics (`N`, `MAE`, `RMSE`, `AbsRel`, `±10%`, `±0.2m`) for `DfF`, `LiDAR`, and `Fused` over all manually measured markers.
    - Matching logged `ondevice_vlm_runs.json` `metric_distance` / `depth_gap` predictions parsed and scored against `manual_depth_m`.
  - **Python**:
    - `focusfusion_vqa`: Add `--gt-source {lidar,manual,manual_preferred}` to `ground_truth.py` / `suite_generator.py` / `cli.py`. Record `gt_source` metadata (`"lidar"` or `"manual"`) on `MarkerGroundTruth` / `VQAQuestionRecord` without breaking existing default `--gt-source lidar` behavior.
    - `focusfusion_eval`: Add a marker-point evaluation command/module that loads `som_markers.json`, filters markers with `manual_depth_m > 0`, samples each method's depth map (`lidar`, `classical_dff`, `fused`, `mono_fm`, etc.) using `sample_depth_patch`, and outputs CSV/JSON summary tables.

## Risks / Trade-offs

- **[Risk] `dff-confidence-overlay` is currently uncommitted on the working branch** → Coordinate so `LidarDffFusion` treats `dff_confidence.bin` as optional (loaded using `dff_run_metadata.json` `working_width` / `working_height` when present, uniform weight `1.0` otherwise), so fusion works even before or after `dff-confidence-overlay` lands.
- **[Risk] `fused_depth.bin` resolution (`H_rgb x W_rgb`) guided filter latency on older/hot devices** → Using `Accelerate` `vImageBoxConvolve_PlanarF` (separable O(1) box filters) keeps 1170x1560 fusion under ~10 ms and avoids Metal texture allocation overhead, with zero retention of focal-stack buffers.
- **[Risk] Manual measurement reference plane offset (~5–10 mm between iPhone back glass and wide-camera entrance pupil)** → Document in the UI editor ("Measure from back camera lens") so macro measurements (`< 0.5 m`) stay consistent.
- **[Risk] Backward compatibility of `ALL_SEVEN_ABLATION_CELLS` and `EvaluationConditionPair.allFive` tests** → Keep both existing constants unchanged and introduce additive `ALL_NINE_ABLATION_CELLS` / `allSeven` alongside explicit opt-in flags.
