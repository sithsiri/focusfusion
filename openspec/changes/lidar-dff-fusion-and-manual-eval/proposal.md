# Proposal

## Why

Across FocusFusion's captured Scene Bundle v1 dataset, **31.9% of annotated SoM markers (44 of 138) have `lidar_depth_m: null`** due to LiDAR's minimum range (~0.70 m), specular/dark drop-outs, and FOV margins—while DfF provides dense `H_rgb x W_rgb` coverage (0% `null`), yet suffers higher global metric error on low-texture or distant regions. Furthermore, the current pipeline evaluates both depth maps and VQA accuracy almost exclusively against `lidar_depth.bin`, making it impossible to evaluate near-field/drop-out markers or fairly benchmark LiDAR itself against physical truth.

The active, completed `dff-confidence-overlay` change now persists working-resolution `dff_confidence.bin` (`[0, 1]` `Float32`) alongside `dff_depth.bin` and adds confidence-masked preview helpers in `DepthMetricsAndPreview.swift`. Building directly on that foundation, we can cheaply fuse LiDAR and DfF into a single metric, dense, edge-preserving depth map (`fused_depth.bin`) and add a retroactive SoM-anchored manual measurement evaluation mode to score `DfF`, `LiDAR`, `Fused`, and VLM outputs against physical tape/laser measurements.

## What Changes

- **Cheap LiDAR + DfF Sensor Fusion (`fused_depth.bin` / `fused` source):**
  - Implement a lightweight, deterministic fusion algorithm (in both Swift/Accelerate on-device and Python `focusfusion_dff` / `focusfusion_eval`) that anchors to projected LiDAR where `lidar_confidence` is high (`>= 1` / `== 2`), fits a per-scene inverse-depth (`1/d`) offset/scale alignment between valid LiDAR and confident DfF (`dff_confidence.bin`), and fills LiDAR drop-outs and low-res edge seams using RGB-guided inverse-depth residual interpolation and confidence-weighted blending.
  - Fall back gracefully when `dff_confidence.bin` is absent (uniform/valid-depth weights) or when LiDAR has zero valid pixels (calibrated `dff_depth.bin`), without mutating `metadata.json` or raw capture inputs.
  - Persist `fused_depth.bin` (`Float32` meters at `H_rgb x W_rgb`) and optional `fused_run_metadata.json` in Scene Bundle v1 directories, and expose `fused` in `DepthComparisonView` (fused preview/comparison) and as a first-class VLM `DepthSource` (`fused_visual_colormap`, `fused_metric_prompt`) in Swift (`DepthPromptFormatter`, `VQAWorkflowCoordinator`, `VQAEvaluationView`) and Python (`focusfusion_vqa`, `focusfusion_eval`).
- **Retroactive Manual Measurement Evaluation Mode:**
  - Extend `SoMMarker` / `som_markers.json` (`schema_version` remains `"1.0"`, additive optional fields `manual_depth_m`, `manual_measurement_method`, `manual_is_slant_distance`, `manual_notes`) so users can retroactively tap markers `[1]`, `[2]`, ... on any saved Scene Bundle in `SoMAnnotationView` and record physical tape/laser measurements (with `m`/`cm` entry and optional slant-to-planar-Z conversion via `intrinsics.rgb`).
  - Add an in-app **Manual Measurement Evaluation** scorecard view (accessible from `SoMAnnotationView` and `VQAEvaluationView`) comparing each marker's `manual_depth_m` against `DfF`, `LiDAR`, `Fused`, and logged VLM answers (`MAE`, `RMSE`, `% error`, `±10%`, `±0.2m`).
  - Extend Python `focusfusion_eval` (marker-point depth evaluation) and `focusfusion_vqa` (`ground_truth.py` / `suite_generator.py`) with a configurable ground-truth source (`lidar`, `manual`, or `manual_preferred`) so markers lacking valid LiDAR—and `LiDAR` vs. `Fused` vs. `DfF` themselves—can be evaluated non-circularly against physical measurements.

## Capabilities

### New Capabilities

- `lidar-dff-fusion`: Cheap confidence-aware sensor fusion combining projected LiDAR depth/confidence with Classical DfF depth (`dff_depth.bin`) and working-resolution focus confidence (`dff_confidence.bin`) via per-scene inverse-depth anchoring and RGB-guided residual interpolation to produce `fused_depth.bin`.
- `manual-measurement-eval`: Retroactive SoM-marker physical distance recording (`manual_depth_m` in `som_markers.json`, optional slant-to-Z correction) and non-circular evaluation scorecards across `DfF`, `LiDAR`, `Fused`, and VLM predictions on-device and in Python.

### Modified Capabilities

- `ondevice-vlm-vqa`: Add `fused` as a supported `DepthSource` (sampling `fused_depth_m`, formatting `visual_colormap` and `metric_prompt`, running on-device VQA conditions, and logging runs), and integrate retroactive manual measurement entry and evaluation into `SoMAnnotationView` / `VQAEvaluationView`.
- `spatial-vqa-benchmark`: Extend `DepthSource` and `AblationCell` with `fused` (`fused_visual_colormap`, `fused_metric_prompt`), ingest on-device `fused` runs, and support `manual_depth_m`-backed ground truth in suite generation and scoring.
- `depth-3d-evaluation`: Add a `fused` depth adapter/baseline (`fused_depth.bin`) and optional marker-level evaluation against `manual_depth_m` in `som_markers.json` alongside LiDAR reference metrics.

## Impact

- **iOS App (`FocusFusionCapture`):**
  - `FocusFusionCapture/DfF/`: New `LidarDffFusion.swift` (Accelerate/CPU guided residual fusion + `fused_run_metadata.json` writer) and `DepthMetricsAndPreview.swift` updates for optional `fused_depth.bin` preview/metrics.
  - `FocusFusionCapture/VLM/`: `SceneBundleV1Input.swift` (`fusedDepth`, `SoMMarker.fusedDepthM`, additive `manualDepthM` + metadata), `DepthPromptFormatter.swift` (`DepthSource.fused`, `EvaluationConditionPair` updates), `VQAEvaluationView.swift`, `SoMAnnotationView.swift` (retroactive measurement editor + evaluation scorecard), `DepthComparisonView.swift` (fused view/action).
  - `FocusFusionCaptureTests/`: Unit/integration tests for fusion edge cases (0% LiDAR, missing `dff_confidence.bin`, hole-filling + scale alignment), `SoMMarker` backward compatibility, slant-to-Z math, and `DepthPromptFormatter` `fused` formatting.
- **Python Packages (`python/`):**
  - `focusfusion_dff/`: Fusion module/CLI parity (`focusfusion_dff/fusion.py`) mirroring the iOS algorithm and reading `dff_confidence.bin` when present.
  - `focusfusion_eval/`: `FusedDepthAdapter` in `adapters.py`, `fused_depth_m` loading in `bundle_loader.py`, and marker-point manual-GT evaluation reporting.
  - `focusfusion_vqa/`: `schemas.py` (`DepthSource.FUSED`, `AblationCell.FUSED_*`, additive `manual_depth_m` on `SoMMarkerInput`), `scene_io.py`, `ablation_builder.py`, `ground_truth.py`, `suite_generator.py`, `ondevice_ingestion.py`, `cli.py`.
  - `python/tests/`: Unit and integration tests covering fusion, 9-cell ablation building/ingestion, and manual-GT suite generation/scoring.
