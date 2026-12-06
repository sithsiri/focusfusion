# Proposal

## Why

FocusFusion hypothesizes that compact metric depth representations—particularly from mobile Depth-from-Focus (`DfF`) and monocular foundation models—can substantially improve 3D spatial reasoning in Vision-Language Models (VLMs) without exceeding on-device memory or token budgets. Without a controlled benchmark pairing real iPhone 13 Pro captures across depth modalities, prompt representations, and model scales, we cannot quantify the accuracy-efficiency Pareto frontier or measure how upstream depth RMSE translates into downstream VQA accuracy.

## What Changes

- Define a Set-of-Mark (SoM) Spatial VQA benchmark suite anchored on `[1]`, `[2]`, and `[3]` markers across 30–60 Scene Bundle v1 directories, covering four structured templates (relative/ordinal depth, metric distance, depth separation/gap, and multi-object ordering) with deterministic high-confidence LiDAR ground truth and a manual QA audit workflow.
- Specify an evaluation matrix runner spanning two model tiers (Cloud Large VLMs via batch/API adapters and On-Device Quantized VLMs via real iPhone 13 Pro `ondevice_vlm_runs.json` ingestion plus optional reproducible offline quantized baselines) across seven input ablations (`rgb_only`, plus `{dff, mono_fm, lidar} x {visual_colormap, metric_prompt}`).
- Define deterministic structured output parsing, task-specific scoring (exact-match accuracy, MAE, `±10%`, `±0.2m`), efficiency telemetry aggregation (latency, peak RAM, visual/text tokens), Pareto frontier outputs, and Track B depth-error-to-Track A VQA correlation analysis.

## Capabilities

### New Capabilities

- `spatial-vqa-benchmark`: End-to-end Track A Spatial VQA suite generation, LiDAR ground-truth extraction and QA audit, multi-tier VLM evaluation matrix execution, structured scoring, Pareto efficiency analysis, and Track B depth-error correlation reporting.

### Modified Capabilities

## Impact

- **Inputs Consumed**: Reads Scene Bundle v1 files (`rgb_reference.png`, `lidar_depth.bin`, `lidar_confidence.bin`, `dff_depth.bin` from `02`, `som_markers.json` and `ondevice_vlm_runs.json` from `03`, and `mono_fm_depth.bin` from `04`).
- **Artifacts Produced**: Versioned VQA question/ground-truth datasets, QA audit manifests, cached raw VLM predictions, scored evaluation tables, Pareto charts, and Track B-to-Track A correlation reports.
- **External Dependencies**: Requires API credentials/quotas for Cloud Large VLM providers (mitigated by deterministic response caching) and optional local quantized VLM runtimes for offline baselines.
