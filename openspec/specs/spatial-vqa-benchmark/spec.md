# Spatial Reasoning Benchmark Specification

## Purpose

Defines the Spatial Reasoning Benchmark suite, deterministic LiDAR ground-truth generation and audit workflow, multi-tier VLM input-ablation evaluation runner, structured scoring, Pareto efficiency reporting, and Depth & 3D Benchmark depth-error correlation analysis over Scene Bundle v1 captures.

## Requirements

### Requirement: Set-of-Mark VQA Suite Generation
The benchmark generator SHALL read `som_markers.json` from each Scene Bundle v1 directory and emit structured VQA items anchored on `[1]`, `[2]`, and `[3]` markers across four templates: relative ordinal depth, metric distance, depth separation gap, and multi-object closest-to-farthest ordering.

#### Scenario: Generate full template suite for a three-marker scene
- **WHEN** a Scene Bundle contains valid `[1]`, `[2]`, and `[3]` regions in `som_markers.json`
- **THEN** the generator emits pairwise `relative_ordinal` and `depth_gap` questions, per-marker `metric_distance` questions, and a three-marker `multi_object_ordering` question with deterministic IDs

#### Scenario: Guard ordinal templates against near-tied depths
- **WHEN** two markers have a LiDAR ground-truth separation smaller than the configured ordinal tie margin
- **THEN** the generator flags the pair as ambiguous and excludes it from deterministic `relative_ordinal` and `multi_object_ordering` ground truth while retaining `metric_distance` and `depth_gap` items

### Requirement: Deterministic LiDAR Ground Truth and QA Audit
The ground-truth pipeline MUST compute marker reference depths deterministically from `lidar_depth.bin` masked by high-confidence pixels in `lidar_confidence.bin` within each marker region, and SHALL export a manual QA audit manifest to approve, reject, or override items before final scoring.

#### Scenario: Compute high-confidence median marker depth
- **WHEN** a marker region in `som_markers.json` contains at least the minimum count of high-confidence `lidar_confidence.bin` pixels
- **THEN** the pipeline records the median valid `lidar_depth.bin` value, interquartile spread, and valid pixel ratio as the deterministic ground truth

#### Scenario: Exclude or flag low-confidence marker regions
- **WHEN** a marker region lacks sufficient high-confidence LiDAR pixels or fails human review in the QA audit manifest
- **THEN** the pipeline marks the affected VQA items as `audit_rejected` and excludes them from headline benchmark aggregates while reporting rejection counts

### Requirement: Depth Representation and Input Ablation Matrix
For each model, the evaluator SHALL construct seven input conditions per Scene Bundle: `rgb_only`, and `{dff, mono_fm, lidar} x {visual_colormap, metric_prompt}`, reading `rgb_reference.png`, `dff_depth.bin`, `mono_fm_depth.bin`, and `lidar_depth.bin`.

#### Scenario: Build visual colormap ablation input
- **WHEN** evaluating a `{dff, mono_fm, lidar} x visual_colormap` cell
- **THEN** the evaluator renders the corresponding `.bin` depth map using a fixed perceptually uniform colormap and consistent depth scale legend paired with the SoM-annotated `rgb_reference.png`

#### Scenario: Build compact metric spatial prompt input
- **WHEN** evaluating a `{dff, mono_fm, lidar} x metric_prompt` cell
- **THEN** the evaluator appends a compact structured text block reporting per-marker metric depths and spread from the corresponding `.bin` map to the SoM-annotated `rgb_reference.png` without an extra depth image

### Requirement: Multi-Tier Model Evaluation and On-Device Ingestion
The runner SHALL evaluate Cloud Large VLMs via cached API/batch adapters and MUST ingest real iPhone 13 Pro predictions and telemetry from `ondevice_vlm_runs.json`, tagging any optional offline quantized baseline runs separately from measured device runs.

#### Scenario: Resume cloud evaluation using response cache
- **WHEN** a cloud VLM evaluation run is restarted after partial completion or network interruption
- **THEN** the runner reuses cached raw responses keyed by scene, question ID, ablation cell, prompt hash, and model identifier without issuing duplicate API calls

#### Scenario: Preserve provenance of on-device vs offline quantized runs
- **WHEN** ingesting `ondevice_vlm_runs.json` alongside optional offline quantized baseline runs
- **THEN** the runner tags iPhone 13 Pro records as `device_measured` and local desktop runs as `offline_quantized` so hardware telemetry is never mixed in Pareto summaries

### Requirement: Structured Output Parsing and Task Scoring
The scorer SHALL parse raw VLM responses using strict JSON extraction followed by deterministic regex fallback, computing exact-match accuracy for ordinal and ordering tasks and MAE, RMSE, `±10%`, and `±0.2m` tolerance accuracies for metric distance and depth-gap tasks.

#### Scenario: Parse valid and fallback responses without silent drops
- **WHEN** a VLM returns either valid JSON or plain-text answers containing marker IDs or metric values in centimeters or meters
- **THEN** the parser normalizes units to meters, records `json_ok` or `regex_fallback`, and scores unparseable outputs as `parse_failed` incorrect predictions in accuracy denominators

#### Scenario: Compute metric distance and depth-gap tolerances
- **WHEN** scoring `metric_distance` and `depth_gap` predictions against LiDAR ground truth
- **THEN** the scorer outputs MAE in meters, RMSE in meters, fraction within `max(0.10 * gt, 0)` relative error (`±10%`), and fraction within `0.2m` absolute error (`±0.2m`)

### Requirement: Pareto Efficiency and Depth & 3D Benchmark Depth-Error Correlation
The reporting module SHALL aggregate accuracy alongside latency, peak RAM, and visual plus text token counts to emit Pareto frontier artifacts, and MUST correlate Depth & 3D Benchmark depth error from `dff_depth.bin` and `mono_fm_depth.bin` with Spatial Reasoning Benchmark VQA accuracy.

#### Scenario: Generate multi-objective Pareto outputs
- **WHEN** evaluation results across cloud and on-device models are aggregated
- **THEN** the reporter produces summary tables and plots for VQA accuracy versus end-to-end latency, peak RAM, and total visual-plus-text token count, highlighting Pareto-optimal configurations

#### Scenario: Correlate upstream depth RMSE with downstream VQA accuracy
- **WHEN** joining per-scene and per-marker Depth & 3D Benchmark depth errors (vs. `lidar_depth.bin`) with Spatial Reasoning Benchmark VQA scores across `dff` and `mono_fm` ablations
- **THEN** the reporter outputs Pearson and Spearman correlation coefficients and accuracy stratified by depth-error quantiles to quantify how depth fidelity drives VQA gains
