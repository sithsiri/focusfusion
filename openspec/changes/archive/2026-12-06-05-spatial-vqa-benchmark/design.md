# Design

## Context

Change `05-spatial-vqa-benchmark` implements Track A of the FocusFusion benchmark over 30–60 captured Scene Bundle v1 directories. Each bundle provides an aligned reference RGB frame (`rgb_reference.png`), iPhone 13 Pro LiDAR depth and confidence maps (`lidar_depth.bin`, `lidar_confidence.bin`), Depth-from-Focus output (`dff_depth.bin` from `02`), Monocular Foundation Model output (`mono_fm_depth.bin` from `04`), and Set-of-Mark annotations plus real mobile VLM telemetry/outputs (`som_markers.json`, `ondevice_vlm_runs.json` from `03`).

The benchmark must isolate three experimental axes—depth sensing modality (`none/RGB`, `dff`, `mono_fm`, `lidar`), depth representation (`visual_colormap` vs. `metric_prompt`), and model tier (`Cloud Large VLMs` vs. `On-Device Quantized VLMs`)—while tying Track A reasoning accuracy directly to mobile resource constraints and Track B depth estimation errors.

## Goals / Non-Goals

**Goals:**

- Deterministically generate a clean, audited Set-of-Mark VQA suite (`relative_ordinal`, `metric_distance`, `depth_gap`, `multi_object_ordering`) grounded in high-confidence LiDAR measurements.
- Evaluate all 7 input ablations (`rgb_only` + `{dff, mono_fm, lidar} x {visual_colormap, metric_prompt}`) consistently across Cloud Large VLMs and On-Device Quantized VLMs.
- Accurately reflect real mobile efficiency by ingesting `ondevice_vlm_runs.json` telemetry (latency, peak RAM, token counts) without conflating it with desktop approximations.
- Produce reproducible tables, Pareto frontier visualizations (accuracy vs. latency, peak RAM, visual+text tokens), and Track B depth-RMSE-to-Track A VQA correlation analyses.

**Non-Goals:**

- Implementing new DfF reconstruction (`02`), iOS capture/on-device inference (`03`), or monocular depth estimation (`04`) pipelines.
- Fine-tuning or training custom VLM weights on Scene Bundle data; all evaluations are zero-shot/prompted inference.
- Open-ended free-form VQA outside the four structured `[1]`, `[2]`, `[3]` Set-of-Mark templates.

## Decisions

### 1. Deterministic High-Confidence LiDAR Ground Truth + Human QA Gate
- **Choice**: Compute marker ground truth as the median of `lidar_depth.bin` within the marker's bounding box/mask in `som_markers.json`, restricted to pixels meeting the high-confidence threshold in `lidar_confidence.bin`, with minimum valid-pixel coverage checks and a tie-margin threshold (`min_ordinal_margin_m`, default `0.05 m`) for ordinal/ordering templates. Export a `qa_audit_manifest.json` overlay review step so reviewers can mark background-bleed or mislocalized markers as `approved`, `rejected`, or `overridden`.
- **Rationale**: Median + high-confidence filtering resists edge speckle and background outliers near object boundaries, while an explicit QA audit manifest guarantees reproducibility without manual edits to raw captures.

### 2. Standardized 7-Cell Input Representation Builder
- **Choice**: Use a single prompt/image builder producing:
  - `rgb_only`: SoM-annotated `rgb_reference.png` + structured JSON-output prompt.
  - `visual_colormap`: SoM-annotated `rgb_reference.png` paired with a normalized Turbo colormap image of `dff_depth.bin`, `mono_fm_depth.bin`, or `lidar_depth.bin` (with a fixed colorbar scale in meters and transferred `[1]`, `[2]`, `[3]` markers).
  - `metric_prompt`: SoM-annotated `rgb_reference.png` + a compact text block encoding per-marker depth (e.g., `[1]: 1.42m (±0.03m), [2]: 2.85m (±0.05m), [3]: 4.10m (±0.08m)`).
- **Rationale**: Transferring `[1]`, `[2]`, `[3]` onto the colormap prevents cross-image localization failure from confounding depth modality comparisons, while `metric_prompt` tests whether minimal text tokens outperform visual depth encoding on constrained VLMs.

### 3. Strict Provenance Separation for On-Device vs. Cloud & Offline Baselines
- **Choice**: Treat `ondevice_vlm_runs.json` as the authoritative source for mobile efficiency (`device_measured`), normalizing its predictions and hardware telemetry (latency, peak RAM, visual/text tokens) into a unified prediction record schema. Allow optional local 4-bit quantized runners (`offline_quantized`) for ablations not captured on-device, explicitly partitioned in telemetry and Pareto plots. For cloud models (e.g., Gemini, GPT, Qwen2.5-VL-72B), use async batch execution with content-addressed disk caching.
- **Rationale**: Keeps iPhone 13 Pro memory and latency numbers empirically grounded while still allowing full matrix coverage and cheap re-scoring.

### 4. Two-Stage Parser & Failure-Inclusive Scoring
- **Choice**: Instruct all models to emit strict JSON (`{"answer": ...}`), parse via strict JSON extraction first, then template-specific regex/unit-normalization fallback (`cm` -> `m`). Record `parse_status` (`json_ok`, `regex_fallback`, `parse_failed`) and count `parse_failed` as incorrect in accuracy denominators while reporting parse-failure rates alongside accuracy.
- **Rationale**: Excluding failed parses inflates accuracy for weak quantized models; counting them in denominators while separating `parse_failed` rate gives an honest signal of instruction-following vs. spatial accuracy.

### 5. Cross-Track Correlation Join (Track B RMSE -> Track A VQA)
- **Choice**: Compute per-scene and per-marker depth errors (RMSE, MAE, AbsRel) for `dff_depth.bin` and `mono_fm_depth.bin` against high-confidence `lidar_depth.bin` (or ingest precomputed Track B error manifests when available), then join on `(scene_id, depth_modality)` with Track A VQA outcomes to compute Pearson/Spearman correlations and error-quantile stratified accuracy.
- **Rationale**: Directly tests the core thesis of FocusFusion: how sensitive VQA accuracy is to upstream depth error under `visual_colormap` vs. `metric_prompt`.

## Risks / Trade-offs

- **[Risk] Marker region depth bleed on thin or small foreground objects** -> Mitigation: Require minimum high-confidence LiDAR pixel coverage, use median aggregation over an eroded inner marker core when available, and enforce the `qa_audit_manifest.json` visual inspection step before publishing final numbers.
- **[Risk] Cloud VLM API cost, rate limits, and non-determinism across runs** -> Mitigation: Enforce temperature `0.0` where supported, pin exact model snapshots/versions, and cache every raw prompt/response pair on disk keyed by content hash.
- **[Risk] Missing matrix cells or prompt drift between iOS `ondevice_vlm_runs.json` and offline Python runners** -> Mitigation: Share canonical prompt templates and JSON schemas via versioned benchmark specs, validate schema parity during `ondevice_vlm_runs.json` ingestion, and label any offline desktop quantized runs as `offline_quantized`.
- **[Risk] Format-following failures in small quantized VLMs masking spatial capability** -> Mitigation: Track `json_ok`, `regex_fallback`, and `parse_failed` rates per model and ablation cell so parsing errors are visible separately from spatial reasoning errors.
