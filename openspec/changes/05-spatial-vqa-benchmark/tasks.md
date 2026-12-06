# Tasks

## 1. Benchmark Schema & LiDAR Ground-Truth Pipeline

- [x] 1.1 Define canonical schemas for `vqa_questions.jsonl`, `qa_audit_manifest.json`, and unified `vqa_predictions.jsonl` records (including `device_measured` vs. `offline_quantized` vs. `cloud_api` provenance tags). Verify by running schema validation tests against sample Scene Bundle v1 fixtures.
- [x] 1.2 Implement deterministic LiDAR ground-truth extraction from `lidar_depth.bin`, `lidar_confidence.bin`, and `som_markers.json` with high-confidence masking, median/IQR aggregation, and configurable ordinal tie margin (`min_ordinal_margin_m`). Verify with unit tests covering valid, sparse-confidence, and near-tied marker pairs.
- [x] 1.3 Implement the SoM VQA question generator for all four templates (`relative_ordinal`, `metric_distance`, `depth_gap`, `multi_object_ordering`) and visual QA overlay generator for `qa_audit_manifest.json`. Verify by generating a complete suite on sample bundles and confirming deterministic output hashes across repeated runs.

## 2. Input Representation & Multi-Tier Evaluation Runner

- [x] 2.1 Implement the 7-cell input ablation builder (`rgb_only`, and `{dff, mono_fm, lidar} x {visual_colormap, metric_prompt}`) reading `rgb_reference.png`, `dff_depth.bin`, `mono_fm_depth.bin`, and `lidar_depth.bin` with fixed colormap scaling and compact metric text formatting. Verify by inspecting rendered colormap overlays and verifying prompt token counts on sample scenes.
- [x] 2.2 Implement the `ondevice_vlm_runs.json` ingestion adapter extracting iPhone 13 Pro predictions, latency, peak RAM, and visual/text token counts into the unified prediction schema. Verify with integration tests against mock and captured `ondevice_vlm_runs.json` files.
- [x] 2.3 Implement Cloud Large VLM batch/API runner adapters (e.g., Gemini, GPT, Qwen2.5-VL-72B) with deterministic disk response caching, retry/backoff, and token/latency logging, plus an optional `offline_quantized` local baseline runner. Verify via mock-provider unit tests confirming cache hits skip duplicate requests and preserve raw response metadata.

## 3. Structured Parsing, Scoring & Cross-Track Reporting

- [x] 3.1 Implement the two-stage deterministic response parser (`json_ok`, `regex_fallback`, `parse_failed`) and task-specific scorer computing exact-match accuracy (`relative_ordinal`, `multi_object_ordering`), MAE, RMSE, `±10%`, and `±0.2m` (`metric_distance`, `depth_gap`), and per-cell parse-failure rates. Verify with unit tests covering malformed JSON, unit conversions (`cm` to `m`), and failure-inclusive accuracy denominators.
- [x] 3.2 Implement Pareto frontier and ablation aggregation outputs (CSV/JSON/Markdown tables and plots for Accuracy vs. Latency, Peak RAM, and Visual+Text Token Count, partitioned cleanly by `device_measured` vs. `cloud_api` vs. `offline_quantized`). Verify by running end-to-end aggregation on fixture predictions and inspecting generated tables and chart files.
- [x] 3.3 Implement the Track B depth-error-to-Track A VQA correlation analyzer joining per-scene/per-marker depth RMSE/MAE (`dff_depth.bin`, `mono_fm_depth.bin` vs. `lidar_depth.bin`) with VQA accuracy/MAE to emit Pearson/Spearman correlations and quantile-stratified reports. Verify with synthetic monotonic and noisy correlation test cases confirming expected coefficient signs and report completeness.
