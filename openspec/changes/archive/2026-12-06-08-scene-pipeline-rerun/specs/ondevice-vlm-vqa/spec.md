## ADDED Requirements

### Requirement: Fresh Depth Resampling Against Recomputed DfF Outputs
When preparing or executing on-device VLM VQA for a Scene Bundle on disk, the system SHALL resample marker depths (`dff_depth_m`, and `lidar_depth_m` when unpopulated) from the current `dff_depth.bin` and paired LiDAR map in the Scene Bundle so VQA evaluations never inject stale `som_markers.json` depths after a DfF rerun.

#### Scenario: VQA evaluation uses updated dff_depth.bin after a DfF rerun
- **WHEN** a Scene Bundle has an existing `som_markers.json` saved prior to a DfF rerun, and the user subsequently reruns DfF (overwriting `dff_depth.bin`) and launches VQA (`metric_prompt` or `visual_colormap` with `dff`)
- **THEN** `VQAWorkflowCoordinator` and `VQAEvaluationView` resample marker depths from the current `dff_depth.bin` on disk before formatting the prompt and image, while `DepthPromptFormatter.format` preserves caller-provided marker depths when `preferLiveBundleDepths` is `false`

#### Scenario: SoM annotation view surfaces and resamples stale DfF depths
- **WHEN** `SoMAnnotationView` opens a bundle whose `dff_run_metadata.json` (or `dff_depth.bin` modification date) is newer than `som_markers.json`
- **THEN** the view notifies the user and resamples marker `dff_depth_m` values from the current `dff_depth.bin` without altering marker IDs, normalized coordinates, or `patch_radius`

### Requirement: On-Device VLM VQA Rerun and Run Comparison
The system SHALL allow users to rerun the on-device VLM VQA pipeline (`VQAWorkflowCoordinator` across `FastVLM-0.5B`, `FastVLM-1.5B`, `SmolVLM2-500M`, and `SmolVLM2-2.2B` and across `rgb_only`, `visual_colormap`, and `metric_prompt` conditions with `rgb_only`, `dff`, and `lidar` depth sources) on any captured Scene Bundle—including one-tap rerun of prior `VLMRunLogStore` entries—while preserving the staged `CaptureBufferReleasing` memory handoff, appending new records to `ondevice_vlm_runs.json`, and supporting inline comparison against prior runs.

#### Scenario: One-tap rerun of a prior VLMRunLogStore record
- **WHEN** a user selects **Rerun** on a historical `OnDeviceVLMRunRecord` in `VQAEvaluationView`
- **THEN** the system resolves the matching `VLMModelPreset` (or custom `model_id` fallback), `(condition, depth_source)` pair, `question`, and `max_tokens`, ensures `CaptureBufferReleasing.releaseResourcesForVLM()` and memory preflight pass, executes inference against the current Scene Bundle files, and appends a new `OnDeviceVLMRunRecord` (recording optional `parent_run_id` and active `dff_run_timestamp_iso8601`) to `ondevice_vlm_runs.json`

#### Scenario: Direct VQA rerun entry for annotated bundles
- **WHEN** a saved Scene Bundle in `BundleListView` or `DepthComparisonView` already contains `som_markers.json`
- **THEN** the user can open `VQAEvaluationView` directly (or via `SoMAnnotationView`) to run fresh single-condition or 5-condition evaluations against the latest `dff_depth.bin`, and dismissing `VQAEvaluationView` triggers `onDismissResumeCapture` cleanly

#### Scenario: Inline comparison between rerun and prior VLM runs
- **WHEN** `ondevice_vlm_runs.json` contains multiple runs for the same Scene Bundle (for example, before and after a DfF rerun or across different models/conditions)
- **THEN** `VQAEvaluationView` displays each run's model, condition/depth source, `metric_summary`, response text, TTFT (ms), decode throughput (tok/s), total latency (ms), peak `phys_footprint` (MB), and DfF run timestamp/lineage so the user can compare outputs cleanly

#### Scenario: VLM VQA reruns never mutate raw capture inputs
- **WHEN** any VLM VQA rerun executes on a Scene Bundle
- **THEN** `rgb_frames/`, `rgb_reference.png`, `lidar_depth.bin`, `lidar_confidence.bin`, and `metadata.json` remain unmodified on disk
