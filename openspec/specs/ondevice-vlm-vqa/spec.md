# ondevice-vlm-vqa Specification

## Purpose

Defines on-device Set-of-Mark spatial VQA prompting, depth-encoding formatters across RGB-only, DfF, and LiDAR sources, Jetsam-safe staged 4-bit VLM execution on iPhone 13 Pro, and hardware telemetry logging to the Scene Bundle.

## Requirements

### Requirement: Set-of-Mark Spatial Grounding and Persistence
The system SHALL allow users to place, remove, or load numbered spatial markers (`[1]`, `[2]`, ...) on a Scene Bundle reference RGB image, render high-contrast marker overlays, sample local `DfF` and `LiDAR` depths in meters within a configured patch radius, and persist `som_markers.json` without performing ungrounded natural-language entity resolution.

#### Scenario: Interactive marker placement and depth sampling
- **WHEN** the user taps coordinates on the reference RGB image with an active `patch_radius`
- **THEN** the system assigns sequential 1-based marker IDs, draws high-contrast `[N]` markers on the preview, samples valid finite positive `dff_depth.bin` and LiDAR meter values inside `patch_radius`, and saves `som_markers.json` in the Scene Bundle

#### Scenario: Deterministic replay from existing som_markers.json
- **WHEN** a user or evaluation harness loads an existing `som_markers.json` for a Scene Bundle
- **THEN** the system restores the exact marker IDs, normalized `[x, y]` coordinates, `patch_radius`, and sampled depths without requiring manual taps

#### Scenario: Missing or invalid depth pixels within marker patch
- **WHEN** a marker patch contains no valid positive finite depth samples in `DfF` or `LiDAR`
- **THEN** the system records `null` for that depth source on the affected marker and preserves valid values from the other source without crashing

### Requirement: Depth-Encoding Prompt and Image Formatters
The system SHALL format VLM inputs for three encoding conditions (`rgb_only`, `visual_colormap`, and `metric_prompt`) across supported depth sources (`rgb_only`, `dff`, `lidar`) using deterministic overlays, color scales, and structured marker-depth text.

#### Scenario: Formatting the rgb_only baseline condition
- **WHEN** formatting a query with condition `rgb_only` and depth source `rgb_only`
- **THEN** the formatter outputs the marked RGB image and the user question with no depth map or metric depth text injected

#### Scenario: Formatting the visual_colormap condition with Turbo depth and legend
- **WHEN** formatting a query with condition `visual_colormap` and depth source `dff` or `lidar`
- **THEN** the formatter renders a Turbo-colorized depth map with matching `[1]`, `[2]` markers and a min/max meter legend alongside the marked RGB image (or a single side-by-side composite when single-image mode is required) plus the question

#### Scenario: Formatting the metric_prompt condition with structured depth grounding
- **WHEN** formatting a query with condition `metric_prompt` and depth source `dff` or `lidar`
- **THEN** the formatter outputs the marked RGB image and appends compact per-marker meter grounding (such as `[1]: 0.84m, [2]: 1.42m`) sourced exclusively from the selected depth source alongside the question

#### Scenario: Rejecting invalid condition and depth-source combinations
- **WHEN** a caller requests `visual_colormap` or `metric_prompt` with depth source `rgb_only`, or when the selected depth file is missing from the Scene Bundle
- **THEN** the formatter fails before inference with a typed configuration error describing the missing or incompatible depth source

### Requirement: Quantized On-Device VLM Runner and Staged Memory Lifecycle
The system MUST execute `SmolVLM2-500M` with 4-bit weights via `mlx-swift` as the primary on-device VLM only after capture and focal-stack buffers are released, and SHALL unload weights and purge caches between runs to remain below the iPhone 13 Pro Jetsam ceiling. FastVLM is deferred from this change unless a compatible 4-bit checkpoint/backend is validated.

#### Scenario: Pre-load memory gating and staged buffer release
- **WHEN** an inference run is requested after capture or DfF calibration
- **THEN** the runner verifies the camera session and focal-stack buffers are unloaded and checks `os_proc_available_memory` against the configured minimum headroom threshold before loading 4-bit VLM weights

#### Scenario: Explicit model unload and cache purge between runs
- **WHEN** an inference run completes, fails, or is cancelled
- **THEN** the runner releases the model instance and purges framework GPU/Metal caches so subsequent runs or condition switches do not accumulate resident weights

#### Scenario: Graceful abort on insufficient available memory or memory pressure
- **WHEN** `os_proc_available_memory` is below the safety threshold prior to load or a system memory-warning notification arrives during execution
- **THEN** the runner aborts or refuses model load, purges cached buffers, and records an aborted status instead of risking Jetsam termination

### Requirement: On-Device Hardware Telemetry and Scene Bundle Export
The system SHALL capture per-run latency, throughput, memory footprint, and thermal state telemetry for every VLM inference attempt and atomically persist the records to `ondevice_vlm_runs.json` in the active Scene Bundle.

#### Scenario: Logging a completed inference run
- **WHEN** an on-device VLM inference run finishes generating a response
- **THEN** the system appends a record to `ondevice_vlm_runs.json` containing run metadata, model ID, condition, depth source, TTFT (ms), decode speed (tok/s), total latency (ms), peak `phys_footprint` (MB), minimum `os_proc_available_memory` (MB), `ProcessInfo.thermalState`, and the response text

#### Scenario: Atomic preservation across multi-condition evaluation runs
- **WHEN** a sequence of runs executes and a later run aborts due to low memory or thermal throttling
- **THEN** all previously completed run records and the aborted run's telemetry remain intact and valid JSON in `ondevice_vlm_runs.json`

### Requirement: Fresh Depth Resampling Against Recomputed DfF Outputs
When preparing or executing on-device VLM VQA for a Scene Bundle on disk, the system SHALL resample marker depths (`dff_depth_m`, and `lidar_depth_m` when unpopulated) from the current `dff_depth.bin` and paired LiDAR map in the Scene Bundle so VQA evaluations never inject stale `som_markers.json` depths after a DfF rerun.

#### Scenario: VQA evaluation uses updated dff_depth.bin after a DfF rerun
- **WHEN** a Scene Bundle has an existing `som_markers.json` saved prior to a DfF rerun, and the user subsequently reruns DfF (overwriting `dff_depth.bin`) and launches VQA (`metric_prompt` or `visual_colormap` with `dff`)
- **THEN** `VQAWorkflowCoordinator` and `VQAEvaluationView` resample marker depths from the current `dff_depth.bin` on disk before formatting the prompt and image, while `DepthPromptFormatter.format` preserves caller-provided marker depths when `preferLiveBundleDepths` is `false`

#### Scenario: SoM annotation view surfaces and resamples stale DfF depths
- **WHEN** `SoMAnnotationView` opens a bundle whose `dff_run_metadata.json` (or `dff_depth.bin` modification date) is newer than `som_markers.json`
- **THEN** the view notifies the user and resamples marker `dff_depth_m` values from the current `dff_depth.bin` without altering marker IDs, normalized coordinates, or `patch_radius`

### Requirement: On-Device VLM VQA Rerun and Run Comparison
The system SHALL support VQA reruns on any captured Scene Bundle across supported models, encoding conditions, and depth sources, including one-tap reruns of prior `VLMRunLogStore` entries. Reruns SHALL preserve the staged `CaptureBufferReleasing` handoff, append records to `ondevice_vlm_runs.json`, and allow inline comparison with prior runs.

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
