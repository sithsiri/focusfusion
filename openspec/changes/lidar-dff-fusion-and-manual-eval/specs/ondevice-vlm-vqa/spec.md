# Spec Delta

## MODIFIED Requirements

### Requirement: Set-of-Mark Spatial Grounding and Persistence
The system SHALL allow users to place, remove, or load numbered spatial markers (`[1]`, `[2]`, ...) on a Scene Bundle reference RGB image, render high-contrast marker overlays, sample local `DfF`, `LiDAR`, and `Fused` depths in meters within a configured patch radius, and persist `som_markers.json` (including optional `manual_depth_m` physical measurements) without performing ungrounded natural-language entity resolution.

#### Scenario: Interactive marker placement and depth sampling
- **WHEN** the user taps coordinates on the reference RGB image with an active `patch_radius`
- **THEN** the system assigns sequential 1-based marker IDs, draws high-contrast `[N]` markers on the preview, samples valid finite positive `dff_depth.bin`, `fused_depth.bin` (when present), and LiDAR meter values inside `patch_radius`, and saves `som_markers.json` in the Scene Bundle

#### Scenario: Deterministic replay from existing som_markers.json
- **WHEN** a user or evaluation harness loads an existing `som_markers.json` for a Scene Bundle
- **THEN** the system restores the exact marker IDs, normalized `[x, y]` coordinates, `patch_radius`, sampled depths, and any recorded `manual_depth_m` values without requiring manual taps

#### Scenario: Missing or invalid depth pixels within marker patch
- **WHEN** a marker patch contains no valid positive finite depth samples in `DfF`, `LiDAR`, or `Fused`
- **THEN** the system records `null` for that depth source on the affected marker and preserves valid values from the remaining sources without crashing

### Requirement: Depth-Encoding Prompt and Image Formatters
The system SHALL format VLM inputs for three encoding conditions (`rgb_only`, `visual_colormap`, and `metric_prompt`) across supported depth sources (`rgb_only`, `dff`, `lidar`, `fused`) using deterministic overlays, color scales, and structured marker-depth text.

#### Scenario: Formatting the rgb_only baseline condition
- **WHEN** formatting a query with condition `rgb_only` and depth source `rgb_only`
- **THEN** the formatter outputs the marked RGB image and the user question with no depth map or metric depth text injected

#### Scenario: Formatting the visual_colormap condition with Turbo depth and legend
- **WHEN** formatting a query with condition `visual_colormap` and depth source `dff`, `lidar`, or `fused`
- **THEN** the formatter renders a Turbo-colorized depth map with matching `[1]`, `[2]` markers and a min/max meter legend alongside the marked RGB image (or a single side-by-side composite when single-image mode is required) plus the question

#### Scenario: Formatting the metric_prompt condition with structured depth grounding
- **WHEN** formatting a query with condition `metric_prompt` and depth source `dff`, `lidar`, or `fused`
- **THEN** the formatter outputs the marked RGB image and appends compact per-marker meter grounding (such as `[1]: 0.84m, [2]: 1.42m`) sourced exclusively from the selected depth source alongside the question

#### Scenario: Rejecting invalid condition and depth-source combinations
- **WHEN** a caller requests `visual_colormap` or `metric_prompt` with depth source `rgb_only`, or when the selected depth file (`dff_depth.bin`, `lidar_depth.bin`, or `fused_depth.bin`) is missing from the Scene Bundle
- **THEN** the formatter fails before inference with a typed configuration error describing the missing or incompatible depth source

### Requirement: On-Device VLM VQA Rerun and Run Comparison
The system SHALL support VQA reruns on any captured Scene Bundle across supported models, encoding conditions, and depth sources (including `fused`), including one-tap reruns of prior `VLMRunLogStore` entries. Reruns SHALL preserve the staged `CaptureBufferReleasing` handoff, append records to `ondevice_vlm_runs.json`, and allow inline comparison with prior runs.

#### Scenario: One-tap rerun of a prior VLMRunLogStore record
- **WHEN** a user selects **Rerun** on a historical `OnDeviceVLMRunRecord` in `VQAEvaluationView`
- **THEN** the system resolves the matching `VLMModelPreset` (or custom `model_id` fallback), `(condition, depth_source)` pair, `question`, and `max_tokens`, ensures `CaptureBufferReleasing.releaseResourcesForVLM()` and memory preflight pass, executes inference against the current Scene Bundle files, and appends a new `OnDeviceVLMRunRecord` (recording optional `parent_run_id` and active `dff_run_timestamp_iso8601`) to `ondevice_vlm_runs.json`

#### Scenario: Direct VQA rerun entry for annotated bundles
- **WHEN** a saved Scene Bundle in `BundleListView` or `DepthComparisonView` already contains `som_markers.json`
- **THEN** the user can open `VQAEvaluationView` directly (or via `SoMAnnotationView`) to run fresh single-condition or batch multi-condition evaluations (including `fused` conditions when `fused_depth.bin` is available) against the latest depth maps, and dismissing `VQAEvaluationView` triggers `onDismissResumeCapture` cleanly

#### Scenario: Inline comparison between rerun and prior VLM runs
- **WHEN** `ondevice_vlm_runs.json` contains multiple runs for the same Scene Bundle (for example, before and after a DfF rerun or across different models/conditions)
- **THEN** `VQAEvaluationView` displays each run's model, condition/depth source, `metric_summary`, response text, TTFT (ms), decode throughput (tok/s), total latency (ms), peak `phys_footprint` (MB), and DfF run timestamp/lineage so the user can compare outputs cleanly

#### Scenario: VLM VQA reruns never mutate raw capture inputs
- **WHEN** any VLM VQA rerun executes on a Scene Bundle
- **THEN** `rgb_frames/`, `rgb_reference.png`, `lidar_depth.bin`, `lidar_confidence.bin`, and `metadata.json` remain unmodified on disk

## ADDED Requirements

### Requirement: Fresh Fused Depth Resampling in VQA and SoM Workflows
When `fused_depth.bin` exists in a Scene Bundle on disk, `VQAWorkflowCoordinator`, `VQAEvaluationView`, and `SoMAnnotationView` SHALL sample `fused_depth_m` from the current `fused_depth.bin` before formatting `fused` VQA prompts or displaying marker depths.

#### Scenario: VQA evaluation uses updated fused_depth.bin after refusion
- **WHEN** a user runs `metric_prompt` or `visual_colormap` with depth source `fused` after `fused_depth.bin` has been regenerated
- **THEN** `VQAWorkflowCoordinator` resamples `fused_depth_m` from the current `fused_depth.bin` on disk before formatting the prompt and image
