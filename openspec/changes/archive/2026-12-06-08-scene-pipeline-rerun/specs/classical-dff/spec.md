## ADDED Requirements

### Requirement: Explicit Single-Scene DfF Rerun and Preview Refresh
When viewing any saved Scene Bundle v1 in `BundleListView`, `DepthComparisonView`, or `ContentView`'s last-captured preview, the system SHALL allow the user to explicitly rerun Classical DfF (`MetalDffPipeline.processSceneBundle`) even when `dff_depth.bin` already exists on disk, atomically overwriting `dff_depth.bin` and immediately refreshing the displayed side-by-side depth preview, `AbsRel`, `RMSE`, `delta1`, reconstruction latency, and `MemorySnapshot` metrics.

#### Scenario: Rerun DfF overwrites existing dff_depth.bin and refreshes DepthComparisonView
- **WHEN** a user triggers **Rerun DfF** for a saved Scene Bundle that already contains `dff_depth.bin` (from `BundleListView`, `DepthComparisonView`, or `ContentView`)
- **THEN** the system executes `MetalDffPipeline.processSceneBundle` using the active `CalibrationLUT`, atomically overwrites `dff_depth.bin`, rebuilds `DepthPreviewPackage`, and updates `DepthComparisonView` (and `CameraSessionCoordinator.lastDepthPreview` when applicable) with the new colorized preview, `AbsRel`, `RMSE`, `delta1`, latency, and memory metrics

#### Scenario: Viewing existing depth without explicit rerun uses cached dff_depth.bin
- **WHEN** a user opens Depth Preview (`forceRerun == false`) for a saved Scene Bundle that already contains `dff_depth.bin`
- **THEN** the system loads the existing `dff_depth.bin` without re-running `MetalDffPipeline.processSceneBundle` unless the user explicitly triggers a rerun

#### Scenario: Rerun rejected while capture or another DfF/VLM task is busy
- **WHEN** a capture sweep or another DfF/VLM run is currently active
- **THEN** the UI disables or rejects starting a concurrent DfF rerun without corrupting active buffers or `dff_depth.bin`

### Requirement: Batch DfF Rerun Across Saved Bundles
The system SHALL allow users to rerun Classical DfF sequentially across all saved Scene Bundle v1 directories or a user-selected subset in `BundleListView`, reporting per-scene progress, supporting cancellation, isolating per-scene errors, and reclaiming intermediate Metal and focal-stack buffers between scenes.

#### Scenario: Batch rerun processes selected bundles sequentially with live progress
- **WHEN** a user triggers **Rerun All** or **Rerun Selected** across multiple saved bundles
- **THEN** the system processes one bundle at a time in a background task reusing a single `MetalDffPipeline` instance, releases `DfFScratchContext` and frame luma arrays after each bundle completes, and updates live progress (`completed / total` and active `scene_id`)

#### Scenario: Single corrupt bundle does not abort the batch
- **WHEN** one bundle in a batch fails (such as missing frames, invalid `metadata.json`, or incompatible calibration)
- **THEN** the system records the error for that `scene_id`, continues processing all remaining selected bundles, and presents a completion summary listing succeeded and failed bundles with their metrics or error reasons

#### Scenario: User cancels an in-progress batch rerun
- **WHEN** the user taps Cancel during a batch DfF rerun
- **THEN** the batch stops before starting the next queued bundle, preserves already-completed `dff_depth.bin` overwrites, and reports completed vs. cancelled counts

### Requirement: Derived DfF Run Metadata Sidecar and Raw Capture Immutability
The system SHALL record derived DfF run metadata (run timestamp, active `CalibrationLUT` version/timestamp/model parameters, reconstruction latency breakdown, `MemorySnapshot`, and LiDAR accuracy metrics when paired LiDAR is present) in a separate derived sidecar file `dff_run_metadata.json`, and MUST NEVER modify raw immutable capture inputs (`rgb_frames/`, `rgb_reference.png`, `lidar_depth.bin`, `lidar_confidence.bin`, or `metadata.json`) during single-scene or batch reruns.

#### Scenario: Rerun persists dff_run_metadata.json without touching raw capture inputs
- **WHEN** Classical DfF reruns on a saved Scene Bundle v1
- **THEN** `dff_depth.bin` and `dff_run_metadata.json` are updated atomically while `rgb_frames/`, `rgb_reference.png`, `lidar_depth.bin`, `lidar_confidence.bin`, and `metadata.json` remain byte-for-byte unchanged
