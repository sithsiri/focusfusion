<img src="assets/icon.svg" width="64" height="64" alt="">

# FocusFusion

FocusFusion is an iPhone computational-photography and spatial-reasoning research project. It captures focal stacks and LiDAR depth, reconstructs metric depth from focus (DfF), and compares how RGB and depth cues affect spatial visual question answering (VQA). The repository contains an iOS capture and evaluation app plus offline Python tools for the Depth & 3D Benchmark and Spatial Reasoning Benchmark.

The project is just an experimental research prototype. Device performance, model availability, and benchmark results depend on the iPhone, calibration, and model setup.

## What is implemented

- **iOS capture:** AVFoundation focal sweeps, camera capability probing, paired RGB/LiDAR capture, exposure and white-balance locking, and export of self-contained Scene Bundle v1 directories.
- **On-device classical DfF:** Swift, Metal, and Accelerate frame registration, focus-volume construction and filtering, sub-frame focus estimation, metric calibration, and depth comparison against LiDAR.
- **Focus calibration:** In-app guided calibration capture and fitting, candidate preview, activation/export/reset of the active calibration, and calibrated focal-sweep scheduling.
- **Saved-scene workflows:** Browse and share captures, rerun DfF for one or multiple scenes, inspect depth metrics, annotate Set-of-Mark (SoM) points, and rerun VQA on saved bundles.
- **On-device VLM:** MLX-Swift runners for 4-bit FastVLM and SmolVLM2 variants, with RGB-only, visual depth-colormap, and compact metric-depth prompt formats. Runs log inference, memory, and thermal telemetry.
- **Python DfF tools:** Calibration, standalone inference, and LiDAR comparison using an independent Python implementation.
- **Depth & 3D Benchmark:** Multi-scene adapters for classical and optional neural DfF and monocular depth models; depth metrics, point-cloud outputs, reports, and plots.
- **Spatial Reasoning Benchmark:** LiDAR-grounded question generation and audit, seven input ablations, cloud and optional local VLM runners, on-device-run ingestion, scoring, Pareto reports, and correlation with Depth & 3D Benchmark depth error.

The benchmark code supports these experiments; it does not imply that every model backend has been installed, every adapter has been run, or a full benchmark has been completed.

## Architecture

```mermaid
flowchart LR
    subgraph iOS["iOS app"]
        CAM["AVFoundation capture<br/>RGB focal sweep + LiDAR"]
        COORD["CameraSessionCoordinator"]
        DFF["Metal DfF pipeline<br/>registration + focus volume"]
        CAL["Calibration LUT"]
        VLM["MLX on-device VLMs<br/>RGB, depth, and SoM prompts"]
        CAM --> COORD
        COORD --> BUNDLE
        CAL --> DFF
        DFF --> BUNDLE
        BUNDLE --> VLM
    end

    BUNDLE["Scene Bundle v1<br/>metadata, RGB stack, LiDAR, derived files"]

    subgraph Python["Mac/Python workflows"]
        DFFPY["focusfusion_dff<br/>calibration, inference, LiDAR evaluation"]
        DEPTH3D["Depth & 3D Benchmark<br/>2D/3D metrics, PLY, plots"]
        SPATIAL["Spatial Reasoning Benchmark<br/>question suite, runners, scoring"]
        ADAPTERS["Depth and VLM backends<br/>classical/neural DfF, monocular depth, cloud/local"]
    end

    BUNDLE -->|"share/export"| DFFPY
    DFFPY -->|"dff_depth.bin + report"| BUNDLE
    BUNDLE --> DEPTH3D
    BUNDLE --> SPATIAL
    ADAPTERS --> DEPTH3D
    ADAPTERS --> SPATIAL
    DEPTH3D -->|"monocular depth + metrics"| SPATIAL
```

**Data flow:** the iOS app captures a focal sweep and paired LiDAR frame, then writes a self-contained Scene Bundle v1. The active calibration LUT maps on-device focus estimates to metric depth; the Swift/Metal DfF pipeline or Python implementation produces `dff_depth.bin`, while LiDAR remains the evaluation reference rather than an inference input. Saved bundles can also feed SoM annotations and on-device VLM runs.

**Offline evaluation:** exported bundles are validated and loaded by the Python packages. The Depth & 3D Benchmark runs depth adapters and produces 2D/3D metrics, PLY point clouds, plots, and optional depth exports; the Spatial Reasoning Benchmark builds spatial questions, runs RGB/depth ablations through cloud, local, or previously ingested on-device VLMs, and correlates VQA accuracy with depth error.

## iOS app

Open `FocusFusionCapture/FocusFusionCapture.xcodeproj` in Xcode and run the **FocusFusionCapture** scheme on an iPhone. The project targets iOS 17 and iPhone. A LiDAR-equipped iPhone is required for paired LiDAR capture and the in-app LiDAR calibration/comparison workflows; use a device that supports the desired MLX model for on-device VLM runs.

The main app workflows include:

1. Capture and save a focal sweep with RGB reference and LiDAR data.
2. Compute or rerun DfF, then inspect depth previews and error metrics.
3. Calibrate focus from guided new captures or saved scenes; preview and activate a compatible LUT.
4. Place numbered SoM markers, sample depth, run VQA conditions/models, and compare logged runs.

App-created bundles and calibration files are stored on-device. Use the app's share/export actions to move bundles to the Mac for offline evaluation.

## Python setup

Python 3.10 or newer is required. Install the package and its core dependencies from the `python/` directory:

```bash
cd python
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

The core install supports Scene Bundle handling, classical DfF, and reporting. Install optional model dependencies for Depth & 3D Benchmark neural/monocular adapters or local VLM inference:

```bash
python -m pip install -e '.[bench]'
```

For Core ML-specific profiling tools on macOS, install the optional extra with `python -m pip install -e '.[coreml]'`. Run the Python tests from `python/`:

```bash
python -m pytest
```

## Scene Bundle v1

Each scene is a directory named `scene_<timestamp>_<id>/`. The capture bundle contains:

```text
scene_<timestamp>_<id>/
├── metadata.json              # schema, capture mode, dimensions/intrinsics, sweep and camera metadata
├── rgb_reference.png          # reference image
├── rgb_frames/
│   └── frame_00.png ...       # focal stack
├── lidar_depth.bin            # little-endian Float32 meters on the LiDAR grid
└── lidar_confidence.bin       # UInt8 confidence values (0, 1, or 2), same grid as LiDAR depth
```

Derived files are added as workflows run. These include `dff_depth.bin` and `dff_run_metadata.json` for DfF, `calibration_lut.json` for scene-level calibration data when applicable, `mono_fm_depth.bin` for a Depth & 3D Benchmark export, `som_markers.json` for annotations, and `ondevice_vlm_runs.json` for VLM results and telemetry. Depth binaries are row-major Float32 meters; dimensions and alignment are described by the scene metadata and the producing workflow.

Validate a bundle before evaluating it:

```bash
python scripts/verify_scene_bundle.py data/captures/scene_20261204_044857_f3e42f
```

The verifier checks the Scene Bundle v1 schema, images, dimensions, focal sweep, and LiDAR depth/confidence files.

## Python workflows

Run module CLIs from the `python/` directory after activating the environment above.

### Classical DfF

Fit a calibration LUT from one or more paired captures:

```bash
python -m focusfusion_dff.cli calibrate \
  ../data/captures/scene_20261204_044857_f3e42f \
  ../data/captures/scene_20261204_045016_66708c \
  --out ../outputs/calibration_lut.json
```

Run inference on a bundle or evaluate it against its LiDAR reference:

```bash
python -m focusfusion_dff.cli infer ../data/captures/scene_20261204_044857_f3e42f \
  --lut ../outputs/calibration_lut.json

python -m focusfusion_dff.cli evaluate ../data/captures/scene_20261204_044857_f3e42f \
  --lut ../outputs/calibration_lut.json \
  --report-dir ../outputs/eval/dff
```

Inference maps focus estimates through the supplied calibration LUT; the standalone inference path does not read LiDAR. Evaluation uses LiDAR to calculate comparison metrics and diagnostic images.

### Depth & 3D Benchmark

Evaluate one or more bundles (or a parent directory of bundles):

```bash
python -m focusfusion_eval.cli ../data/captures \
  --out-dir ../outputs/eval/depth_3d \
  --methods classical_dff depth_anything_v2_small depth_pro
```

The CLI can also select `depth_anything_v2_large` and optional neural DfF backends (`dfv`, `focusmamba`, `aif_depthnet`, or a custom adapter). Model weights and optional dependencies may be needed. Reports include per-scene and aggregate depth metrics; point clouds, plots, and `mono_fm_depth.bin` exports can be controlled with CLI flags. Run `python -m focusfusion_eval.cli --help` for options.

### Spatial Reasoning Benchmark

Generate a question suite and QA audit manifest from annotated bundles:

```bash
python -m focusfusion_vqa.cli generate ../data/captures \
  --out-dir ../outputs/eval/spatial_reasoning
```

The suite covers relative ordering, metric distance, depth gaps, and multi-marker ordering. Review the generated audit manifest before scoring. The runner supports a seven-cell matrix: RGB-only, plus DfF, monocular depth, or LiDAR represented as either a visual colormap or compact metric prompt.

Available CLI subcommands include `apply-audit`, `run-cloud`, `run-offline`, `ingest-ondevice`, and `evaluate`. Cloud runs use OpenRouter and require `OPENROUTER_API_KEY` in the local environment. Responses are cached on disk; keep API keys out of source control. Device runs can be ingested from each scene's `ondevice_vlm_runs.json`; scoring can produce summary/Pareto reports and, when bundle inputs are supplied, correlate VQA accuracy with Depth & 3D Benchmark depth error.

```bash
python -m focusfusion_vqa.cli --help
python -m focusfusion_dff.cli --help
python -m focusfusion_eval.cli --help
```

## Repository layout

```text
FocusFusionCapture/             iOS app, capture, DfF, VLM, and UI
  FocusFusionCaptureTests/       Swift tests
python/
  focusfusion_dff/               Python DfF, bundle I/O, and calibration
  focusfusion_eval/              Depth & 3D Benchmark
  focusfusion_vqa/               Spatial Reasoning Benchmark
  tests/                         Python tests
scripts/                         Bundle validation and profiling utilities
data/captures/                   Example Scene Bundle v1 captures
outputs/                         Evaluation, diagnostic, and profiling outputs
openspec/specs/                  Current durable specifications
openspec/changes/                Active OpenSpec changes
openspec/changes/archive/        Completed change records
```

OpenSpec documents the capture, DfF, on-device VQA, Depth & 3D Benchmark, and Spatial Reasoning Benchmark behavior. The Python CLIs' `--help` output is the authoritative reference for command options.
