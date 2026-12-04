<img src="assets/icon.svg" width="64" height="64" alt="">

# FocusFusion

**FocusFusion** is a mobile machine learning and computational photography project investigating whether software **Depth from Focus (DfF)** on a smartphone can bridge the gap between RGB-only inputs and hardware LiDAR for **3D Spatial Visual Question Answering (VQA)** and **3D reconstruction**—comparing cloud foundation models against quantized on-device Vision-Language Models (VLMs) running on an **iPhone 13 Pro**.

> **Project Status:** Architecture and incremental specifications are complete under `openspec/changes/`. Implementation proceeds milestone-by-milestone from hardware spike to full benchmark evaluation.

---

## Research Motivation & Gaps Addressed

Most spatial-reasoning benchmarks rely on desktop RGB-D datasets or single-image monocular depth estimators evaluated with large server-side VLMs. FocusFusion targets two under-explored mobile-computing questions on real handheld captures:

1. **How should depth be fed to tiny quantized on-device VLMs?**
   - Passing a **visual depth colormap** alongside RGB forces a frozen 0.5B–1.5B VLM to decode arbitrary color gradients and roughly doubles visual token memory and latency.
   - Translating depth into **compact metric spatial prompts** (e.g., `[1]: 0.84m, [2]: 1.42m` anchored to visual markers) costs only a few text tokens and directly supplies metric scale.
   - FocusFusion explicitly ablates **`Visual Colormap`** vs. **`Compact Metric Prompting`** across Cloud Large VLMs and 4-bit On-Device VLMs.

2. **Where does calibrated handheld DfF stand against Monocular Depth Foundation Models and LiDAR?**
   - **Depth from Focus (DfF)** requires no LiDAR sensor (generalizing to non-Pro phones) and recovers true **metric scale** once `lensPosition` is calibrated, at the cost of focal-sweep capture time and sensitivity to hand shake or low texture.
   - **Monocular Depth Foundation Models** (e.g., *Depth Anything V2*, *Apple Depth Pro*) run on a single RGB frame with zero stack-motion artifacts, though relative models lack metric scale without alignment.
   - **LiDAR** provides the hardware ground-truth reference on iPhone 13 Pro.

---

## System Architecture

FocusFusion is split into an **on-device iOS pipeline** (capturing data, computing classical DfF, and running real quantized VLMs with hardware telemetry) and an **offline Python benchmark harness** (evaluating Track B depth/3D reconstruction and Track A VQA across all modalities and model tiers):

```text
+------------------------------------------------------------------------+
| PART 1: iOS APP (iPhone 13 Pro - Swift / AVFoundation / Metal / MLX)   |
+------------------------------------------------------------------------+
|  1. Multimodal Capture (diopter-spaced focal sweep, locked AE/AWB)     |
|       +--> Focal Stack [10-15 RGB frames] + lens_position + intrinsics |
|       +--> LiDAR Depth [Float32 m] + Confidence [UInt8 0/1/2]          |
|  2. On-Device Classical DfF (Metal / Accelerate)                       |
|       +--> Frame alignment (hand tremor + focus breathing)             |
|       +--> Cost-volume filtering + quadratic peak + 1/d LiDAR LUT      |
|       +--> Free all focal-stack & cost-volume buffers!                 |
|  3. Set-of-Mark VQA & On-Device 4-bit VLM (FastVLM / SmolVLM2)         |
|       +--> Interactive [1], [2] overlays + RGB / Colormap / Metric     |
|       +--> Log TTFT, tok/s, latency, peak RAM, thermalState            |
|  4. Export Self-Contained Scene Bundle v1 (Files / AirDrop)            |
+------------------------------------------------------------------------+
                                    |
                                    v
+------------------------------------------------------------------------+
| PART 2: PYTHON BENCHMARK HARNESS (Offline Evaluation & Reporting)      |
+------------------------------------------------------------------------+
|  Track B: Depth & 3D Recon            Track A: Spatial VQA Matrix      |
|  * On-Device Classical DfF            * Cloud Large VLMs vs On-Device  |
|  * Offline Neural DfF (DFV, etc.)     * RGB vs DfF vs Mono-FM vs LiDAR |
|  * Monocular FMs (Depth Anything V2,  * Visual Colormap vs Metric      |
|    Apple Depth Pro)                     Spatial Prompting              |
|  * Eval vs LiDAR: AbsRel, RMSE,       * Eval: Accuracy by question     |
|    delta1, 3D Chamfer / F-score         type, Pareto curves, and       |
|  * Exports mono_fm_depth.bin            Track B RMSE correlation       |
+------------------------------------------------------------------------+
```

---

## Target Hardware & Mobile Constraints

Everything in the mobile pipeline is designed around the physical constraints of the **iPhone 13 Pro**:

| Constraint / Feature | Spec / Design Implication |
| :--- | :--- |
| **SoC & Memory** | A15 Bionic with **6 GB LPDDR4X RAM** (~3.0–3.5 GB practical iOS foreground Jetsam ceiling). |
| **Staged Memory Lifecycle** | Camera sessions and focal-stack `CVPixelBuffer`/Metal allocations are **completely released** after DfF finishes and before loading 4-bit VLM weights; models are unloaded and GPU caches purged between runs. |
| **On-Device VLM Budget** | Targets **4-bit 0.5B–1.5B** models (primary: Apple `FastVLM-0.5B` / `FastVLM-1.5B` via `mlx-swift` or CoreML; fallback: `SmolVLM2`) to leave safe RAM margin for iOS. |
| **LiDAR + Manual Focus** | `AVCaptureDevice.DeviceType.builtInLiDARDepthCamera` is probed on startup for concurrent `setFocusModeLocked(lensPosition:)` + `AVCaptureDepthDataOutput` support (`single_session`), with an automatic `sequential_handoff` fallback (`builtInWideAngleCamera` sweep -> `builtInLiDARDepthCamera` snapshot). |
| **Diopter-Spaced Sweep** | Focus steps (`10–15` frames) are sampled **uniformly in diopters (`1/d`)** rather than raw `0.0–1.0` `lensPosition`, preventing wasted resolution in macro distances while covering typical indoor `0.25m–5.0m` scenes. |

---

## Key Design Choices

### 1. Classical DfF On-Device + Neural DfF Offline
- **On-device (`02-classical-dff-calibration`)**: Classical DfF (frame registration for tremor & focus-breathing scale, Modified Laplacian / Tenengrad focus cost volume, edge-aware guided/bilateral slice filtering, 3-point quadratic sub-frame peak interpolation, and a LiDAR-fitted `1/d` reciprocal calibration curve in `calibration_lut.json`) runs in Metal/Accelerate under a `< 250–500 ms` latency budget with zero extra neural weights competing for RAM.
- **Offline (`04-depth-3d-benchmark`)**: Learned/Neural DfF (e.g., pretrained DFV / FocusMamba / AiF-DepthNet) runs in Python over exported focal stacks so the final report compares both classical and neural DfF against Monocular Depth FMs without risking iOS OOM crashes.

### 2. Set-of-Mark (`[1]`, `[2]`, `[3]`) Spatial Grounding
- Rather than running an extra object detector on-device or suffering ambiguous natural-language references (e.g., *"the mug"*), scenes use numbered **Set-of-Mark overlays** (`[1]`, `[2]`, `[3]`).
- This lets ground-truth depths be computed deterministically from high-confidence LiDAR pixels at each marker patch, enables clean `metric_prompt` injection (`[1]: 0.84m, [2]: 1.42m`), and works cleanly with small 0.5B–1.5B VLMs.

### 3. Dual-Track Evaluation Matrix
- **Track B (Depth & 3D Reconstruction)**:
  - Evaluates On-Device Classical DfF, Offline Neural DfF, Relative Mono-FMs (*Depth Anything V2* under median-scaled and affine alignment), and Metric Mono-FMs (*Apple Depth Pro* using `cameraIntrinsicMatrix`).
  - Metrics: `AbsRel`, `SqRel`, `RMSE`, `RMSE_log`, `delta < 1.25 / 1.25^2 / 1.25^3`, stratified by LiDAR confidence (`>= 1`, `== 2`), range (`<0.5m` vs. `0.5–3.0m`), and failure modes (low-texture, handheld motion), plus 3D point-cloud Chamfer Distance, F-score, and `.ply` exports.
- **Track A (Spatial VQA — 7 Input Ablations x Model Tiers)**:
  - **7 Input Conditions**: `rgb_only`, plus `{dff, mono_fm, lidar}` x `{visual_colormap, metric_prompt}`.
  - **4 Question Templates**: `relative_ordinal`, `metric_distance`, `depth_gap`, `multi_object_ordering`.
  - **Metrics**: Exact-match accuracy, MAE, RMSE, `±10%`, `±0.2m`, JSON/regex parse-failure rates, accuracy vs. latency/RAM/token Pareto frontiers, and **Pearson/Spearman correlation between Track B depth error and Track A VQA accuracy**.
  - Measured on-device iPhone 13 Pro runs (`device_measured`) are kept strictly separate from any offline quantized baselines (`offline_quantized`) and cloud API runs (`cloud_api`).

---

## Scene Bundle v1 Data Contract

Each capture produces a self-contained directory (`scene_<YYYYMMDD_HHMMSS>_<id>/`) shared across the iOS app and Python evaluation scripts:

```text
scene_<YYYYMMDD_HHMMSS>_<id>/
├── metadata.json          # schema_version "1.0", capture_mode, intrinsics, AE/AWB, sweep frames, LiDAR meta
├── rgb_reference.png      # Reference RGB frame aligned to depth grid / LiDAR snapshot
├── lidar_depth.bin        # Little-endian Float32 depth in meters (H_d x W_d)
├── lidar_confidence.bin   # UInt8 confidence levels {0, 1, 2} (H_d x W_d)
├── rgb_frames/
│   ├── frame_00.png       # Diopter-spaced focal stack frames (10-15 PNGs)
│   └── ...
├── dff_depth.bin          # [Added in 02] On-device Classical DfF Float32 meters
├── calibration_lut.json   # [Added in 02] Fitted 1/d lensPosition -> meters curve
├── som_markers.json       # [Added in 03] Set-of-Mark coordinates, patch radius, sampled depths
├── ondevice_vlm_runs.json # [Added in 03] On-device VLM responses + TTFT, tok/s, RAM, thermal telemetry
└── mono_fm_depth.bin      # [Added in 04] Standardized Metric Mono-FM Float32 meters for Track A
```

---

## Incremental Roadmap (OpenSpec Changes)

Implementation is structured into **five sequential milestones** so hardware, optical, and memory risks are validated early before scaling dataset collection and benchmarks:

| Milestone | OpenSpec Change | What It Builds & Tests | Validation Gate |
| :--- | :--- | :--- | :--- |
| **1. Hardware Spike** | [`01-capture-hardware-spike`](openspec/changes/01-capture-hardware-spike/proposal.md) | Minimal iOS AVFoundation capture app + Scene Bundle v1 export + Python bundle sanity checker | Proves `single_session` vs. `sequential_handoff` on iPhone 13 Pro and exports valid bundles to macOS |
| **2. Classical DfF** | [`02-classical-dff-calibration`](openspec/changes/02-classical-dff-calibration/proposal.md) | Python DfF prototype, `1/d` LiDAR calibration LUT, Metal/Accelerate on-device DfF, live preview & buffer release | Confirms handheld DfF `AbsRel`/`RMSE` vs. LiDAR, `< 250–500 ms` latency, and post-DfF RAM reclamation |
| **3. On-Device VLM** | [`03-ondevice-vlm-runner`](openspec/changes/03-ondevice-vlm-runner/proposal.md) | Set-of-Mark UI, `rgb_only` / `visual_colormap` / `metric_prompt` formatters, 4-bit FastVLM/SmolVLM2 runner, telemetry | Proves zero Jetsam OOM kills on 6 GB iPhone 13 Pro and logs valid `ondevice_vlm_runs.json` |
| **4. Track B Eval** | [`04-depth-3d-benchmark`](openspec/changes/04-depth-3d-benchmark/proposal.md) | Multi-scene (30–60 scenes) Classical DfF vs. Neural DfF vs. Depth Anything V2 / Depth Pro vs. LiDAR + 3D `.ply` + `mono_fm_depth.bin` | Quantifies 2D/3D depth trade-offs and exports `mono_fm_depth.bin` for Track A |
| **5. Track A Eval** | [`05-spatial-vqa-benchmark`](openspec/changes/05-spatial-vqa-benchmark/proposal.md) | SoM VQA suite, LiDAR GT + QA audit, Cloud vs. On-Device evaluation matrix, Pareto & cross-track correlation plots | Produces final accuracy-vs-efficiency tables and Track B -> Track A correlation results |

### Working with the OpenSpec Workflow

Inspect all active changes and verify specification compliance using the OpenSpec CLI:

```bash
openspec list
openspec status --change "01-capture-hardware-spike"
openspec validate "01-capture-hardware-spike" --strict
```

To begin implementing Milestone 1, run `/openspec-apply-change 01-capture-hardware-spike` in your agent workflow.

---

## Repository Structure

```text
focusfusion/
├── README.md
├── assets/
│   └── icon.svg
└── openspec/
    ├── config.yaml
    ├── specs/               # Durable specs (populated as changes are archived)
    └── changes/
        ├── 01-capture-hardware-spike/
        ├── 02-classical-dff-calibration/
        ├── 03-ondevice-vlm-runner/
        ├── 04-depth-3d-benchmark/
        └── 05-spatial-vqa-benchmark/
```

*(Planned code directories during implementation: Swift/Metal iOS app, Python DfF/benchmark packages, and `scripts/verify_scene_bundle.py`.)*

---

## Deferred / Future Work

- **On-device Neural DfF**: Converting a lightweight learned focal-stack network to CoreML if time and the 6 GB RAM envelope allow.
- **Ungrounded Natural-Language Spatial VQA**: Replacing manual/scripted Set-of-Mark `[1]`, `[2]` overlays with on-device open-vocabulary detection or segmentation (e.g., YOLO / Apple Vision) mapped automatically to depth patches.

---
