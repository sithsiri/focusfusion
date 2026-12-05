# Design

## Context

Change `01-capture-hardware-spike` exports Scene Bundle v1 directories containing `metadata.json` (camera intrinsics, per-frame `lensPosition`, timestamps, frame metadata), `rgb_frames/` (swept focal stack), `lidar_depth.bin` (float32 meters), and `lidar_confidence.bin` (per-pixel confidence). On iPhone 13 Pro, sweeping `AVCaptureDevice.setFocusModeLocked(lensPosition:)` introduces both handheld micro-tremor during the burst and optical focus breathing (magnification/FOV change as lens elements move). Furthermore, iPhone 13 Pro has 6 GB total RAM (~3 GB practical iOS app jetsam ceiling), and later changes will run on-device VLMs/neural fusion alongside depth outputs.

Assumed Scene Bundle v1 contract (matching `01-capture-hardware-spike`):
- `metadata.json`: ordered frame list with filenames, `lens_position` (`0.0...1.0`), camera intrinsics matrix `K`, reference dimensions, and lens/device identifier.
- `rgb_frames/`: RGB images matching `metadata.json` frame order, plus `rgb_reference.png`.
- `lidar_depth.bin`: float32 depth in meters (aligned or projectable via intrinsics/resolution metadata to RGB).
- `lidar_confidence.bin`: uint8 confidence levels (`0`=invalid/low, `1`=low/medium, `2`=high).

## Goals / Non-Goals

**Goals:**
- Validate Classical DfF accuracy (`AbsRel`, `RMSE` vs. high-confidence LiDAR) in a fast, inspectable Python prototype before writing Metal shaders.
- Compensate for handheld tremor and focus-breathing magnification across the focal stack relative to a single reference RGB frame.
- Produce a calibrated, standalone `lensPosition -> meters` model (`calibration_lut.json`) so DfF generates metric `dff_depth.bin` without LiDAR at inference time.
- Achieve `< 250-500 ms` total on-device DfF execution on iPhone 13 Pro via Metal compute shaders + Accelerate while releasing all focal stack buffers immediately afterward.
- Provide an on-device side-by-side DfF vs. LiDAR visualization with live `AbsRel` and `RMSE` readouts.

**Non-Goals:**
- Learned/neural DfF cost aggregation, confidence-weighted LiDAR+DfF fusion, or VLM semantic depth refinement (deferred to later changes).
- Real-time 30 fps video DfF (pipeline operates per captured focal stack).
- Multi-camera stereo fusion across ultra-wide/wide/telephoto sensors.

## Decisions

### 1. Two-Stage Development: Python Prototype First, Swift/Metal/Accelerate Second
- **Decision**: Implement and ablate the complete algorithm in Python (NumPy, OpenCV, SciPy) against exported Scene Bundle v1 captures first, freezing the mathematical formulation, filter radii, and `calibration_lut.json` schema before porting to Metal compute shaders and Swift/Accelerate.
- **Rationale**: Debugging focus-breathing warps, cost-volume edge leakage, and `1/d` outlier rejection takes seconds in Python vs. minutes per Xcode device build, and yields deterministic golden reference outputs for on-device parity tests.
- **Alternative**: Direct Swift/Metal implementation. Rejected because shader iteration without reference metrics slows hyperparameter tuning.

### 2. Reference Frame Selection and Two-Component Stack Registration
- **Decision**: Select the mid-sweep frame (median `lensPosition` or `rgb_reference.png`) as the reference frame so maximum relative focus-breathing scale and tremor baseline are halved compared to anchoring at an extreme end (or aligned cleanly to `rgb_reference.png`). Register every frame to the reference using an affine+scale or homography transform (Python: OpenCV ECC / ORB+RANSAC; On-device: Metal pyramidal Lucas-Kanade / Vision registration combined with a pre-calibrated radial scale prior `s(lensPosition)`).
- **Rationale**: Pure translation misses focus breathing (radial magnification shift near image edges) and handheld roll; full 2D homography or similarity+affine handles both planar rotation/translation and isotropic breathing scale. Anchoring to `s(u)` prevents runaway warps on low-texture frames.
- **Alternative**: Unaligned stack or pure translation-only alignment. Rejected because edges in near-field macro sweeps exhibit measurable magnification drift that corrupts Laplacian peaks across slices.

### 3. Processing Resolution, Focus Measure, and Cost-Volume Filtering
- **Decision**: Run DfF cost-volume construction at a working resolution (e.g., `640x480` or `960x720`, downsampled cleanly from captured RGB via `vImage`/OpenCV) and optionally upsample `dff_depth.bin` (or store aligned to reference RGB dimensions via joint bilateral upsampling). Support Modified Laplacian (ML, 3x3/5x5 separable kernel) as primary focus measure and Tenengrad as a configurable ablation, followed by a fast guided filter (or separable joint bilateral filter) on each slice `F(:, :, k)` guided by reference luminance `I_ref`.
- **Rationale**: Full 12 MP 3D cost volumes (`4032 x 3024 x N`) would require hundreds of MBs and exceed the `250-500 ms` budget. Working at `~0.3-0.7 MP` keeps a 16-24 slice float16 cost volume under ~25 MB and runs in ~50-150 ms in Metal compute shaders, while edge-aware filtering eliminates speckle in flat walls without blurring object silhouettes.
- **Alternative**: Unfiltered WTA or 12 MP cost volume. Rejected due to noise in low-texture regions and memory/latency budget violations.

### 4. Sub-Frame Quadratic Peak + Focus Confidence Score
- **Decision**: Compute `k* = argmax_k F_tilde(y, x, k)` and refine continuous slice index via 3-point parabolic fit:
  `delta = 0.5 * (F[k*-1] - F[k*+1]) / (F[k*-1] - 2*F[k*] + F[k*+1])` (clamped to `[-0.5, 0.5]`, skipped when `k* == 0` or `k* == N-1` or denominator `>= 0`). Map continuous index to `lensPosition` via linear interpolation of `metadata.json` frame `lens_position`s. Also compute peak sharpness confidence (e.g., peak-to-median ratio and local curvature `-d2F/dk2`) to filter unreliable textureless pixels during calibration and error reporting.
- **Rationale**: Discrete frame steps (e.g., 10-15 steps) cause visible depth banding/stair-stepping; quadratic interpolation achieves sub-step precision at negligible compute cost.

### 5. Thin-Lens Reciprocal (`1/d`) Calibration Model and `calibration_lut.json`
- **Decision**: Model the relationship between continuous `lensPosition` `u in [0, 1]` and metric distance `d` (meters) in reciprocal space (`v = 1/d`, optical power / diopters): fit `1/d = a * u + b` (and test regularized degree-2/3 polynomial or monotonic spline in `1/d` vs. `u` if lens group nonlinearity is observed) using RANSAC / Huber robust regression over paired pixels where `lidar_confidence == high (2)`, `0.25m <= lidar_depth <= 5.0m`, and DfF peak confidence exceeds threshold. Store coefficients, valid `u` domain, lens/device ID, and fit residuals in `calibration_lut.json`.
- **Rationale**: Under the thin-lens equation `1/f = 1/d_o + 1/d_i`, object vergence `1/d` is approximately affine in lens displacement (`lensPosition`). Fitting in `1/d` space linearizes near-field vs. far-field scaling and prevents far-depth outliers from dominating least-squares error.
- **Alternative**: Direct polynomial fit `d(u)`. Rejected because `d` diverges hyperbolically as `u` approaches infinity focus.

### 6. On-Device Memory Hygiene and Streaming Buffer Lifecycle
- **Decision**: Wrap focal-stack loading and Metal/Accelerate execution in a dedicated `autoreleasepool` and an explicit `DfFScratchContext` that:
  1. Converts incoming frames directly to luminance (`Y`) half-float/float textures at working resolution and drops full-resolution RGB `CVPixelBuffer`s (retaining only the single reference RGB frame).
  2. Uses `float16` (`MTLPixelFormatR16Float`) textures/buffers for the 3D cost volume.
  3. Explicitly nils all `MTLTexture`/`MTLBuffer`/`CVPixelBuffer` references and purges temporary Metal heaps immediately after writing `dff_depth.bin` and generating the preview image.
- **Rationale**: Holding 10-15 uncompressed RGB `CVPixelBuffer`s alongside VLM weights (~1.5-2.5 GB) risks immediate iOS jetsam termination. Releasing stack buffers immediately keeps peak footprint transient and low.

## Risks / Trade-offs

- [Focus breathing varies nonlinearly near macro focus on iPhone 13 Pro] -> Mitigation: Measure magnification vs. `lensPosition` on a planar calibration target in Python; if global affine+scale leaves edge residuals, store a per-`lensPosition` scale factor `s(u)` in `calibration_lut.json` as an alignment prior.
- [LiDAR depth map has lower native resolution (`256x192`) and edge-bleeding artifacts relative to RGB] -> Mitigation: Erode LiDAR confidence masks near depth edges and use RANSAC/Huber regression in `1/d` space during calibration and evaluation so boundary bleed does not skew `calibration_lut.json` or `AbsRel`/`RMSE`.
- [Textureless surfaces (white walls, sky) produce flat focus curves and noisy `lensPosition` peaks] -> Mitigation: Edge-aware cost-volume filtering propagates confident focus cues into low-texture regions, and focus-peak confidence flags weak regions for downstream stages without fabricating false high confidence.
- [On-device latency exceeds 500 ms if registration or guided filtering runs on CPU] -> Mitigation: Downsample to working resolution via `vImage`/Metal, execute focus measure + guided filter + quadratic WTA entirely in Metal compute shaders on GPU, and benchmark wall-clock time on physical iPhone 13 Pro hardware.
- [Scene Bundle v1 exact field names in `01-capture-hardware-spike` may evolve during hardware spike] -> Mitigation: Keep a thin bundle-loader adapter in both Python and Swift matching `schema_version: "1.0"` so path/header adjustments stay localized.
