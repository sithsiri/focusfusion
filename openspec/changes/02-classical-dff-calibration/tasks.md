# Tasks

## 1. Python Classical DfF Prototype & Scene Bundle Loader

- [ ] 1.1 Implement a Scene Bundle v1 Python loader (`metadata.json`, `rgb_frames/`, `rgb_reference.png`, `lidar_depth.bin`, `lidar_confidence.bin`, camera intrinsics) and verify it parses captured bundles with unit tests asserting frame counts, `lens_position` sorting, and array shapes/dtypes.
- [ ] 1.2 Implement focal-stack frame registration relative to the reference frame (compensating for translation, rotation, and focus-breathing scale) with fallback handling for low-texture frames; verify via residual warp error and visual overlay GIF/image on real handheld bundles.
- [ ] 1.3 Implement 3D focus cost-volume construction (Modified Laplacian and configurable Tenengrad), edge-aware slice filtering (guided / joint bilateral filter), and Winner-Take-All + 3-point quadratic sub-frame peak interpolation producing continuous `lensPosition` and peak-confidence maps; verify smooth, edge-preserving continuous `lensPosition` maps on synthetic and real stacks.

## 2. Metric Calibration (`lensPosition -> meters`) & Evaluation

- [ ] 2.1 Implement paired high-confidence LiDAR sampling (eroding LiDAR edges, filtering by `lidar_confidence`, valid range `0.25m-5.0m`, and DfF peak confidence) and fit a robust `1/d` calibration curve (RANSAC/Huber affine and optional quadratic comparison) to export `calibration_lut.json`; verify fit residuals (`R^2`, `RMSE` in diopters/meters) on held-out captures.
- [ ] 2.2 Implement standalone metric DfF inference reading `calibration_lut.json` (without reading `lidar_depth.bin` at inference) to write `dff_depth.bin` (float32 meters aligned to reference RGB) and compute `AbsRel` and `RMSE` against high-confidence LiDAR; verify CLI evaluation report and side-by-side diagnostic plots on captured Scene Bundle v1 test scenes.

## 3. On-Device Swift / Metal / Accelerate Implementation

- [ ] 3.1 Implement `calibration_lut.json` Swift decoder and `dff_depth.bin` float32 binary writer/validator; verify unit tests match Python `calibration_lut.json` evaluation within `1e-4` meters.
- [ ] 3.2 Implement on-device focal-stack registration (Accelerate `vImage` downsampling + Metal/Vision affine+scale registration with focus-breathing scale prior) and verify alignment parity against the Python prototype on a shared Scene Bundle v1 fixture.
- [ ] 3.3 Implement Metal compute shaders for luminance Modified Laplacian / Tenengrad focus volume (`R16Float`), edge-aware guided/joint-bilateral cost-volume filtering, and WTA + quadratic peak interpolation + `calibration_lut.json` depth mapping; verify `dff_depth.bin` parity against the Python reference and benchmark end-to-end latency on iPhone 13 Pro (`< 250-500 ms`).

## 4. On-Device Preview UI, Live Metrics & Memory Hygiene

- [ ] 4.1 Implement on-device `AbsRel` and `RMSE` calculation over valid high-confidence LiDAR pixels and build the side-by-side colorized DfF vs. LiDAR depth preview UI with shared metric colorbar and live metric readout; verify visually and with unit tests on sample captures.
- [ ] 4.2 Enforce immediate release of all focal-stack `CVPixelBuffer`s, aligned frame textures, and 3D cost-volume Metal allocations upon `dff_depth.bin` completion (scoped `autoreleasepool` and explicit context teardown); verify via Xcode Instruments (Allocations / VM Tracker) on iPhone 13 Pro that resident memory returns near pre-stack baseline with zero retained stack buffers.
