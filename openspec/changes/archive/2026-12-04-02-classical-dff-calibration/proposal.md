# Proposal

## Why

Change `01-capture-hardware-spike` exports Scene Bundle v1 focal stacks (`rgb_frames/`, `metadata.json`) paired with coarse LiDAR depth (`lidar_depth.bin`, `lidar_confidence.bin`), but raw focal stacks do not yield a dense metric depth map. Before building learned or VLM-assisted fusion stages, FocusFusion needs a deterministic Classical Depth-from-Focus (DfF) and metric calibration pipeline that compensates for handheld tremor and focus breathing, calibrates continuous `lensPosition` into meters without requiring LiDAR at inference time, validates accuracy in Python, and runs on-device on iPhone 13 Pro within `< 250-500 ms` while freeing focal-stack memory for downstream VLM stages.

## What Changes

- Build a Python offline prototype consuming Scene Bundle v1 (`metadata.json`, `rgb_frames/`, `lidar_depth.bin`, `lidar_confidence.bin`) to iterate on focal-stack registration, 3D focus cost-volume filtering, sub-frame peak interpolation, and `lensPosition -> meters` calibration.
- Fit a robust reciprocal-distance (`1/d`) metric calibration curve from paired high-confidence LiDAR depth samples and persist it as `calibration_lut.json`.
- Port the Classical DfF pipeline and calibration lookup to iOS using Swift, Metal compute shaders, and Accelerate (`vImage`/`vDSP`) to produce `dff_depth.bin` (float32 meters aligned to the reference RGB frame) within `< 250-500 ms`.
- Add an on-device side-by-side DfF vs. LiDAR depth preview and live `AbsRel` / `RMSE` readout against high-confidence LiDAR pixels.
- Enforce immediate deallocation of all focal-stack image buffers, Metal textures, and cost-volume buffers once `dff_depth.bin` is produced to preserve 6 GB iPhone 13 Pro RAM for later VLM inference.

## Capabilities

### New Capabilities
- `classical-dff`: Focal-stack registration (handheld tremor + focus breathing), 3D focus cost volume with edge-aware filtering, sub-frame quadratic peak estimation, `lensPosition -> meters` metric calibration (`calibration_lut.json`), on-device Swift/Metal reconstruction exporting `dff_depth.bin`, side-by-side LiDAR comparison UI with `AbsRel`/`RMSE`, and immediate post-DfF buffer reclamation.

### Modified Capabilities

## Impact

- **Upstream dependency**: Consumes Scene Bundle v1 (`metadata.json`, `rgb_frames/`, `lidar_depth.bin`, `lidar_confidence.bin`, camera intrinsics) exported by `01-capture-hardware-spike`.
- **New artifacts/outputs**: Produces `calibration_lut.json` and per-capture `dff_depth.bin` (float32 meters aligned to the reference RGB frame).
- **Codebase**: Adds a Python DfF prototyping/evaluation package and new Swift/Metal/Accelerate reconstruction, calibration, and preview UI modules in the iOS app.
- **Runtime constraints**: Must complete on-device within `250-500 ms` on iPhone 13 Pro (A15 Bionic) and release all intermediate focal-stack allocations immediately after DfF completes.
