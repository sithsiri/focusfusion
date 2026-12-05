# Tasks

## 1. Calibrated Focal Sweep

- [x] 1.1 Replace the generic diopter-to-lens formula with calibrated reciprocal-distance mapping, validate camera/LUT compatibility, and clamp to calibrated coverage; add tests for monotonic sampling, range limits, and unavailable calibration.
- [x] 1.2 Set the default and maximum stack size to 24 while preserving the 10-frame minimum, update capture controls and bundle validation, and verify 10-, 12-, and 24-frame schedules with `FocusFusionCaptureTests`.

## 2. Motion-Limited Exposure

- [x] 2.1 Add a testable duration/ISO policy that caps exposure at 1/60 second when supported, otherwise selects the fastest supported duration; integrate it with locked sweep exposure and verify ISO bounds and recorded per-frame metadata with unit tests.

## 3. Focus-Volume Capacity and Confidence

- [x] 3.1 Expand CPU/Metal slice parameters and shader capacity to 24 frames, store raw and filtered focus scores as 32-bit floats, and verify Metal shader compilation plus 24-slice processing with the DfF pipeline tests.
- [x] 3.2 Replace the fixed confidence floor with confidence-powered weights and a wider edge-aware refinement neighborhood; add synthetic flat-region and depth-edge tests showing low-texture noise does not create confident boundary depths.

## 4. Registration and Integration

- [x] 4.1 Run registration using 640x480 working-resolution evidence while retaining transform validation and fallbacks; verify alignment against existing captured fixtures and measure registration and full-pipeline latency.
- [x] 4.2 Run `xcodebuild test -project FocusFusionCapture/FocusFusionCapture.xcodeproj -scheme FocusFusionCapture` and the relevant Python reference comparisons on existing bundles; confirm Scene Bundle v1 compatibility and record that physical-device acceptance remains pending.

## Workflow follow-up

- After the user reconnects an iPhone, capture paired scenes across the new sweep range and compare DfF depth with LiDAR before deciding whether to refit `calibration_lut.json`.
