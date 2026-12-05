# Proposal

## Why

Recent iPhone 13 Pro captures show that the current theoretical diopter-to-lens mapping spends most frames in the macro range, while sparse sampling, long exposure, low-texture noise, and low-resolution registration destabilize room-scale depth estimates. This change improves the capture and reconstruction signal before further device evaluation.

## What Changes

- Constrain and distribute focal sweeps over the camera's calibrated usable lens-position range, with a higher frame-count ceiling (up to 24) and matching processing capacity.
- Prevent long sweep exposures from exceeding 1/60 s when the active camera supports that duration, compensating with ISO within device limits.
- Reduce false depth peaks in weak-texture regions through confidence-aware weighting and a more precise focus-cost representation.
- Improve registration accuracy at the working image resolution while retaining bounded processing and memory use.
- Keep camera-specific recalibration and physical-device validation as follow-up work; no device is currently available for testing.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `classical-dff`: Define calibrated sweep coverage and density, exposure constraints, and robust registration and confidence handling for metric DfF output.

## Impact

Affected areas are `DiopterSchedule` and capture controls in `CameraSessionCoordinator`, registration settings in `FocalStackRegistration`, focus-volume allocation and confidence refinement in `MetalDffPipeline`/`DffShaders.metal`, and associated Swift tests. The Scene Bundle format should remain compatible; existing calibration data remains an input, not a newly fitted calibration. Device-specific validation is deferred until an iPhone is available.
