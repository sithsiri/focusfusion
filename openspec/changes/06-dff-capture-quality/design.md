# Design

## Context

See proposal.md for the capture-quality motivation and spec delta for required behavior. The current schedule derives lens position from a generic diopter formula; Metal slice parameters and the WTA shader currently have 16-element lens-position arrays. Registration uses a 240x180 Vision image while the DfF working image is 640x480. Focus volumes use half precision, and low-confidence samples receive a fixed minimum refinement weight.

## Goals / Non-Goals

**Goals:**
- Keep requested distance sampling and lens positions consistent with the active camera's calibrated operating range.
- Carry 24 frames end-to-end through capture, registration, and Metal processing.
- Improve resistance to handheld blur, focus-score quantization, and false peaks on low-texture surfaces without changing bundle compatibility.

**Non-Goals:**
- Refit calibration coefficients or claim improved metric accuracy without new paired captures.
- Validate on a physical iPhone in this change; the device is unavailable.
- Change Scene Bundle v1 or add a new depth-export format.

## Decisions

1. **Use the active camera calibration to map target diopters to lens positions.** Invert the monotonic calibrated mapping over its valid range instead of using the generic linear formula. Clip the requested reciprocal-distance interval to calibrated coverage and log the effective range; do not extrapolate. If no compatible, invertible camera calibration is available, fail capture with a diagnostic rather than silently reverting to an uncalibrated mapping. This is safer than a universal `[0, 1]` sweep and avoids introducing another camera-specific hard-coded curve.

2. **Make 24 the default and maximum stack size, and raise all processing limits together.** Update capture scheduling and UI bounds, validate bundle frame counts, and expand the CPU-to-Metal parameter representation and shader arrays to 24 entries. Keep one shared maximum to prevent capture succeeding with a stack the reconstruction pipeline truncates.

3. **Use higher-precision focus-cost storage, not full-precision aligned images.** Keep aligned luma slices in half precision but store raw and filtered focus scores as 32-bit floats to reduce quantization around weak focus peaks. At 640x480 and 24 slices, the two focus volumes together require about 56 MiB, roughly 28 MiB more than their current half-precision allocation. Retain explicit scratch teardown and measure memory and latency on representative datasets.

4. **Use confidence-powered refinement weights and a wider edge-aware neighborhood.** Replace the fixed 0.05 confidence floor with a small numerical floor and a nonlinear confidence weight (initially `max(confidence^3, 1e-4)`). Increase the refinement neighborhood from its current radius while retaining guide-edge constraints, so textureless pixels borrow evidence from reliable regions without dominating it. Tune the radius against existing captures and synthetic edge cases rather than increasing it without bounds.

5. **Lock sweep exposure to a motion-aware duration while preserving exposure as far as camera limits allow.** Clamp the settled duration to 1/60 second or the camera's fastest supported duration, whichever is longer, and adjust ISO to preserve approximate exposure subject to format limits. Keep exposure fixed across frames and persist actual per-frame values as today. A pure helper for the duration/ISO calculation enables deterministic tests without hardware.

6. **Register with working-resolution evidence.** Run the existing affine registration against the 640x480 working luma rather than relying only on 240x180 input. Retain current transform validation and breathing-scale fallback. This favors alignment precision over registration speed; measure registration latency and only introduce a coarse-to-fine optimization if the full-resolution pass misses the existing end-to-end budget.

## Risks / Trade-offs

- [Risk] A calibration LUT may not match the active lens or may not be invertible over a requested range → Validate lens identity and monotonic coverage before scheduling; surface a diagnostic instead of extrapolating.
- [Risk] 24 slices and 32-bit focus volumes increase memory and compute time → Keep aligned images half precision, release scratch textures deterministically, and profile representative 24-frame bundles before device acceptance.
- [Risk] A 1/60-second cap can increase noise or still be too slow in low light → Clamp ISO to hardware limits, record actual exposure, and report when the cap cannot be met; device evaluation remains required.
- [Risk] Full-resolution Vision registration may exceed the current latency target → Measure it using existing fixtures and retain transform fallbacks; optimize coarse-to-fine only if measured latency requires it.
- [Risk] New defaults alter capture time and may affect older hardware → Keep the frame-count control bounded, test the 10-frame minimum path, and defer final performance acceptance to a connected-device run.

## Migration Plan

No bundle migration is required. Existing Scene Bundle v1 captures remain readable and keep their recorded lens positions and exposure metadata. Implement and validate the changes on existing captures and synthetic/unit tests; once an iPhone is available, collect fresh paired captures, assess depth metrics, then decide separately whether to refit and ship `calibration_lut.json`. Rollback consists of restoring the prior schedule, exposure policy, registration resolution, and focus-volume format; no persisted data needs conversion.
