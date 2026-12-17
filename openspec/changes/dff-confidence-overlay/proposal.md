# Proposal

## Why

`MetalDffPipeline` already computes a per-pixel `[0, 1]` focus-peak `confidenceMap` in `wtaQuadraticPeak` (`DffShaders.metal`) and reads it back to CPU in `encodeAndRunDownstreamStages` solely to compute `median_confidence` before discarding the array. Because `DepthComparisonView` renders `dff_depth.bin` opaquely across all pixels, low-texture or out-of-range regions where DfF has weak focus evidence cannot be visually separated from confident surfaces in the reference RGB overlay.

## What Changes

- Persist the working-resolution per-pixel focus confidence map (`workingWidth x workingHeight`, row-major little-endian `Float32`) as `dff_confidence.bin` alongside `dff_depth.bin` during DfF runs, without modifying `metadata.json` or raw capture inputs.
- Load `dff_confidence.bin` optionally in `DepthMetricsAndPreview.buildPreviewPackage` when present (falling back cleanly to existing behavior for legacy bundles or synthetic test packages that lack it).
- Extend `DepthComparisonView`'s **Overlay** mode with a confidence-masked DfF overlay layer that renders below-threshold DfF pixels transparently (`alpha = 0`) so the underlying reference RGB remains unobstructed, controlled by a minimal confidence threshold control.
- Preserve all existing `dff_depth.bin` outputs, `Side by Side` depth cards, `DepthMetricsAndPreview` public signatures and `DepthPreviewPackage` callers, and LiDAR evaluation metrics without breaking existing code or tests.

## Capabilities

### New Capabilities

- None.

### Modified Capabilities

- `classical-dff`: Persist working-resolution `dff_confidence.bin` alongside `dff_depth.bin` during DfF reconstruction/reruns, and apply confidence masking (transparent low-confidence pixels) in `DepthComparisonView`'s RGB overlay mode when `dff_confidence.bin` is available.

## Impact

- `FocusFusionCapture/FocusFusionCapture/DfF/MetalDffPipeline.swift`: Persist `confPixels` (`workingWidth x workingHeight`) to `dff_confidence.bin` alongside `dff_depth.bin`.
- `FocusFusionCapture/FocusFusionCapture/DfF/DepthMetricsAndPreview.swift`: Optional `dff_confidence.bin` loading, working-to-preview downsampling, and transparent-background Turbo overlay rendering with additive, backwards-compatible fields on `DepthPreviewPackage`.
- `FocusFusionCapture/FocusFusionCapture/Views/DepthComparisonView.swift`: Minimal confidence-threshold control in `Overlay` mode that re-renders the lightweight preview-sized DfF overlay layer cleanly over the reference RGB image.
- `FocusFusionCapture/FocusFusionCaptureTests/DffPipelineTests.swift`: Additive unit/integration tests for `dff_confidence.bin` persistence, backwards-compatible missing-file fallback, and transparent overlay masking.
