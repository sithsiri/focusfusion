# Proposal

## Why

The current DfF preview shows its depth map and LiDAR depth map as separate cards, which makes it harder to judge where either estimate aligns with visible scene content. Letting users reveal each depth map over the captured reference image makes the spatial relationship easier to inspect.

## What Changes

- Add a reference-image overlay view for DfF and LiDAR depth maps, with independent opacity sliders that start at 0%.
- Keep the original reference image as the fully visible base and allow either, or both, depth layers to be increased up to full opacity.
- Preserve the existing side-by-side preview, shared depth color scale, and accuracy metrics.

## Capabilities

### New Capabilities

- None.

### Modified Capabilities

- `classical-dff`: Extend the on-device depth preview with a reference-image overlay and independently adjustable DfF and LiDAR opacity.

## Impact

- `FocusFusionCapture/FocusFusionCapture/Views/DepthComparisonView.swift` and the existing depth preview image package/rendering path.
- The `classical-dff` preview behavior and its UI scenarios; no capture format or depth processing changes.
