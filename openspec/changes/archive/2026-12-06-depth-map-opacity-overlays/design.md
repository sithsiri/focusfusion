# Design

## Context

`DepthComparisonView` currently presents the colorized DfF and LiDAR images in separate cards, while `DepthPreviewPackage` also provides the reference RGB image. The depth previews already share a metric range and colorization, so the overlay can be composed for display without changing reconstruction, bundle data, or metrics. See proposal.md for motivation and `specs/classical-dff/spec.md` for the required behavior.

## Goals / Non-Goals

**Goals:**

- Let users inspect DfF and LiDAR depth together over the reference RGB image.
- Keep both layers independently adjustable and default them to 0% opacity.
- Keep the existing side-by-side depth cards and comparison metrics available.

**Non-Goals:**

- Changing depth values, colormapping, calibration, or evaluation metrics.
- Persisting opacity settings between preview sessions.
- Changing capture bundles or adding exported composited images.

## Decisions

- Add an overlay presentation in `DepthComparisonView` using the reference image as the bottom layer, then the colorized DfF and LiDAR images in the same aligned image frame. Apply each slider's normalized value as that layer's SwiftUI opacity. This uses the existing preview assets and avoids modifying depth processing.
- Use two labeled 0–100% sliders with separate state initialized to zero, so users can reveal one map or compare both at once. Keep the current side-by-side cards as a separate presentation for direct color-map comparison.
- Keep the shared color scale and current metrics outside the opacity composition so adjusting visual opacity cannot affect reported values.

## Risks / Trade-offs

- [Preview images have different dimensions or aspect ratios] → Size the three image layers to the same fitted frame and clip the composite once, preserving alignment with the existing previews.
- [A 0% overlay view looks identical to the reference] → Label the controls and retain the side-by-side presentation so the selected inspection mode remains clear.

## Migration Plan

No data migration is needed. Existing `DepthPreviewPackage` content can supply the base and overlay images; rollback consists of removing the overlay presentation and opacity controls.
