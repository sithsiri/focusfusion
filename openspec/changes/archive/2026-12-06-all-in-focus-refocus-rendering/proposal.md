# Proposal

## Why

FocusFusion already captures a registered focal stack and estimates metric depth, but it does not turn those inputs into the two practical computational photography results users expect: a frame that is sharp throughout, and a frame that can be refocused after capture. Adding these outputs to saved-scene review makes the captured focus data directly useful while keeping the original scene bundle immutable.

## What Changes

- Add an on-device focus-rendering workflow in the saved-scene viewer that consumes the focal stack and required DfF depth, with paired LiDAR available as optional supplemental depth data.
- Generate an all-in-focus image and provide an interactive synthetic-depth-of-field preview with tap-to-focus, a focus-distance slider, and controls for blur strength and depth range.
- Allow users to export the all-in-focus result and optionally save or export a refocused result, without writing derived images or modifying capture inputs in the scene bundle.
- Handle unavailable or low-confidence depth and rendering failures with a usable preview state and clear user feedback.

## Capabilities

### New Capabilities

- `focus-rendering`: On-device all-in-focus compositing and interactive, depth-guided refocus rendering for saved focal-stack scenes.

### Modified Capabilities

None.

## Impact

- Adds a rendering workflow alongside `DepthComparisonView` and saved-scene navigation in `BundleListView`.
- Uses `SceneBundleMetadata`, registered focal-stack frames, `dff_depth.bin`, and optional aligned high-confidence LiDAR depth.
- Adds image rendering and export/share integration to the iOS app. Derived output images remain outside the source scene bundle.
- Requires on-device memory and responsiveness management because the existing DfF pipeline releases focal-stack working buffers after reconstruction.
