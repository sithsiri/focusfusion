# Tasks

## 1. Overlay Presentation

- [x] 1.1 Add an overlay presentation in `DepthComparisonView` that composites the reference RGB image beneath aligned DfF and LiDAR colorized images; verify the three layers share the same displayed frame and clipping.
- [x] 1.2 Add independent 0–100% DfF and LiDAR opacity sliders initialized to 0%; verify moving either slider changes only its corresponding layer and both layers can be visible together.
- [x] 1.3 Keep the side-by-side depth cards, shared color scale, and metrics available alongside the overlay; verify switching presentation does not alter the displayed metrics.

## 2. Preview Verification

- [x] 2.1 Run the iOS app on a paired DfF/LiDAR scene and verify the overlay opens with the reference RGB visible, both depth layers at 0%, and each slider can independently reveal its layer from 0% to 100%.
