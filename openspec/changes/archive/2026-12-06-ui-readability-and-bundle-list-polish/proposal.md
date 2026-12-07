# Proposal

## Why

The iOS app UI was assembled rapidly as individual research milestones landed, leaving several high-friction presentation issues—most noticeably in the saved Scene Bundles list (`BundleListView`), where five side-by-side icon-only buttons crush the metadata column, truncate scene IDs, and wrap tiny `"DfF"` badges mid-word (`"Df\nF"`). Across the app, reused or unlabeled icons, sub-12pt `.caption2` text, truncated segmented controls, and hidden gestures make common workflows harder to scan and operate than necessary, even though every fix is a small, localized SwiftUI layout or labeling adjustment with minimal regression risk.

## What Changes

- **De-crowd `BundleListView` rows and toolbar**:
  - Rework `bundleRow` from a single cramped horizontal `HStack` into a two-tier `VStack` so `bundle.id`, status badges, and depth/VQA metrics span the full row width without truncation.
  - Prevent mid-word badge wrapping (e.g., `"Df\nF"`) with `.lineLimit(1)` / `.fixedSize()`, and replace raw enum strings like `"single_session"` / `"sequential_handoff"` with compact display labels.
  - Replace the five `.labelStyle(.iconOnly)` row buttons with concise labeled actions (`Depth`, `Refocus`, `VQA`) plus an overflow `Menu` (`Rerun DfF`, `Edit SoM Markers`, `Share Bundle`), eliminating ambiguous icons and surfacing SoM editing without requiring a long-press context menu.
  - Tidy the five-item navigation bar using `.navigationBarTitleDisplayMode(.inline)` and `.refreshable` pull-to-refresh in place of a separate `"Refresh"` toolbar button.
- **Disambiguate icons and hidden affordances across views**:
  - Stop reusing SF Symbol `"scope"` for both **Calibrate** (`ContentView`, `BundleListView` toolbar) and **SoM / VQA** (`BundleListView` row/context menu, `DepthComparisonView`), assigning distinct, consistent icons per domain (e.g., calibration controls vs. `sparkles` for VQA and a marker/pin icon for SoM).
  - Add clear labels or descriptive icons to bare icon-only buttons (`ContentView` `"terminal"` diagnostics button, `VQAEvaluationView` toolbar log-export button).
  - Add lightweight visual hints for non-obvious interactions: tap-to-focus in `FocusRenderingView`, and a brief hint in `DepthComparisonView` explaining that Overlay layers intentionally start at 0% opacity (preserving the `depth-map-opacity-overlays` spec).
  - Ensure `SoMAnnotationView`'s image export/share action is not swallowed by the full-frame marker placement gesture overlay.
- **Improve typography, label visibility, and control sizing**:
  - Upgrade primary metadata, status readouts, and metric summaries from `.caption2` to `.caption` / `.footnote` where layout space allows (`BundleListView`, `ContentView` HUD, `VQAEvaluationView` run history cards).
  - Fix squeezed `ContentView` `"Last: <sceneId>"` action layout and clarify the bottom-right depth comparison shortcut button (`"RMSE ..."` -> clear label).
  - Shorten `FocusCalibrationView`'s `"Distance Band"` segmented picker labels to `"Near"`, `"Mid"`, and `"Far"` so segments no longer truncate on iPhone (the full distance/diopter hint already appears directly below), and give long `LabeledContent` values like `"Usable Range"` room to read cleanly.
  - Wrap `VQAEvaluationView`'s menu pickers (`"Model"` and `"Single Condition"`) in `LabeledContent` or horizontal label rows so SwiftUI displays their titles outside a `Form`/`List`.
  - Align `FocusRenderingView` slider headers with right-aligned numeric values, including displaying the current `"Blur strength"` value.

## Capabilities

### New Capabilities

- None.

### Modified Capabilities

- None. All changes are strictly SwiftUI presentation, layout, typography, icon, and label refinements; existing capture, Metal DfF, calibration, focus-rendering, SoM, VQA, and `0%` initial overlay specifications remain unchanged.

## Impact

- **UI views only** (no changes to `Capture/`, `DfF/`, `Models/`, `VLM/`, Metal shaders, or Scene Bundle schemas):
  - `FocusFusionCapture/FocusFusionCapture/Views/BundleListView.swift`
  - `FocusFusionCapture/FocusFusionCapture/Views/ContentView.swift`
  - `FocusFusionCapture/FocusFusionCapture/Views/DepthComparisonView.swift`
  - `FocusFusionCapture/FocusFusionCapture/Views/FocusCalibrationView.swift`
  - `FocusFusionCapture/FocusFusionCapture/Views/FocusRenderingView.swift`
  - `FocusFusionCapture/FocusFusionCapture/Views/SoMAnnotationView.swift`
  - `FocusFusionCapture/FocusFusionCapture/Views/VQAEvaluationView.swift`
- Minimal build/test risk: existing unit tests (`DffPipelineTests`, `FocusFusionCaptureTests`, `OnDeviceVLMTests`) and accessibility identifiers (`"dff-opacity"`, `"lidar-opacity"`) remain untouched.
