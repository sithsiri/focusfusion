# Tasks

## 1. Bundle List Layout & Action Clarity

- [x] 1.1 Refactor `bundleRow` in `FocusFusionCapture/FocusFusionCapture/Views/BundleListView.swift` into a two-tier `VStack(alignment: .leading)` with full-width header/metadata/metrics on top and a dedicated action row below; verify `bundle.id` displays without truncation and no `"Df\nF"` wrapping occurs at iPhone width.
- [x] 1.2 Add `.lineLimit(1)` and `.fixedSize(horizontal: true, vertical: false)` to `badgeView`, wrap status badges cleanly (using a compact `FlowLayout` or wrapped rows), and map `CaptureMode` (`single_session` / `sequential_handoff`) to compact display labels (`1-session` / `2-session`) without altering `CaptureMode.rawValue`; verify `metadata.json` serialization stays unchanged and badges never split mid-word.
- [x] 1.3 Replace the five `.iconOnly` row buttons in `BundleListView` with labeled `Depth`, `Refocus`, and `VQA` buttons plus an overflow `Menu` (`Rerun DfF`, `Edit SoM Markers`, `Share Bundle`), and bump row metadata/metric fonts from `.caption2` to `.caption`; verify every row action is reachable and labeled on tap.
- [x] 1.4 Simplify `BundleListView`'s navigation toolbar with `.navigationBarTitleDisplayMode(.inline)` and `.refreshable` pull-to-refresh (moving `"Refresh"` out of the crowded top bar and keeping `"Select"`, `"Rerun All"`, `"Calibrate"`, and `"Done"` uncluttered); verify toolbar items do not clip or truncate on iPhone width.

## 2. Cross-View Icon Consistency & Gesture Affordances

- [x] 2.1 Standardize SF Symbols across `ContentView.swift`, `BundleListView.swift`, `DepthComparisonView.swift`, and `SoMAnnotationView.swift`: use `"slider.horizontal.3"` (or `"tuningfork"`) for Calibrate, `"sparkles"` consistently for VQA, and reserve `"scope"` solely for SoM marker annotation; verify no two distinct features share `"scope"` on the same screen.
- [x] 2.2 Label bare icon-only utility buttons in `ContentView.swift` (`"Diag"` pill replacing the bare `"terminal"` circle) and `VQAEvaluationView.swift` (`Label("Export", systemImage: "square.and.arrow.up")` for the run-log export button); verify both controls communicate their action without tapping.
- [x] 2.3 Add a brief `"Tap photo to focus on a region"` hint in `FocusRenderingView.swift`, add a brief `"Adjust sliders below to overlay DfF or LiDAR depth."` hint beneath the overlay image in `DepthComparisonView.swift` (keeping `dffOpacity = 0.0` and `lidarOpacity = 0.0` and preserving `"dff-opacity"` / `"lidar-opacity"` accessibility identifiers), and replace `SoMAnnotationView.swift`'s `Color.clear` `DragGesture` overlay with `.onTapGesture { location in ... }` directly on the `Image` so `.imageActions` long-press context menus are reachable; verify tap-to-place markers and long-press image actions both work in `SoMAnnotationView`.

## 3. Typography, Picker Labels & HUD Readability

- [x] 3.1 Reorganize `ContentView.swift`'s `"Last: <sceneId>"` HUD row so the scene ID sits cleanly above or separate from `Rerun DfF`, `VQA`, and `Export`, label the bottom-right depth shortcut button (`"Depth"` / `"Compare"` plus optional compact metric), and bump key HUD status/metric text from `.caption2` to `.caption`; verify button labels do not wrap or truncate the scene ID.
- [x] 3.2 Shorten `FocusCalibrationView.swift`'s `"Distance Band"` segmented picker labels to `band.rawValue` (`"Near"`, `"Mid"`, `"Far"`), and improve `"Usable Range"` row wrapping and bundle-row font readability (`.caption`); verify segmented controls do not truncate on iPhone width.
- [x] 3.3 Wrap `VQAEvaluationView.swift`'s `"Model"` and `"Single Condition"` menu pickers in `LabeledContent` (or labeled horizontal rows) so SwiftUI renders their field titles, and upgrade key run-card lines from `.caption2` to `.caption`; verify both dropdowns clearly show their labels.
- [x] 3.4 Align `FocusRenderingView.swift`'s slider headers (`Focus`, `Focus range`, `Blur strength`) into `HStack` rows with `.font(.subheadline)` labels and right-aligned `.monospacedDigit()` numeric readouts (including `blurStrength`); verify all three sliders display live values cleanly.

## 4. Verification

- [x] 4.1 Run `xcodebuild build -project FocusFusionCapture/FocusFusionCapture.xcodeproj -scheme FocusFusionCapture -destination 'generic/platform=iOS Simulator'` (and `xcodebuild test` for `FocusFusionCaptureTests` if simulator is available) and verify zero build errors or test regressions.
- [x] 4.2 Run `openspec validate "ui-readability-and-bundle-list-polish"` and verify the change passes OpenSpec validation cleanly.
