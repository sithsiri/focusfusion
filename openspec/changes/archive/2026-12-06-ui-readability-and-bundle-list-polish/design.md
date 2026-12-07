# Design

## Context

See `proposal.md` (`Why`) for motivation. All seven affected SwiftUI views target iOS 17.0 (`IPHONEOS_DEPLOYMENT_TARGET = 17.0` in `FocusFusionCapture.xcodeproj/project.pbxproj`) and sit strictly in the presentation layer under `FocusFusionCapture/FocusFusionCapture/Views/`. Existing specs (`classical-dff`, `multimodal-capture`, `ondevice-vlm-vqa`, `spatial-vqa-benchmark`) and unit tests (`DffPipelineTests`, `FocusFusionCaptureTests`, `OnDeviceVLMTests`) do not assert layout structure or SF Symbol names, except that `depth-map-opacity-overlays` requires `DepthComparisonView` Overlay mode to start with both depth layers at `0%` opacity and preserves accessibility identifiers `"dff-opacity"` and `"lidar-opacity"`.

## Goals / Non-Goals

**Goals:**
- Eliminate horizontal text squeezing, mid-word badge wrapping (`"Df\nF"`), and truncated scene IDs in `BundleListView` and `ContentView`.
- Replace ambiguous `.iconOnly` controls and overloaded SF Symbols (`"scope"`) with clear, consistent labels and icons across all views.
- Increase minimum readable font sizes on primary metadata/controls (`.caption` / `.footnote` instead of `.caption2`) and restore hidden/truncated picker labels.
- Keep all edits localized to view files with zero changes to ViewModels, coordinators, Metal shaders, AVFoundation pipelines, or bundle file formats.

**Non-Goals:**
- Visual redesign of camera preview layout, theme overhaul, or adding new screens/workflows.
- Changing any functional behavior, default values governed by specs (e.g., `0%` initial overlay opacities), or ViewModel/store APIs.
- Adding UI test targets or refactoring shared view-model logic.

## Decisions

### 1. Two-Tier `BundleListView` Row + Overflow `Menu`
- **Choice**: Refactor `bundleRow` (`BundleListView.swift`) into a `VStack(alignment: .leading, spacing: 8)`:
  1. **Header + Badges + Metrics** across the full row width (checkbox on the leading edge only when `isSelectingForBatch` is active).
  2. **Action Row** below with three compact labeled buttons (`Depth`, `Refocus`, `VQA`) and a trailing `Menu` (`ellipsis.circle`) containing `Rerun DfF`, `Edit SoM Markers`, and `Share Bundle`.
- **Rationale**: Moving 5 bordered `.iconOnly` buttons out of the horizontal metadata `HStack` gives `bundle.id` and metrics ~220pt back on iPhone, immediately fixing truncation and `"Df\nF"` wrapping while making every action legible and exposing `"Edit SoM Markers"` without a hidden long press.
- **Alternative considered**: Wrapping buttons onto a second `HStack` while keeping `.iconOnly` style. Rejected because icon-only buttons remain ambiguous (`camera.macro`, `arrow.clockwise`, `scope`).

### 2. Badge Wrapping & Compact Capture Mode Display
- **Choice**: Apply `.lineLimit(1)` and `.fixedSize(horizontal: true, vertical: false)` inside `badgeView`, wrap the badge row using a lightweight local `FlowLayout` (`Layout` protocol, available iOS 16+) or compact wrapped rows, and add a UI-only display helper on `CaptureMode` (or inside `BundleListView`/`FocusCalibrationView`) mapping `"single_session"` -> `"1-session"` and `"sequential_handoff"` -> `"2-session"`.
- **Rationale**: Prevents any badge pill from splitting mid-word regardless of Dynamic Type size, and avoids changing `CaptureMode.rawValue` (which is serialized in `metadata.json`).
- **Alternative considered**: Changing `CaptureMode` raw values. Rejected because `metadata.json` schema v1.0 depends on `"single_session"` and `"sequential_handoff"`.

### 3. Consistent App-Wide Icon Mapping
- **Choice**: Standardize SF Symbols across all views:
  - **Calibrate**: `"slider.horizontal.3"` (or `"tuningfork"`) in `ContentView` and `BundleListView` toolbar.
  - **SoM Markers**: `"scope"` (retaining the target/reticle metaphor solely for spatial point markers) in `BundleListView` menu and `SoMAnnotationView`.
  - **VLM VQA**: `"sparkles"` consistently in `BundleListView` and `DepthComparisonView` (`"Run VQA"`).
  - **Diagnostics (`ContentView`)**: Labeled capsule/pill (`Label("Diag", systemImage: "stethoscope")` or `"waveform.path.ecg"`) instead of a bare `"terminal"` circle.
  - **Export VQA Log (`VQAEvaluationView`)**: `Label("Export", systemImage: "square.and.arrow.up")` (or `"Export Log"`).
- **Rationale**: Eliminates the collision where `"scope"` meant both Calibration and VQA/SoM on the same screen.

### 4. Preserving Spec Constraints on Overlay & Gesture Interactions
- **Choice**:
  - In `DepthComparisonView`, keep `dffOpacity = 0.0` and `lidarOpacity = 0.0` per `depth-map-opacity-overlays`, and add a short secondary caption beneath the overlay image (`"Adjust sliders below to overlay DfF or LiDAR depth."`).
  - In `FocusRenderingView`, add a concise `"Tap photo to focus on a region"` caption when depth is loaded, and upgrade slider headers to `HStack` rows showing right-aligned `.monospacedDigit()` values (including `blurStrength`).
  - In `SoMAnnotationView`, replace the `Color.clear` + `DragGesture(minimumDistance: 0)` overlay with `.onTapGesture { location in ... }` attached directly to `Image(uiImage: preview)` alongside `.imageActions(for: preview)`.
- **Rationale**: Direct `.onTapGesture` on the sized `Image` simplifies coordinate normalization (`location.x / imageSize.width`, `location.y / imageSize.height`) and stops the `Color.clear` overlay from intercepting long-press `.contextMenu` gestures.
- **Alternative considered**: Raising initial `dffOpacity` to `0.5` in `DepthComparisonView`. Rejected because it violates the `depth-map-opacity-overlays` spec scenario requiring `0%` initial opacity.

### 5. Control Labels & Typography Uplift
- **Choice**:
  - `ContentView`: Wrap `"Last: \(lastSceneId)"` above its 3 action buttons (`VStack` instead of squeezed single `HStack`), and label the bottom-right `controlsPanel` button `"Depth"` / `"Compare"` with optional compact metric subtext so its purpose is obvious.
  - `FocusCalibrationView`: Shorten the `"Distance Band"` segmented control titles to `band.rawValue` (`"Near"`, `"Mid"`, `"Far"`) since `distanceHint` and `diopterHint` are already shown immediately below; allow `"Usable Range"` to display cleanly in a multi-line or stacked row if needed.
  - `VQAEvaluationView`: Replace bare `Picker("Model", ...)` and `Picker("Single Condition", ...)` inside `VStack` with `LabeledContent("Model") { Picker(...) }` (and `"Condition"`), and bump key run-card metadata from `.caption2` to `.caption`.

## Risks / Trade-offs

- **Risk**: `BundleListView` rows become slightly taller (~2 lines + action bar instead of 1 cramped line), showing ~1–2 fewer rows per screen. → **Mitigation**: Keep spacing compact (`padding(.vertical, 4)`, `.controlSize(.small)` action pills) so 4–5 readable bundles still fit cleanly on iPhone.
- **Risk**: Changing `SoMAnnotationView` from `DragGesture(minimumDistance: 0)` to `.onTapGesture` could affect slight finger-drift taps. → **Mitigation**: Standard SwiftUI `.onTapGesture(coordinateSpace: .local)` handles small tap jitter natively while cleanly yielding long-presses to `.contextMenu`; verify both marker placement and context-menu share/copy on-device or in Xcode build/preview.
- **Risk**: Removing the `"Refresh"` toolbar button in `BundleListView` if a user doesn't discover pull-to-refresh. → **Mitigation**: Keep `onRefresh()` triggered on `.refreshable` and optionally inside the toolbar `•••` menu or on sheet `.onAppear` (it already refreshes on sheet open from `ContentView`).
