# Design

## Context

See `proposal.md` for motivation. Currently:
- `MetalDffPipeline.encodeAndRunDownstreamStages` (`FocusFusionCapture/FocusFusionCapture/DfF/MetalDffPipeline.swift`) already copies `confMapTex` (`r32Float`, `workingWidth x workingHeight`) into CPU `[Float]` (`confPixels`), samples `medianConf`, and discards the array.
- `DffRunMetadata` (`DffRunMetadataStore.swift`) already records `workingWidth` and `workingHeight` (`working_width`, `working_height`) in `dff_run_metadata.json`.
- `DepthMetricsAndPreview.buildPreviewPackage` (`DepthMetricsAndPreview.swift`) builds `DepthPreviewPackage` for `DepthComparisonView`, rendering `dffColorImage` with `confidence: nil` and opaque black `(0, 0, 0, 255)` for any masked/invalid pixels in `renderTurboImage`.
- `DepthComparisonView` (`DepthComparisonView.swift`) composites `reference`, `dffColorImage`, and `lidarColorImage` in a `ZStack` in `Overlay` mode.

## Goals / Non-Goals

**Goals:**
- Reuse the already-read-back `confPixels` buffer in `MetalDffPipeline` to persist `dff_confidence.bin` at working resolution with zero extra GPU readbacks or memory retention.
- Render a clean transparent-background Turbo overlay in `DepthComparisonView`'s `Overlay` mode so low-confidence DfF regions reveal the reference RGB instead of opaque color or black.
- Keep all existing public structs, method signatures, `dff_depth.bin` outputs, `Side by Side` previews, and legacy bundles without `dff_confidence.bin` working with zero breaking changes.

**Non-Goals:**
- Upsampling or storing `dff_confidence.bin` at full RGB output resolution.
- Modifying `metadata.json`, `dff_run_metadata.json` schema, raw capture inputs, `FocusCalibrationFitter`, or VQA/SoM pipelines.
- Adding a separate Confidence tab or confidence-stratified metrics breakdown in this change.

## Decisions

1. **Persist `dff_confidence.bin` at working resolution (`workingWidth x workingHeight`) as `Float32` when writing `dff_depth.bin`**:
   - *Choice*: In `MetalDffPipeline.encodeAndRunDownstreamStages`, immediately after `confPixels` is populated from `confMapTex`, write `confPixels` atomically to `dff_confidence.bin` in `destinationURL.deletingLastPathComponent()` whenever `destinationURL.lastPathComponent == "dff_depth.bin"`, reusing `DffDepthBinary.write(depthMeters:width:height:to:)` (same row-major little-endian IEEE-754 `Float32` format).
   - *Rationale*: Zero new binary codec, zero signature changes to `processSceneBundle` or `reconstructFrom*Frames`, skips temporary candidate preview paths like `candidate_preview_<UUID>.bin` in `FocusCalibrationView`, and adds ~300 KB per bundle at `320x240` using dimensions already stored in `dff_run_metadata.json`.
   - *Alternatives considered*: Writing at `outputWidth x outputHeight` (~11 MB at 1920x1440, requires GPU upsample pass) or `UInt8` quantization (would need a second binary helper). Working-resolution `Float32` is smallest-diff and lossless relative to `confMapTex`.

2. **Optional, non-throwing confidence loading in `DepthMetricsAndPreview.buildPreviewPackage`**:
   - *Choice*: Introduce a small `DffConfidenceOverlayData: Sendable` struct (`width`, `height`, `depths: [Float]`, `confidences: [Float]`) stored as an optional `dffConfidenceOverlay: DffConfidenceOverlayData? = nil` property on `DepthPreviewPackage`. In `buildPreviewPackage`, if `dff_confidence.bin` exists in `bundleURL` and `(workingWidth, workingHeight)` is known (from `reconstructionResult` or `resolvedRunMetadata`) with matching byte size (`workingWidth * workingHeight * 4`), read and nearest-downsample it to `(pw, ph)` alongside `dffPreview`.
   - *Rationale*: Existing callers of `DepthPreviewPackage.init(...)` (e.g., `FocusFusionCaptureTests`, `FocusCalibrationView`) keep compiling unchanged thanks to the defaulted `= nil` parameter, and legacy bundles without `dff_confidence.bin` or `dff_run_metadata.json` degrade gracefully.
   - *Note on `CameraSessionCoordinator.runSingleSceneDfFAndBuildPreview`*: Forward `dffConfidenceOverlay: previewBase.dffConfidenceOverlay` when wrapping `previewBase` with `runMeta`.

3. **Transparent alpha masking (`alpha = 0`) in a dedicated overlay renderer**:
   - *Choice*: Add `DepthMetricsAndPreview.renderConfidenceMaskedTurboOverlay(depth:confidence:width:height:vmin:vmax:minConfidence:) -> UIImage` that leaves `renderTurboImage(...)` untouched for `Side by Side` and existing unit tests, but writes `(0, 0, 0, 0)` (premultiplied transparent) whenever `confidence < minConfidence` or depth is invalid.
   - *Rationale*: `renderTurboImage` paints invalid pixels opaque black `(0, 0, 0, 255)`, which darkens the RGB base in `Overlay` mode. Writing `(0, 0, 0, 0)` keeps the reference RGB untouched wherever DfF lacks focus confidence.

4. **Minimal threshold control in `DepthComparisonView` `Overlay` mode**:
   - *Choice*: When `package.dffConfidenceOverlay != nil`, show a `Min DfF confidence` slider (`0.0...0.80`, step `0.05`, default `0.30`) below `DfF opacity` in `Overlay` mode, displaying the threshold and percentage of kept pixels (e.g., `0.30 · 74%`). Computing the `320x240` `UIImage` from the preview arrays takes ~1 ms and avoids storing a separate full-res buffer.
   - *Rationale*: `0.30` cleanly masks noise-floor regions and boundary-clamped peaks (`boundaryConfidenceScale = 0.25`), while sliding to `0.00` gives an instant A/B comparison with the unmasked overlay.

## Risks / Trade-offs

- [Legacy bundles or test fixtures lack `dff_confidence.bin` or `dff_run_metadata.json`] → `buildPreviewPackage` checks file existence, metadata availability, and exact byte count before reading, falling back to `dffConfidenceOverlay = nil` without failing.
- [`DepthPreviewPackage` call-site breakage] → New `dffConfidenceOverlay` parameter defaults to `nil`; existing initializers continue to compile and behave identically.
- [Re-rendering overlay image on slider drag] → Rendering operates only on the downsampled preview grid (`~320x240`, 76.8k pixels), keeping main-thread updates lightweight and responsive.
