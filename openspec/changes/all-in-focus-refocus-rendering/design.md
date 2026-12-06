# Design

## Context

Scene Bundle v1 stores a reference RGB image, PNG focal-stack frames, and paired LiDAR data. Classical DfF reconstructs metric `dff_depth.bin` aligned to the RGB frame, but releases its temporary frame and focus-volume buffers after reconstruction. `DepthPreviewPackage` loads only display-sized depth and color previews, so focus rendering must load the scene frames and full-resolution DfF data separately. The existing registration code estimates reference-to-source warps but does not persist them. Image previews already support copying, sharing, and saving to Photos.

See proposal.md for motivation and `specs/focus-rendering/spec.md` for user-visible requirements.

## Goals / Non-Goals

**Goals:**

- Build all-in-focus and adjustable synthetic-depth-of-field images from a saved scene on device.
- Keep source and derived image data separate and leave scene bundles byte-for-byte unchanged.
- Reuse the established focal-stack registration model and make rendering resource use bounded.
- Make focus selection, output export, unsupported data, and render failures clear in the saved-scene workflow.

**Non-Goals:**

- Changing DfF reconstruction, calibration, scene-bundle schema, or capture scheduling.
- Requiring LiDAR to render, or using it as a replacement for DfF.
- Saving rendered results back into the scene bundle or retaining temporary registered stacks between viewer sessions.

## Decisions

### Render from the saved scene in a dedicated workflow

Add a focus-rendering destination launched from saved-scene review, adjacent to the existing depth comparison. Pass the bundle URL and scene identity, then load metadata, DfF depth, the reference image, and stack frames for rendering. Keep the renderer independent from `DepthPreviewPackage`, whose depth images are downsampled for inspection and are unsuitable for full-resolution export.

**Alternative considered:** Add compositing directly to `DepthComparisonView`. That view is designed for depth-map comparison and does not own stack-loading or render state; a separate workflow keeps the image editor's controls and resource lifecycle isolated.

### Estimate registration transforms for rendering and apply them to color frames

Use the same reference selection, frame ordering, and focus-breathing-aware registration estimator as DfF. Estimate transforms from downsampled luminance, then apply each reference-to-source warp to the corresponding RGB frame before compositing. Render output in reference RGB coordinates. Pair valid LiDAR depth to the RGB grid only as optional support; DfF remains the required metric depth source.

Transforms are not currently persisted in a scene bundle or DfF sidecar. Re-estimating them avoids a schema migration and prevents a second transform format from drifting from DfF behavior. Any cache is scoped to an open focus-rendering session and is discarded when the session closes.

### Use one registered stack for both outputs

For all-in-focus output, evaluate local sharpness in registered source frames and blend the selected sharp regions into one result, guided by the aligned DfF depth to reduce mixing across depth edges. For synthetic refocus, select sharp source content near the requested metric focus distance, then apply depth-aware blur to regions outside the user-selected focus range. This avoids making the refocus result by merely blurring the single reference image, which could leave in-focus regions soft when the reference was captured at another distance.

For a tap, map the displayed point back to reference-image coordinates and sample valid DfF depth. The distance slider uses meters and spans the valid per-scene depth coverage; blur range is likewise expressed as a distance interval, with strength controlling blur radius. If a tap has invalid depth or weak stack evidence, preserve the current setting and show feedback. Do not infer precise depth confidence from `dff_depth.bin` alone: the renderer should use the stack's focus evidence and finite/in-range depth together when assessing a tap.

**Alternative considered:** Require a new confidence sidecar from DfF. That would couple this feature to changes in reconstruction output and scene processing. Deriving a local reliability signal during the rendering pass keeps existing bundles usable.

### Render previews at reduced resolution and export at source resolution

Use a bounded preview resolution while users move controls, and update the preview asynchronously so stale requests can be cancelled or discarded. On export, render the selected output at reference-image dimensions, then hand the temporary image to the existing share/Photos export flow. Do not write to the bundle. Decode, warp, and release source frames incrementally where possible; retain only the data needed for the active preview and output. Release registered data and intermediate buffers when the editor closes.

**Alternative considered:** Hold the entire full-resolution color stack and focus volume in memory. This would make slider updates straightforward but is inconsistent with the existing pipeline's explicit stack-buffer reclamation and risks exhausting device memory.

## Risks / Trade-offs

- [Registration or parallax errors create halos and ghosting at object boundaries] → Reuse DfF registration, use depth-aware sharpness blending, and expose best-available output when stack evidence is weak.
- [A focus stack may not include a genuinely sharp sample for every distance] → Use the best available registered frame, avoid claiming guaranteed sharpness, and surface limited coverage in the preview.
- [Full-resolution export can take time or exceed memory limits] → Keep interactive previews reduced, stream frame work, cancel superseded work, and report recoverable failures without changing the scene.
- [Depth holes or invalid samples affect tap-to-focus and blur boundaries] → Reject unreliable taps, preserve the previous focus setting, and use valid DfF plus optional aligned LiDAR only where confidence and coverage permit.
- [Depth-aware blur can produce edge artifacts or unnatural bokeh] → Keep blur range and strength bounded, use edge-aware masks, and treat optical bokeh simulation as outside the required fidelity contract.

## Migration Plan

No migration is needed. The workflow reads existing Scene Bundle v1 data and writes no files into a bundle. If the renderer is unavailable or fails, users can return to depth review; rollback removes the focus-rendering entry point and rendering module without changing capture data.
