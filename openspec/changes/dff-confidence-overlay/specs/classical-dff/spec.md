# Spec Delta

## ADDED Requirements

### Requirement: Working-Resolution DfF Confidence Export
During Classical DfF reconstruction, the system SHALL persist the working-resolution per-pixel focus confidence map (`[0, 1]`, row-major little-endian IEEE-754 `Float32` at `workingWidth x workingHeight`) atomically as `dff_confidence.bin` alongside `dff_depth.bin` without modifying `metadata.json` or raw capture inputs.

#### Scenario: DfF reconstruction persists working-resolution dff_confidence.bin
- **WHEN** Classical DfF writes `dff_depth.bin` for a Scene Bundle v1
- **THEN** it atomically writes `dff_confidence.bin` in the same bundle directory containing `workingWidth * workingHeight` `Float32` values in `[0, 1]` matching `working_width` and `working_height` in `dff_run_metadata.json`, while `rgb_frames/`, `rgb_reference.png`, `lidar_depth.bin`, `lidar_confidence.bin`, and `metadata.json` remain byte-for-byte unchanged

#### Scenario: Temporary candidate previews do not persist dff_confidence.bin
- **WHEN** DfF reconstruction runs to a temporary preview path rather than `dff_depth.bin`
- **THEN** the system does not write `dff_confidence.bin` into the bundle or temporary directory

### Requirement: Confidence-Masked DfF Overlay Preview
When `dff_confidence.bin` is available for a Scene Bundle, `DepthComparisonView`'s RGB **Overlay** mode SHALL render DfF pixels below the user-selected confidence threshold with full transparency (`alpha = 0`) so the underlying reference RGB image remains unobstructed, while falling back cleanly to the unmasked DfF preview when `dff_confidence.bin` is absent.

#### Scenario: Clean RGB overlay hides low-confidence DfF pixels transparently
- **WHEN** a user opens `DepthComparisonView` in **Overlay** mode for a bundle with `dff_confidence.bin` and sets a nonzero DfF opacity and a nonzero confidence threshold
- **THEN** DfF pixels with confidence below the threshold are rendered transparently (`alpha = 0`) so the reference RGB base shows cleanly without black masking, and adjusting the confidence threshold to `0.0` reveals all valid DfF pixels

#### Scenario: Legacy bundle without dff_confidence.bin remains compatible
- **WHEN** `DepthComparisonView` or preview generation opens a Scene Bundle that contains `dff_depth.bin` without `dff_confidence.bin`
- **THEN** preview generation succeeds without error and `DepthComparisonView` displays the existing unmasked `Overlay` and `Side by Side` views
