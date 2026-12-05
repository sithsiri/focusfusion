# Spec Delta

## ADDED Requirements

### Requirement: Calibrated Focal Sweep Scheduling
The system MUST schedule focus samples within the active camera's calibrated usable lens-position interval, mapping requested reciprocal-distance samples without extrapolating beyond that interval. The default stack SHALL contain 24 frames, and supported stack sizes SHALL range from 10 through 24 frames.

#### Scenario: Room-range sweep uses the calibrated lens interval
- **WHEN** a user requests a distance range covered by the active camera calibration
- **THEN** the system maps samples uniformly in reciprocal distance to monotonic lens positions inside the calibrated interval and captures the configured number of frames without spending steps outside the requested range

#### Scenario: Requested range exceeds calibrated coverage
- **WHEN** a requested distance range cannot be represented within the active camera's calibrated lens-position interval
- **THEN** the system does not extrapolate the calibration and reports the supported range or clamps the schedule to calibrated coverage

#### Scenario: Maximum supported focal stack is processed
- **WHEN** a 24-frame focal stack is captured
- **THEN** every frame is retained, registered, and processed as a distinct focus slice without truncation

### Requirement: Motion-Limited Focal Sweep Exposure
During a focal sweep, the system MUST lock exposure at 1/60 second or faster when supported by the active camera, keep ISO within the camera's supported range, and record the actual exposure used for every frame.

#### Scenario: Auto-exposure settles slower than the sweep limit
- **WHEN** auto-exposure settles on a duration longer than 1/60 second and the camera supports a duration of 1/60 second or faster
- **THEN** the system locks a duration no longer than 1/60 second, adjusts ISO only within the camera's supported range, and records the resulting exposure metadata

#### Scenario: Camera cannot meet the sweep limit
- **WHEN** the active camera cannot expose at 1/60 second or faster
- **THEN** the system uses its fastest supported exposure and records that actual duration for each captured frame

### Requirement: Low-Texture Focus Confidence
The system MUST prevent near-noise-floor focus measurements from producing confident boundary-depth estimates; spatial refinement in weak-texture regions SHALL be weighted by focus confidence and SHALL preserve depth discontinuities.

#### Scenario: Flat region has no reliable focus peak
- **WHEN** focus scores across the focal stack remain near the noise floor in a low-texture region
- **THEN** the system assigns low confidence to the region and does not report a confident near- or far-boundary depth solely because of noise

#### Scenario: Weak-texture region is refined from neighboring evidence
- **WHEN** a low-confidence region is adjacent to a confident focus boundary
- **THEN** refinement may propagate the neighboring estimate within that boundary but does not let low-confidence pixels override the confident depth edge
