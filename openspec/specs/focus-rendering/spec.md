# focus-rendering Specification

## Purpose

This capability turns a saved focal stack and its DfF depth map into an all-in-focus photograph and an interactive synthetic-depth-of-field image that users can refocus after capture.

## Requirements

### Requirement: All-in-Focus Image Generation
The app SHALL generate an all-in-focus image from a saved scene's focal-stack frames and required DfF depth map, combining suitably sharp image regions across the supported stack.

#### Scenario: Generate an all-in-focus preview
- **WHEN** a user opens focus rendering for a saved scene with a supported focal stack and valid DfF depth
- **THEN** the app displays an all-in-focus preview aligned with the scene's reference RGB image, using the stack to select sharp detail across the scene

#### Scenario: Stack does not cover every scene depth
- **WHEN** a scene region has no reliable sharp source frame across the captured focal stack
- **THEN** the renderer uses the best available source without inventing detail and indicates that the all-in-focus result may retain blur in that region

### Requirement: Interactive Refocus Preview
The app SHALL render a synthetic-depth-of-field preview from the saved focal stack and DfF depth, allowing the user to choose a focus distance and blur range and strength.

#### Scenario: Tap to autofocus a scene point
- **WHEN** the user taps a point in the scene preview with valid DfF depth
- **THEN** the focus distance control moves to the tapped point's depth and the preview updates with that point in focus

#### Scenario: Adjust focus distance and blur
- **WHEN** the user changes focus distance, blur range, or blur strength
- **THEN** the preview updates to keep depths within the selected range acceptably sharp and progressively blur depths farther from the selected focus distance according to the chosen strength

#### Scenario: Tap a point without reliable depth
- **WHEN** the user taps a point whose DfF depth is missing or low confidence
- **THEN** the app preserves the current focus distance and informs the user that the tapped point could not be measured reliably

### Requirement: Focus Data and Optional LiDAR Use
Focus rendering MUST require a valid DfF depth map and focal stack, and MAY use paired LiDAR depth where it is valid and aligned to improve or validate the depth used for rendering.

#### Scenario: DfF is available without LiDAR
- **WHEN** a saved scene has a valid focal stack and DfF depth but no usable LiDAR data
- **THEN** all-in-focus and refocus rendering remain available using DfF depth

#### Scenario: Required focus data is unavailable
- **WHEN** the scene lacks a supported focal stack or valid DfF depth
- **THEN** the app does not start focus rendering and explains which required input is unavailable

### Requirement: Export Rendered Images Without Changing Scene Bundles
The app SHALL let users export an all-in-focus image and optionally save or export the current refocus preview as a standalone image, without modifying the source scene bundle or its capture inputs.

#### Scenario: Export all-in-focus result
- **WHEN** the user chooses to export the all-in-focus result
- **THEN** the app presents the rendered image through the system's image export or share flow and leaves the scene bundle unchanged

#### Scenario: Save or export refocus result
- **WHEN** the user chooses to save or export the current refocus preview
- **THEN** the app exports an image reflecting the current focus distance, blur range, and blur strength without writing it into the source scene bundle

### Requirement: On-Device Rendering Resource Management
The app SHALL perform focus rendering on device, release temporary stack and rendering buffers when previews are closed or superseded, and keep scene review usable when rendering cannot complete within available device resources.

#### Scenario: Rendering is cancelled or replaced by new settings
- **WHEN** the user changes rendering settings during an active render or closes the preview
- **THEN** obsolete work is cancelled or discarded and temporary image buffers are released without affecting the source scene bundle

#### Scenario: Rendering fails because of device limits
- **WHEN** the device cannot complete a requested render because of memory or processing limits
- **THEN** the app keeps the saved scene intact, releases temporary resources, and presents an actionable error instead of terminating scene review
