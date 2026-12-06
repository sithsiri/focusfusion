# Spec Delta

## ADDED Requirements

### Requirement: Live LiDAR Coverage Telemetry and Close-Range Warning
When `AVCaptureDepthDataOutput` is active in `single_session` preview mode, the capture pipeline SHALL periodically compute valid LiDAR pixel coverage (valid fraction, min meters, and median meters) without stalling the capture queue, and SHALL surface a non-blocking HUD warning whenever valid coverage falls below `15%`.

#### Scenario: Live preview detects too-close or occluded LiDAR field
- **WHEN** the active `single_session` preview receives `AVDepthData` frames whose valid finite pixel fraction is below `15%`
- **THEN** the capture HUD displays a non-blocking LiDAR coverage warning (showing valid coverage percentage and advising to move back to `> 0.75 m` or check for LiDAR sensor obstruction) while still allowing capture to proceed

#### Scenario: Live preview recovers when target moves into LiDAR range
- **WHEN** the user pulls the device back to `>= 0.75 m` and valid LiDAR pixel coverage rises at or above `15%`
- **THEN** the live HUD warning clears automatically without restarting the capture session

### Requirement: Captured LiDAR Coverage Diagnostics Recording
During paired LiDAR acquisition, the capture pipeline SHALL compute and expose LiDAR coverage statistics (valid finite positive pixel count, total pixel count, valid coverage fraction, and finite depth min/median when available) on the captured snapshot and session diagnostics log, and SHALL emit a clear post-capture warning if valid LiDAR coverage is `0%` or below `5%`.

#### Scenario: Capture with zero valid LiDAR pixels logs and flags empty LiDAR coverage
- **WHEN** a capture completes and `lidar_depth.bin` contains zero finite positive pixels
- **THEN** the capture pipeline records `0%` valid LiDAR coverage in session diagnostics, still writes the Scene Bundle v1 directory without failing the RGB focal sweep, and surfaces a post-capture warning explaining that no valid LiDAR depth was returned (`< 0.70 m` target distance or blocked sensor)
