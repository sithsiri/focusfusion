# Spec Delta

## MODIFIED Requirements

### Requirement: On-Device Side-by-Side Preview and Live Error Readout
When paired LiDAR data is available on-device, the iOS app SHALL display a side-by-side colorized metric depth preview comparing `dff_depth.bin` against `lidar_depth.bin` along with live `AbsRel` and `RMSE` readouts computed over valid high-confidence LiDAR pixels. The preview SHALL also provide an overlay view that uses the reference RGB image as its base and independently adjusts the opacity of the DfF and LiDAR colorized depth layers from 0% to 100%, with both layers initially at 0% opacity.

#### Scenario: Side-by-side preview renders depth maps and live metrics
- **WHEN** on-device DfF reconstruction finishes for a capture that includes paired LiDAR depth and confidence maps
- **THEN** the UI renders `dff_depth.bin` and `lidar_depth.bin` side by side with a shared metric color scale and displays the computed `AbsRel` and `RMSE` (meters) values

#### Scenario: Overlay view starts with the reference image visible
- **WHEN** a user opens the overlay view for a capture with a reference RGB image and paired DfF and LiDAR depth maps
- **THEN** the reference RGB image is shown as the base image and both depth layers start at 0% opacity

#### Scenario: User adjusts depth layer opacity independently
- **WHEN** a user moves the DfF or LiDAR opacity slider
- **THEN** only that depth layer's opacity changes from 0% through 100%, while the reference image remains the base and the other layer retains its selected opacity

#### Scenario: Both depth overlays are visible together
- **WHEN** a user sets nonzero opacity for both the DfF and LiDAR layers
- **THEN** both colorized depth maps are composited over the reference image at their respective selected opacities
