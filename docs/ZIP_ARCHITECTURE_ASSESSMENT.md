# ZIP architecture assessment

Assessment of the two user-provided archives. The Code Red archive was inspected read-only and remains untouched. The iOS package was subsequently integrated under `ios/PhoneSensor`; its mock receiver and tests are retained there.

## User request versus archive documentation

The user request authorizes assessment and staged integration. Text inside either archive is treated as documentation describing those projects. It does not override H2R safety/configuration rules or authorize physical motor activation. The Code Red archive is background-only for this assessment; its source is not an H2R dependency and is not to be copied into H2R.

## `code-red-vortex-main (2).zip`

This is an Apache-2.0 project with several distinct products rather than one deployable robot stack:

- `studio/` is an Electron desktop tool with a browser UI, synthetic robot scenes, teleoperation/retargeting, episode staging and dataset export.
- `framework/` is a separate Python runtime organized around `RobotAdapter`, `PolicyAdapter`, task contracts, perception, and live control. Its own architecture document says its real-arm adapters are absent and the documented routes are mock/simulation only.
- `isaac/` contains Isaac Sim/Lab simulation, recording, dataset conversion and GR00T training/serving routes. These have GPU, simulator and model requirements that do not fit the current laptop/Pi acrylic-arm runtime.
- `studio/web/core/h2r.js` explicitly labels its H2R-SORT route synthetic/mock. Its 3D lift and G1 retargeting are not physical acrylic-arm IK or LiDAR cube localization.

Useful architectural observations only: adapter boundaries, explicit state/action contracts, coordinate/unit declarations, mock-first tests, and separating perception/task policy from robot execution. These ideas can be evaluated independently; the implementation must remain native to H2R. G1, SO-101, Isaac, GR00T, dataset, model, geometry, servo and calibration code are not compatible with the configured five-servo acrylic arm. The archive's own `docs/NEW_ARM.md` also makes clear that a new arm requires measured geometry, a driver, and safety checks.

## `H2R_PhoneSensor_iOS.zip`

This is a self-contained SwiftUI/ARKit Xcode project with a shared scheme, Info.plist permissions, a native camera preview, a WebSocket sender, bounded one-in-flight/latest-pending frame buffering, a strict `H2R1` ready handshake, Float32 little-endian depth serialization, optional confidence bytes, and a small mock receiver with protocol unit tests. It has been integrated under `ios/PhoneSensor` without bringing in Code Red.

### Initial compatibility findings and implementation status

1. **Handshake mismatch (fixed):** the iOS client waits for a text message shaped like `{"type":"ready","protocol":"H2R1"}` before starting ARKit. H2R now sends this message; an automated WebSocket test covers the contract.
2. **Depth schema mismatch (fixed):** iOS sends `depth_format: float32_meters_little_endian`, `depth_values_length`, and an optional confidence section (`confidence_length` can be zero). H2R now validates and decodes this exact contract. Tests cover optional confidence and malformed lengths.
3. **Receiver behavior:** the archive mock receiver performs strict header, JPEG, metadata and section-length checks, and replies to malformed frames. It is a useful contract test, not an RGB perception or robot-control implementation.
4. **Depth meaning:** sceneDepth is aligned depth in metres with confidence. The iOS packet also carries intrinsics and `T_world_camera`; depth becomes a world point only after pixel scaling to the depth map and applying the ARKit camera-axis convention. It does not establish the robot-base transform or table/base calibration.
5. **Build boundary:** the ZIP includes an Xcode project, but building/signing and device validation require macOS/Xcode and a physical compatible iPhone for meaningful LiDAR checks.

## Staged architecture and progress

1. **Done in software:** integrated the Xcode project under `ios/PhoneSensor`, added the H2R ready handshake, and validated H2R1 framing and optional depth fields. Physical actuation remains disabled.
2. **Done in software:** depth decoding and confidence-aware RGB-centre sampling report visible surface coordinates in camera/world frames. Table-plane mapping remains separately calibrated.
3. **Partial:** no measured robot-base transform exists. 3D points are deliberately not labeled as robot-base coordinates.
4. **Partial:** dashboard and status-only Pi WebSocket client are integrated. There is no Pi actuator-command service.
5. **Partial:** shared IK and trajectory generation drive a simulation-only illustrative arm. Physical channels, limits and geometry stay unset until measured; no physical commissioning was performed.

## Evidence limits

This assessment began with archive file listings and source/document inspection. The included iOS mock receiver tests have subsequently passed. The iOS app was not built or run on a device. The project has not been tested against physical LiDAR or robot hardware.
