# Implementation status and integration contract

## Live teleoperation data flow

`getUserMedia` → MediaPipe Pose/Hand Landmarker in the browser → right wrist world landmark + confidence + hand gestures → `POST /api/teleop/observation` → `TeleopPipeline` → clutch mapper → low-pass filter → configured software workspace → status WebSocket.

The current world-landmark mapping gain and workspace are provisional software values. They are not an acrylic-arm calibration. The backend intentionally does not call IK or write servo outputs from this endpoint.

Accepted teleoperation targets are checked by the shared IK and interpolated trajectory code against an isolated `SimulatedArm`. Its 100/100/60 mm geometry and ±150 degree limits are explicitly illustrative and do not load into the physical acrylic-arm profile. The UI reports simulated joint targets only.

## Vision data flow

Browser camera frames are JPEG-encoded and sent to `POST /api/vision/frame`. The iPhone connects to `WS /ws/phone`; H2R sends a JSON ready message (`type=ready`, `protocol=H2R1`, version 1) before reading frames. The iOS app gates camera startup on this handshake. Its binary packet is:

- 4-byte ASCII magic `H2R1`.
- 4-byte unsigned big-endian JSON metadata length.
- UTF-8 JSON metadata.
- JPEG bytes (`rgb_length`).
- Optional depth payload (`depth_length`): row-major little-endian Float32 metres (`depth_values_length`) followed by an optional row-major UInt8 confidence plane (`confidence_length`). Confidence is optional and must match depth dimensions when present.

With valid depth and ARKit tracking state `Normal`, H2R samples a small confidence-filtered patch around each RGB cube centroid, scales the pixel to depth-map resolution, back-projects using RGB intrinsics, converts optical axes to ARKit camera axes, then applies row-major `T_world_camera`. It reports `world_surface_m`: the visible surface point in ARKit world metres, not an inferred cube centre or robot-base coordinate. No cube height or robot-base transform is assumed.

## Coordinate frames

- Image: pixel `(u,v)` with origin at top-left.
- Table: calibrated planar `(x_mm,y_mm)`.
- Camera: ARKit camera coordinates, metres, only when using the iPhone depth path.
- ARKit world: arbitrary session world origin, metres; points can change after ARKit relocalization/reset.
- Robot base: not yet commissioned. A measured base-to-table transform is still required.

Do not pass table coordinates directly to robot IK until the robot-base transform and arm geometry are measured.

## Physical actuation gate

The dashboard is simulation/preview only. The Pi agent channel accepts status heartbeats only. The API does not expose a physical servo execution endpoint. The profile is uncommissioned and channel/pulse/link fields remain null. A software E-stop latch is not a physical emergency stop. A physical supply disconnect is required for hardware commissioning.
