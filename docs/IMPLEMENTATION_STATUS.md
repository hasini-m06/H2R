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

With valid depth and ARKit tracking state `Normal`, H2R samples the detected RGB contour at depth-map resolution, filters invalid/low-confidence samples, back-projects using RGB intrinsics, converts optical axes to ARKit camera axes, then applies row-major `T_world_camera`. `world_surface_m` remains the centre-pixel visible surface point in ARKit world metres. `world_region_m` is the median observed contour surface point. Neither is an inferred object centre or robot-base coordinate. The pipeline also returns observed depth coverage, an explicit visibility state (`visible`, `partial_depth`, or `depth_unavailable`), `occlusion: unknown`, and dimensions as unavailable unless the 3D sample supports a conservative observed-surface estimate.

The separate `POST /api/vision/table-frame` flow uses a visible tabletop polygon to robustly fit a plane from metric depth. The operator selects an origin point and points defining +X and +Y. The backend samples each anchor from current confident depth, projects the basis directions onto the fitted plane, orthogonalizes them, and defines +Z as +X cross +Y. `TableFrame.world_to_table_m` transforms ARKit-world metres to operator-table metres. The existing 2D homography stays independent and continues to supply only `workspace_mm` XY.

`POST /api/vision/bins` stores an operator-named RGB polygon and derives its observed visible-region median and coverage in the calibrated table frame. Its position is not a verified safe place pose. Bin identity/color are operator metadata, not automatic color classification. Table and bin calibrations are in-memory, tied to the current phone session, expire after 600 seconds, and clear on disconnect; the current sensor frame must be no older than two seconds for new calibration. Tracking must be `Normal`.

## Coordinate frames

- Image: pixel `(u,v)` with origin at top-left.
- Legacy planar table map: calibrated `(x_mm,y_mm)` only.
- Operator 3D table: calibrated `(x_m,y_m,z_m)` (also published in mm), with +X and +Y selected by the operator and +Z their right-handed cross product. The fitted surface may be tilted.
- Camera: ARKit camera coordinates, metres, only when using the iPhone depth path.
- ARKit world: arbitrary session world origin, metres; points can change after ARKit relocalization/reset.
- Robot base: not yet commissioned. A measured base-to-table transform is still required.

The dashboard has a separate `/api/phone/depth-stream` MJPEG view. It is encoded from decoded sensor depth with a per-frame 5th–95th percentile color range; only non-finite or non-positive pixels are black. Low-confidence positive samples remain visible and are counted separately. The JPEG is for display only. The sorting preview resolves cube and bin IDs from backend state, reports observed region points and their distance only in a valid common table frame, and always returns `ready_for_execution: false` because robot reachability is not commissioned. `/api/sorting/confirm` still returns 409.

Do not pass table coordinates directly to robot IK until the robot-base transform and arm geometry are measured.

## Physical actuation gate

The iPhone sensor and pick/sort preview do not actuate the robot. The updated Code Red Real arm page separately supports webcam mirroring through Electron Web Serial to a selected ESP32 port, using the `code-red-vortex/main` implementation without changing its command code. The `metal-arm` branch's Real arm controller/UI differs; it remains untouched and the two implementations have not been reconciled. No physical test was performed here. Follow the page's power-switch and pose-teaching instructions and verify matching firmware before use. The Pi agent and H2R API remain status/preview only; the H2R acrylic-arm profile and robot-base transform are still uncommissioned.
