# H2R RGB-D spatial and preview API

This software-only extension consumes the existing H2R1 phone stream. It does not change the packet format or iPhone capture, add a WebSocket, or expose robot commands. The current phone WebSocket remains `/ws/phone`; dashboard status remains `/ws`; the existing RGB MJPEG remains `/api/phone/stream`.

## Frames and units

* Raw image points are `(u,v)` pixels from the unrotated RGB sensor image, origin at top-left. UI clicks are mapped from the landscape display preview back into these raw coordinates, accounting for `object-fit: contain` and portrait rotation.
* Depth is the H2R1 Float32 little-endian metric map in metres. Optional confidence is the existing UInt8 map; code values below 1 are filtered from geometry. If no confidence map is sent, depth confidence is `null`, not fabricated.
* `T_world_camera` is the existing row-major ARKit camera-to-world transform. ARKit camera axes are converted as `(x_right, -y_down, -z_forward)` before applying the transform.
* ARKit `world_surface_m` is a center-pixel visible surface point in session-world metres. `world_region_m` is the median of valid points in the detected RGB contour. Neither is an object center or robot-base point.
* `workspace_mm` remains the existing operator-entered planar homography result (XY only). `table_position_m` / `table_position_mm` use the distinct depth-derived `operator_table` frame. The two transforms are never composed implicitly.
* Operator table frame: +X points from the selected origin toward the selected +X anchor; +Y is the selected +Y direction after projection and orthogonalization; +Z is +X cross +Y, the fitted plane normal chosen by those operator directions. Coordinates are right-handed and in metres internally. No assumption that the table is level is made.

## Sensor depth image

`GET /api/phone/depth-stream` returns MJPEG frames generated from decoded phone depth in the backend. Each image scales positive finite sensor depths over that frame’s 5th–95th percentile range with a Turbo color map; black means no positive finite depth. Low-confidence positive samples are included in the visualization and reported in confidence counts; geometry continues to filter confidence below code 1. The displayed range/counts are also included as `phone.depth_preview` in status. The depth image is not used as input to perception and is sent over no WebSocket. RGB rendering and its MJPEG route remain independent.

If fewer than eight valid pixels exist, depth preview status is unavailable and no colorized frame is produced. The percentile color range can change frame to frame; color should not be compared across frames without reading the displayed range.

## Fit an operator table frame

`POST /api/vision/table-frame`

```json
{
  "table_polygon": [[120, 80], [900, 70], [940, 620], [90, 650]],
  "origin_pixel": [200, 500],
  "x_pixel": [800, 500],
  "y_pixel": [200, 150]
}
```

Values above describe request shape only. They are not calibration values. Choose at least four points around visible tabletop, then select three separate points that lie on the table: origin, +X, +Y. The latest decoded RGB-D frame must be no older than two seconds, tracking must be `Normal`, and depth/intrinsics/pose must exist. The backend samples the polygon, rejects invalid or low-confidence pixels, fits a plane with deterministic RANSAC, checks inlier ratio/residual, and samples each anchor close to that plane. Failure returns 409 for unavailable/stale sensor input or 422 for poor geometry/plane quality.

The plane fit uses a 12 mm RANSAC inlier band, at least 100 valid points, at least 55% inliers and at most 10 mm RMS residual. The derived quality score is `inlier_ratio * exp(-RMS/0.01) * min(1, inlier_count/500)` and must be at least 0.55. The response includes `calibration.valid`, this quality score, inlier ratio, RMS residual, point count, ARKit-world origin, table axes, age, and the operator axis definition. Calibration is in memory only, expires after 600 seconds, and clears on phone disconnect. Recalibration clears saved bins because their positions depend on the prior frame.

`DELETE /api/vision/table-frame` clears the 3D frame and bins. The legacy `POST /api/vision/calibrate` homography API remains unchanged.

## Localize bins

`POST /api/vision/bins`

```json
{
  "id": "operator-bin-id",
  "colour": "red",
  "image_polygon": [[320, 240], [470, 240], [470, 390], [320, 390]]
}
```

The ID, optional color and polygon are operator supplied. The backend does not detect bins from color. It samples metric depth within that raw RGB polygon, transforms valid points through the camera/world/table frames, and stores their median observed surface position, confidence/coverage, and source timestamp. The saved location is the visible region’s surface median, not a verified opening center, drop point, or collision-free placement pose. Depth-derived dimensions remain explicitly unavailable unless the sample supports observed extents; such extents are not asserted to be the bin’s physical dimensions.

Bin records are process-local, last 600 seconds, and are removed on table recalibration or phone disconnect. `DELETE /api/vision/bins/{bin_id}` removes one ID.

## Cube record additions

Existing fields remain: `id`, `colour`, `pixel`, `bbox`, `area_px`, `confidence`, `workspace_mm`, `world_surface_m`, and `depth_quality`. Added fields:

* `world_region_m`: median valid contour region in ARKit world metres, or `null`.
* `table_position_m` and `table_position_mm`: median observed contour point in operator-table XYZ, or `null` unless current tracking, depth, and 3D calibration are valid.
* `dimensions`: `unavailable` with a reason by default; `observed_surface_estimate` only when point count, coverage, and extents support an estimate. It is explicitly not verified full object dimensions.
* `visibility`: `visible`, `partial_depth`, or `depth_unavailable`; `occlusion` stays `unknown` because this pipeline does not infer it.
* `timestamp`: the sensor frame timestamp when present.

`confidence` is the existing HSV component shape/area score. `depth_quality` separately reports actual valid samples, coverage, median depth and median confidence code (null if the device omitted confidence). These scores are not a learned or calibrated probability. Bin confidence is `min(table-frame quality, depth coverage)` and is a geometry quality indicator, not a probability.

## Non-actuating sort preview

`POST /api/sorting/preview` accepts `{"cube_id":"...","destination_bin_id":"..."}`. It ignores client-supplied coordinates and readiness flags; cube/bin records and calibration come from current server state. It returns `INCOMPLETE` or `PREVIEW_ONLY`, observed table-frame region points, an observed-region distance when current and in the same valid frame, confidence/calibration status, and rejection reasons. Point kinds are labelled `observed_cube_surface_region_median` and `observed_bin_surface_region_median`; the reported straight-line distance is not a motion path.

The response always sets `actuation_enabled: false` and `ready_for_execution: false`. It adds a rejection reason because physical geometry/reachability is not commissioned. `POST /api/sorting/confirm` remains 409. No actuator or hardware-driver function is called.

## Limits and tests

There is no automatic ARKit-to-robot-base transform, safe grasp pose, bin opening/drop pose, full cube/bin dimension guarantee, occlusion classifier, or collision/reachability preview. UI labels keep those inputs unavailable. Table/bin calibration is volatile and ARKit session-world drift cannot be independently detected beyond tracking state and age; operator recalibration is required after relocalization or camera/session changes. Real phone recordings were unavailable in the automated test fixture; tests use explicitly synthetic depth and geometry only. Physical measurement and robot testing remain separate.
