# framework/perception — depth + 3D localization

Turns a 2D detection into a 3D point the robot can reach for. This is the geometry half of
the live pick-place loop; the detector (e.g. YOLO) and the controller live elsewhere.

## Data flow

```
DepthSource.read() ─► DepthFrame(rgb, depth, intrinsics)   # all aligned, same H×W
        │                         │
   YOLO on rgb ──► (u, v) pixel   │ depth[v, u] = metres
        └──────────────┬──────────┘
                       ▼
        deproject(u, v, depth, intrinsics) ─► xyz in CAMERA frame   (OpenCV: x right, y down, z fwd)
                       ▼
        transform_to_base(xyz, T_cam_base) ─► xyz in robot BASE frame ─► IK / scripted pick
```

## Pieces

- `Intrinsics` — pinhole fx, fy, cx, cy for the resolution the frame is aligned to. `.scaled()` for resizes.
- `deproject(u, v, depth, intrinsics)` — pixel + metres → 3D camera-frame point. Scalars → `(3,)`, arrays → `(N,3)`.
- `transform_to_base(xyz_cam, T_cam_base)` — 4×4 hand-eye applied as `p_base = T @ [p_cam, 1]`.
- `DepthSource` implementations:
  - `MockDepthSource` — numpy-only synthetic cube at a known 3D point; used by the tests.
  - `McapSpatialSource` — reads the owner's iPhone LiDAR clips (ARKit spatial capture, see below).
  - `ArkitStreamSource` — **stub** for live iPhone RGB+depth over WebSocket; raises `NotImplementedError`.

Import is numpy-only; `cv2`, `mcap` and `mcap_ros2` are imported lazily (only `McapSpatialSource` needs them).

## Two calibrations you MUST supply for real hardware

1. **Hand-eye matrix `T_cam_base`.** The identity default means "camera frame == base frame" —
   fine for a desk demo, wrong on a real robot. Measure it, and mind the frame convention: the ARKit
   camera *poses* from /tf (`McapSpatialSource.pose`) may not use the OpenCV axes that `deproject`
   returns (x right, y down, z forward). Get the flip wrong and the base point is mirrored.
2. **RGB↔depth alignment.** In the owner's clips the mcap depth is **already pixel-aligned** to the
   colour and both are the same 192×256 (portrait), so `McapSpatialSource` does no resizing — it uses
   the per-frame colour `CameraInfo` directly. If you ever swap in a source whose depth is lower-res
   than RGB, you must resize and scale `K` yourself or every deprojected point is off by that factor.

## McapSpatialSource — the owner's ARKit spatial clips (confirmed against a real file)

Each clip is a zip holding `Stream_*/recording.mcap` (ROS2-CDR, read with `mcap` + `mcap-ros2-support`,
no ROS install). `McapSpatialSource` accepts the `.zip` (extracts just the mcap to a tempdir) or an
already-extracted `Stream_*` directory. Topics used, per ARKit frame (`sameARFrame` synchronised):

- `/camera/color/image/compressed` — `sensor_msgs/CompressedImage`, JPEG, 192×256 → BGR→RGB on decode;
- `/camera/depth/image_rect` — `sensor_msgs/Image`, `32FC1`, metres, 192×256, already aligned to colour;
- `/camera/color/camera_info` — `sensor_msgs/CameraInfo`; `K` row-major, used per-frame (depth's own
  `camera_info` differs by ~0.4 px, and the /tf child is the colour frame, so colour `K` is the match);
- `/tf` — camera pose; `read()` sets `.pose` to the 4×4 `T_world_cam` of the `camera_color_optical_frame`
  transform (else `None`).

Colour and depth are joined on `header.stamp`. Depth layout is validated at read (`32FC1`,
little-endian, `step == width*4`) and colour/depth/`camera_info` resolutions must agree, else it raises.

```python
from framework.perception import McapSpatialSource
src = McapSpatialSource("data/raw/GR00T/Front/File_005.zip")
frame = src.read()   # DepthFrame(rgb (256,192,3) uint8, depth (256,192) float32 m); src.pose is 4x4 or None
src.close()
```
