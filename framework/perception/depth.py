"""Depth sources: yield aligned RGB + metric depth + intrinsics for 3D localization.

A ``DepthFrame`` is the contract every source satisfies:
  * ``rgb``        : (H, W, 3) uint8
  * ``depth``      : (H, W) float32, metres (0 = no return)
  * ``intrinsics`` : Intrinsics in pixels, valid for that (H, W)
RGB, depth and intrinsics are always the same resolution -- callers can index depth at an
RGB pixel and deproject directly (see geometry.deproject).

Sources here:
  * MockDepthSource    -- numpy-only synthetic cube at a known 3D point (tests, offline demo).
  * McapSpatialSource  -- reader for the owner's iPhone LiDAR clips (ARKit spatial capture,
                          ROS2-CDR .mcap inside a per-clip zip).
  * ArkitStreamSource  -- STUB for a live iPhone RGB+depth WebSocket (interface only).

cv2 / mcap / mcap_ros2 are imported lazily so this module imports with plain numpy.
"""

from __future__ import annotations

import tempfile
import zipfile
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from framework.perception.geometry import Intrinsics


@dataclass
class DepthFrame:
    """One aligned RGB-D frame. See module docstring for the shape/dtype contract."""

    rgb: np.ndarray       # (H, W, 3) uint8
    depth: np.ndarray     # (H, W) float32, metres
    intrinsics: Intrinsics

    @property
    def hw(self) -> tuple[int, int]:
        return (self.rgb.shape[0], self.rgb.shape[1])


class DepthSource(ABC):
    """Yields aligned ``DepthFrame``s. ``read()`` advances by one frame."""

    @abstractmethod
    def read(self) -> DepthFrame:
        ...

    def close(self) -> None:
        """Release any backend handle. No-op by default."""


class MockDepthSource(DepthSource):
    """Synthetic scene: a red cube on a flat table, placed by projecting a KNOWN 3D camera-frame
    point through the intrinsics. Exposes ``cube_xyz_cam`` and ``cube_pixel`` so a test can
    deproject ``depth[cube_pixel]`` and recover ``cube_xyz_cam``. numpy only."""

    def __init__(self, height: int = 192, width: int = 256,
                 cube_xyz_cam: tuple[float, float, float] = (0.05, -0.02, 0.60),
                 table_depth: float = 0.90):
        self.height = height
        self.width = width
        self.cube_xyz_cam = np.asarray(cube_xyz_cam, dtype=np.float64)
        self.table_depth = float(table_depth)
        # pick a plausible pinhole: 60-ish deg horizontal FOV, principal point centred
        self.intrinsics = Intrinsics(fx=width * 0.9, fy=width * 0.9, cx=width / 2.0, cy=height / 2.0)
        x, y, z = self.cube_xyz_cam
        u = self.intrinsics.fx * x / z + self.intrinsics.cx
        v = self.intrinsics.fy * y / z + self.intrinsics.cy
        self.cube_pixel = (int(round(v)), int(round(u)))  # (row, col) for numpy indexing
        self._t = 0

    def read(self) -> DepthFrame:
        h, w = self.height, self.width
        rgb = np.empty((h, w, 3), dtype=np.uint8)
        rgb[:] = (170, 150, 120)                      # table-brown
        depth = np.full((h, w), self.table_depth, dtype=np.float32)
        r, c = self.cube_pixel
        half = max(2, min(h, w) // 16)
        r0, r1 = max(0, r - half), min(h, r + half + 1)
        c0, c1 = max(0, c - half), min(w, c + half + 1)
        rgb[r0:r1, c0:c1] = (220, 40, 40)             # red cube
        depth[r0:r1, c0:c1] = np.float32(self.cube_xyz_cam[2])  # cube nearer than table
        self._t += 1
        return DepthFrame(rgb=rgb, depth=depth, intrinsics=self.intrinsics)


def _import_cv2():
    try:
        import cv2  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover
        raise ImportError("McapSpatialSource needs OpenCV. Install it with: pip install opencv-python") from e
    return cv2


def _import_mcap():
    try:
        from mcap.reader import make_reader  # noqa: PLC0415
        from mcap_ros2.decoder import DecoderFactory  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "McapSpatialSource needs the mcap readers. Install them with: "
            "pip install mcap mcap-ros2-support"
        ) from e
    return make_reader, DecoderFactory


# ROS2 topics in the owner's ARKit spatial capture (confirmed by decoding a real clip).
_COLOR = "/camera/color/image/compressed"   # sensor_msgs/CompressedImage, JPEG
_DEPTH = "/camera/depth/image_rect"          # sensor_msgs/Image, 32FC1 metres, pixel-aligned to colour
_CINFO = "/camera/color/camera_info"         # sensor_msgs/CameraInfo (colour: tf child is the colour frame)
_TF = "/tf"                                  # tf2_msgs/TFMessage, camera pose per frame


def _quat_to_pose(t, q) -> np.ndarray:
    """4x4 T_world_cam from a geometry_msgs translation + quaternion (x,y,z,w)."""
    x, y, z, w = q.x, q.y, q.z, q.w
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ]
    T[:3, 3] = [t.x, t.y, t.z]
    return T


class McapSpatialSource(DepthSource):
    """Reader for the owner's iPhone LiDAR clips: an ARKit "spatial" capture stored as a ROS2-CDR
    ``recording.mcap`` inside a per-clip zip (folders Front/Top/Side). Accepts either the clip ``.zip``
    or an already-extracted ``Stream_*`` directory.

    The mcap carries, per ARKit frame (``sameARFrame`` synchronised), a JPEG colour image and a
    32FC1 metric-depth image that is ALREADY pixel-aligned to the colour, both 192x256 (portrait),
    plus per-frame CameraInfo and a /tf camera pose. Colour and depth frames are joined on their
    ``header.stamp``; ``read()`` advances one joined frame. After each ``read()``, ``pose`` holds the
    4x4 ``T_world_cam`` for that frame (from /tf, else None).

    mcap / mcap_ros2 / cv2 are imported lazily, so importing this module stays numpy-only.
    """

    def __init__(self, path: str):
        self.path = path
        self.pose: np.ndarray | None = None
        self._tmp = None
        mcap_path = self._resolve_mcap(path)
        make_reader, DecoderFactory = _import_mcap()
        # index the mcap once: raw payloads keyed by (sec, nanosec) stamp per topic
        color, depth, cinfo, tf = {}, {}, {}, {}
        with open(mcap_path, "rb") as f:
            reader = make_reader(f, decoder_factories=[DecoderFactory()])
            for _schema, channel, _msg, dec in reader.iter_decoded_messages(
                topics=[_COLOR, _DEPTH, _CINFO, _TF]
            ):
                stamp = (dec.header.stamp.sec, dec.header.stamp.nanosec) if hasattr(dec, "header") else None
                if channel.topic == _COLOR:
                    color[stamp] = bytes(dec.data)
                elif channel.topic == _DEPTH:
                    depth[stamp] = (bytes(dec.data), dec.height, dec.width, dec.step,
                                    dec.encoding, bool(dec.is_bigendian))
                elif channel.topic == _CINFO:
                    cinfo[stamp] = (tuple(dec.k), dec.width, dec.height)
                elif channel.topic == _TF:
                    # /tf stamps live on each transform's header, not the message
                    for tr in dec.transforms:
                        if tr.child_frame_id.startswith("camera_color_optical_frame"):
                            tf[(tr.header.stamp.sec, tr.header.stamp.nanosec)] = tr.transform
                            break
        self._stamps = sorted(s for s in color if s in depth and s in cinfo)
        if not self._stamps:
            raise ValueError(
                f"{path!r}: no frame has colour + depth + camera_info on a common stamp. "
                f"counts color={len(color)} depth={len(depth)} info={len(cinfo)}"
            )
        self._color, self._depth, self._cinfo, self._tf = color, depth, cinfo, tf
        self._i = 0

    def _resolve_mcap(self, path: str) -> str:
        import os  # noqa: PLC0415
        if path.endswith(".zip"):
            self._tmp = tempfile.TemporaryDirectory()
            with zipfile.ZipFile(path, "r") as z:
                members = [n for n in z.namelist() if n.endswith("recording.mcap")]
                if not members:
                    raise ValueError(f"{path!r} has no recording.mcap member. First members: {z.namelist()[:20]}")
                z.extract(members[0], self._tmp.name)
                return os.path.join(self._tmp.name, members[0])
        # a Stream_* directory (or a parent containing exactly one)
        if os.path.isfile(os.path.join(path, "recording.mcap")):
            return os.path.join(path, "recording.mcap")
        for root, _dirs, files in os.walk(path):
            if "recording.mcap" in files:
                return os.path.join(root, "recording.mcap")
        raise ValueError(f"{path!r} is neither a clip .zip nor a dir containing recording.mcap")

    def read(self) -> DepthFrame:
        if self._i >= len(self._stamps):
            self._i = 0  # loop
        cv2 = _import_cv2()
        stamp = self._stamps[self._i]
        self._i += 1

        rgb = cv2.imdecode(np.frombuffer(self._color[stamp], np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

        buf, h, w, step, encoding, is_bigendian = self._depth[stamp]
        if encoding != "32FC1" or is_bigendian or step != w * 4:
            raise ValueError(f"unexpected depth layout: encoding={encoding!r} bigendian={is_bigendian} step={step} (w={w})")
        depth = np.frombuffer(buf, np.float32).reshape(h, w).copy()  # frombuffer is read-only

        k, cw, ch = self._cinfo[stamp]
        if (ch, cw) != (h, w) or rgb.shape[:2] != (h, w):
            raise ValueError(f"colour {rgb.shape[:2]}, depth {(h, w)} and camera_info {(ch, cw)} disagree")
        intr = Intrinsics(fx=k[0], fy=k[4], cx=k[2], cy=k[5])

        tr = self._tf.get(stamp)
        self.pose = _quat_to_pose(tr.translation, tr.rotation) if tr is not None else None
        return DepthFrame(rgb=np.ascontiguousarray(rgb, np.uint8), depth=depth, intrinsics=intr)

    def close(self) -> None:
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None


class ArkitStreamSource(DepthSource):
    """STUB: live iPhone RGB + LiDAR depth over a WebSocket (e.g. an ARKit capture app on the phone).

    Intended interface, once built:
      * connect to ``ws_url`` (default ws://<iphone-ip>:<port>);
      * each message carries a JPEG colour frame, a depth buffer (ARKit ``sceneDepth``, float32
        metres, ~256x192) and the per-frame intrinsics;
      * ``read()`` returns the latest aligned DepthFrame, blocking until one arrives.
    Not implemented: needs the phone and a capture app, so it cannot be built or tested here.
    """

    def __init__(self, ws_url: str = "ws://iphone.local:9999"):
        self.ws_url = ws_url

    def read(self) -> DepthFrame:
        raise NotImplementedError(
            "ArkitStreamSource is a stub: live iPhone RGB+depth streaming over WebSocket is not built "
            f"yet (would connect to {self.ws_url!r}). Use MockDepthSource for offline work, or "
            "McapSpatialSource for recorded clips."
        )
