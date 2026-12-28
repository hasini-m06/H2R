"""Read-only RGB-D geometry for operator-calibrated table frames.

Coordinates use metres internally. ``T_world_camera`` is the row-major ARKit
camera-to-world transform. RGB polygon inputs are raw, unrotated sensor pixels.
The operator chooses table-frame origin, +X and +Y pixels; +Z is X cross Y.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import cv2
import numpy as np


@dataclass
class TableFrame:
    origin_world_m: np.ndarray
    axes_world: np.ndarray  # columns are unit +X, +Y, +Z axes in ARKit world
    plane_normal_world: np.ndarray
    residual_rms_m: float
    inlier_ratio: float
    confidence: float
    point_count: int
    source_timestamp: float | None
    created_monotonic: float

    def world_to_table_m(self, point_world_m) -> np.ndarray:
        return self.axes_world.T @ (np.asarray(point_world_m, dtype=np.float64) - self.origin_world_m)

    def valid(self, *, tracking_normal: bool, now: float | None = None, max_age_s: float = 600.0) -> bool:
        now = time.monotonic() if now is None else float(now)
        return bool(tracking_normal and self.confidence >= 0.55 and now >= self.created_monotonic
                    and now - self.created_monotonic <= max_age_s)

    def as_dict(self, *, tracking_normal: bool, now: float | None = None) -> dict[str, Any]:
        now = time.monotonic() if now is None else float(now)
        valid = self.valid(tracking_normal=tracking_normal, now=now)
        return {
            "valid": valid,
            "state": "valid" if valid else ("tracking_unavailable" if not tracking_normal else "stale_or_low_confidence"),
            "frame": "operator_table",
            "units": "m",
            "axis_definition": {"x": "operator-selected origin to +X point", "y": "operator-selected +Y direction, orthogonalized", "z": "+X cross +Y; table normal"},
            "origin_world_m": self.origin_world_m.tolist(),
            "axes_world_columns": self.axes_world.tolist(),
            "plane_normal_world": self.plane_normal_world.tolist(),
            "residual_rms_m": self.residual_rms_m,
            "inlier_ratio": self.inlier_ratio,
            "confidence": self.confidence,
            "point_count": self.point_count,
            "source_timestamp": self.source_timestamp,
            "age_s": max(0.0, now - self.created_monotonic),
            "max_age_s": 600.0,
        }


def _validate_inputs(depth_m, confidence, intrinsics, transform, rgb_shape):
    depth = np.asarray(depth_m, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError("depth must be a 2D float32 metre map")
    h, w = depth.shape
    if h < 2 or w < 2:
        raise ValueError("depth map is too small")
    if confidence is not None:
        confidence = np.asarray(confidence, dtype=np.uint8)
        if confidence.shape != depth.shape:
            raise ValueError("depth confidence dimensions must match depth")
    if len(intrinsics) != 4:
        raise ValueError("intrinsics must be fx, fy, cx, cy")
    fx, fy, cx, cy = map(float, intrinsics)
    if not all(math.isfinite(v) for v in (fx, fy, cx, cy)) or min(fx, fy) <= 0:
        raise ValueError("camera intrinsics are invalid")
    matrix = np.asarray(transform, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("T_world_camera must be a finite 4x4 row-major matrix")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("T_world_camera has an invalid homogeneous last row")
    rotation = matrix[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=0.03)
            or not 0.95 <= float(np.linalg.det(rotation)) <= 1.05):
        raise ValueError("T_world_camera rotation is not a valid right-handed rigid transform")
    if len(rgb_shape) < 2:
        raise ValueError("RGB image shape is invalid")
    rh, rw = int(rgb_shape[0]), int(rgb_shape[1])
    if rh < 2 or rw < 2:
        raise ValueError("RGB image is too small")
    return depth, confidence, (fx, fy, cx, cy), matrix, (rh, rw)


def _region_world_points(depth, confidence, intrinsics, transform, rgb_shape, polygon_rgb,
                         *, min_confidence=1, max_points=12000, max_depth_m=5.0):
    depth, confidence, (fx, fy, cx, cy), matrix, (rh, rw) = _validate_inputs(
        depth, confidence, intrinsics, transform, rgb_shape)
    poly = np.asarray(polygon_rgb, dtype=np.float64)
    if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3 or not np.isfinite(poly).all():
        raise ValueError("region must contain at least three finite RGB pixel points")
    dh, dw = depth.shape
    scale_x, scale_y = dw / rw, dh / rh
    mapped = np.rint(poly * [scale_x, scale_y]).astype(np.int32)
    mapped[:, 0] = np.clip(mapped[:, 0], 0, dw - 1)
    mapped[:, 1] = np.clip(mapped[:, 1], 0, dh - 1)
    x0 = max(0, int(mapped[:, 0].min())); x1 = min(dw, int(mapped[:, 0].max()) + 1)
    y0 = max(0, int(mapped[:, 1].min())); y1 = min(dh, int(mapped[:, 1].max()) + 1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ValueError("selected region is too small in the depth map")
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(mask, [mapped - [x0, y0]], 1)
    total = int(mask.sum())
    if total < 12:
        raise ValueError("selected region contains too few depth pixels")
    stride = max(1, int(math.ceil(math.sqrt(total / max_points))))
    yy, xx = np.mgrid[y0:y1:stride, x0:x1:stride]
    region = mask[yy - y0, xx - x0] > 0
    z = depth[yy, xx]
    valid = region & np.isfinite(z) & (z >= 0.08) & (z <= max_depth_m)
    if confidence is None:
        conf = np.full(z.shape, np.nan, dtype=np.float64)
    else:
        conf = confidence[yy, xx]
        valid &= conf >= int(min_confidence)
    valid_count = int(valid.sum())
    sampled_region = int(region.sum())
    if valid_count < 3:
        raise ValueError("selected region has insufficient valid, confident depth")
    u_rgb = (xx[valid].astype(np.float64) + 0.5) / scale_x
    v_rgb = (yy[valid].astype(np.float64) + 0.5) / scale_y
    d = z[valid].astype(np.float64)
    # ARKit camera coordinates are x-right, y-up, -z-forward. Keep this
    # convention internally and expose a clearly named optical convention too.
    camera = np.column_stack(((u_rgb - cx) * d / fx, -(v_rgb - cy) * d / fy, -d))
    world = camera @ matrix[:3, :3].T + matrix[:3, 3]
    return {
        "world_points_m": world,
        "camera_points_arkit_m": camera,
        "confidence_values": conf[valid].astype(np.float64),
        "valid_count": valid_count,
        "sampled_region_count": sampled_region,
        "coverage": valid_count / max(sampled_region, 1),
        "median_depth_m": float(np.median(d)),
        "depth_range_m": [float(np.min(d)), float(np.max(d))],
    }


def _fit_plane_ransac(points, *, threshold_m=0.012, iterations=160, min_points=100):
    points = np.asarray(points, dtype=np.float64)
    if len(points) < min_points:
        raise ValueError(f"table plane needs at least {min_points} valid depth points; got {len(points)}")
    rng = np.random.default_rng(2026)
    best = None
    for _ in range(iterations):
        sample = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = np.linalg.norm(normal)
        if norm < 1e-8:
            continue
        normal /= norm
        distances = np.abs((points - sample[0]) @ normal)
        inliers = distances <= threshold_m
        count = int(inliers.sum())
        if best is None or count > best[0]:
            best = (count, inliers)
    if best is None or best[0] < min_points:
        raise ValueError("no stable table plane found in selected depth region")
    inliers = best[1]
    centroid = points[inliers].mean(axis=0)
    _u, _s, vh = np.linalg.svd(points[inliers] - centroid, full_matrices=False)
    normal = vh[-1]
    normal /= np.linalg.norm(normal)
    distances = np.abs((points - centroid) @ normal)
    inliers = distances <= threshold_m
    residual = float(np.sqrt(np.mean(distances[inliers] ** 2)))
    ratio = float(inliers.mean())
    if ratio < 0.55 or residual > 0.010:
        raise ValueError(f"table plane quality too low (inlier ratio {ratio:.2f}, RMS {residual:.3f} m)")
    return centroid, normal, ratio, residual, int(inliers.sum())


def _anchor_on_plane(depth, confidence, intrinsics, transform, rgb_shape, pixel, plane_point, normal):
    u, v = map(float, pixel)
    if not math.isfinite(u) or not math.isfinite(v):
        raise ValueError("frame anchor pixels must be finite")
    patch = [[u - 6, v - 6], [u + 6, v - 6], [u + 6, v + 6], [u - 6, v + 6]]
    try:
        samples = _region_world_points(depth, confidence, intrinsics, transform, rgb_shape, patch,
                                       min_confidence=1, max_points=256)
    except ValueError as exc:
        raise ValueError(f"table-frame anchor has no usable depth: {exc}") from exc
    points = samples["world_points_m"]
    distances = np.abs((points - plane_point) @ normal)
    close = points[distances < 0.025]
    if len(close) < 3:
        raise ValueError("selected table-frame anchor is not on the fitted table plane")
    return np.median(close, axis=0)


def calibrate_table_frame(depth, confidence, intrinsics, transform, rgb_shape,
                          table_polygon_rgb, origin_pixel, x_pixel, y_pixel,
                          *, source_timestamp=None, min_confidence=1) -> TableFrame:
    """Fit a table plane and an operator-oriented right-handed table basis."""
    samples = _region_world_points(depth, confidence, intrinsics, transform, rgb_shape,
                                   table_polygon_rgb, min_confidence=min_confidence)
    plane_point, normal, ratio, residual, count = _fit_plane_ransac(samples["world_points_m"])
    origin = _anchor_on_plane(depth, confidence, intrinsics, transform, rgb_shape, origin_pixel, plane_point, normal)
    x_anchor = _anchor_on_plane(depth, confidence, intrinsics, transform, rgb_shape, x_pixel, plane_point, normal)
    y_anchor = _anchor_on_plane(depth, confidence, intrinsics, transform, rgb_shape, y_pixel, plane_point, normal)
    x_axis = x_anchor - origin
    x_axis -= normal * np.dot(x_axis, normal)
    x_norm = np.linalg.norm(x_axis)
    if x_norm < 0.05:
        raise ValueError("origin and +X anchor must be at least 50 mm apart")
    x_axis /= x_norm
    y_axis = y_anchor - origin
    y_axis -= normal * np.dot(y_axis, normal)
    y_axis -= x_axis * np.dot(y_axis, x_axis)
    y_norm = np.linalg.norm(y_axis)
    if y_norm < 0.05:
        raise ValueError("+Y anchor must define a distinct direction at least 50 mm from +X")
    y_axis /= y_norm
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= np.linalg.norm(z_axis)
    # Ensure the reported normal follows the operator's right-handed X/Y choice.
    normal = z_axis
    quality = float(np.clip(ratio * math.exp(-residual / 0.01) * min(1.0, count / 500.0), 0.0, 1.0))
    if quality < 0.55:
        raise ValueError(f"table calibration confidence too low ({quality:.2f})")
    return TableFrame(origin, np.column_stack((x_axis, y_axis, z_axis)), normal,
                      residual, ratio, quality, count,
                      None if source_timestamp is None else float(source_timestamp), time.monotonic())


def localize_rgb_region(depth, confidence, intrinsics, transform, rgb_shape, polygon_rgb,
                        table_frame: TableFrame | None = None, *, min_confidence=1) -> dict[str, Any]:
    """Summarize observed surface points in a user/detector RGB polygon."""
    samples = _region_world_points(depth, confidence, intrinsics, transform, rgb_shape,
                                   polygon_rgb, min_confidence=min_confidence)
    points = samples["world_points_m"]
    camera_points = samples["camera_points_arkit_m"]
    # Surface point and distance are directly supported by valid depth samples.
    camera_surface = np.median(camera_points, axis=0)
    result: dict[str, Any] = {
        "world_position_m": {axis: float(v) for axis, v in zip(("x", "y", "z"), np.median(points, axis=0))},
        "camera_surface_arkit_m": {axis: float(v) for axis, v in zip(("x", "y", "z"), camera_surface)},
        "surface_distance_m": float(np.median(np.linalg.norm(camera_points, axis=1))),
        "depth_quality": {"valid_samples": samples["valid_count"], "coverage": samples["coverage"],
                          "median_confidence_code": (float(np.nanmedian(samples["confidence_values"]))
                                                     if np.isfinite(samples["confidence_values"]).any() else None),
                          "median_depth_m": samples["median_depth_m"], "range_m": samples["depth_range_m"]},
        "visibility": "visible" if samples["coverage"] >= 0.7 else "partial_depth",
        "occlusion": "unknown",
        "dimensions": {"status": "unavailable", "reason": "a single visible surface region does not establish complete physical dimensions"},
    }
    if samples["valid_count"] >= 30 and samples["coverage"] >= 0.6:
        # Robust extents of observed camera-space points are useful as a partial
        # silhouette measurement. They are not promoted to full object axes.
        low, high = np.percentile(camera_points, [5, 95], axis=0)
        extents = high - low
        if np.all((extents[:2] >= 0.003) & (extents[:2] <= 0.5)):
            result["dimensions"] = {"status": "partial_surface_estimate",
                "width_camera_x_m": float(extents[0]), "height_camera_y_m": float(extents[1]),
                "depth_camera_z_m": None, "confidence": float(samples["coverage"]),
                "reason": "robust visible-surface extents only; full cube dimensions and unseen depth are unavailable"}
    if table_frame is not None:
        table = np.asarray([table_frame.world_to_table_m(point) for point in points])
        centre = np.median(table, axis=0)
        low, high = np.percentile(table, [5, 95], axis=0)
        result["table_position_m"] = {axis: float(v) for axis, v in zip(("x", "y", "z"), centre)}
        extents = high - low
        if samples["valid_count"] >= 30 and samples["coverage"] >= 0.6 and np.all((extents >= 0.005) & (extents <= 0.5)):
            # These are observed 5–95% extents, not a claim of full object dimensions.
            result["dimensions"] = {"status": "observed_surface_estimate", "width_x_m": float(extents[0]),
                                    "depth_y_m": float(extents[1]), "height_extent_m": float(extents[2]),
                                    "confidence": float(min(table_frame.confidence, samples["coverage"])),
                                    "assumption": "visible RGB-D surface only; not verified full object dimensions"}
    return result


def colorize_depth_jpeg(depth_m, confidence=None, *, max_width=480, quality=72):
    """Encode sensor-derived depth; only non-finite/zero/negative pixels are black."""
    depth = np.asarray(depth_m, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError("depth preview requires a 2D map")
    valid = np.isfinite(depth) & (depth > 0)
    confidence_values = None
    if confidence is not None:
        conf = np.asarray(confidence)
        if conf.shape != depth.shape:
            raise ValueError("depth confidence dimensions must match depth")
        confidence_values = conf[valid]
    values = depth[valid]
    if values.size < 8:
        return None, {"available": False, "valid_pixels": int(values.size), "range_m": None,
                      "confidence_counts": None}
    # Fixed display scale prevents per-frame percentile changes from making a
    # stationary scene flash between colors. Values outside this display range
    # saturate; the sensor values and reported observed range remain untouched.
    low, high = 0.15, 3.0
    gray = np.zeros(depth.shape, dtype=np.uint8)
    scaled = np.clip((depth[valid] - low) / (high - low), 0, 1)
    gray[valid] = np.asarray((1.0 - scaled) * 255, dtype=np.uint8)
    colored = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    if colored.shape[1] > max_width:
        new_h = max(1, int(round(colored.shape[0] * max_width / colored.shape[1])))
        colored = cv2.resize(colored, (max_width, new_h), interpolation=cv2.INTER_NEAREST)
    ok, encoded = cv2.imencode(".jpg", colored, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("could not encode depth preview")
    confidence_info = None
    if confidence_values is not None:
        confidence_info = {"low": int(np.count_nonzero(confidence_values == 0)),
                           "medium": int(np.count_nonzero(confidence_values == 1)),
                           "high": int(np.count_nonzero(confidence_values >= 2))}
    return encoded.tobytes(), {"available": True, "valid_pixels": int(values.size),
                               "range_m": [float(np.min(values)), float(np.max(values))],
                               "display_range_m": [low, high], "confidence_counts": confidence_info,
                               "confidence_note": "preview includes valid positive depth at every confidence; coordinates still filter confidence"}
