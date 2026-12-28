"""Synthetic geometry fixtures for the read-only phone RGB-D spatial pipeline."""
import time

import numpy as np
import pytest

from h2r.vision.spatial import (
    TableFrame,
    calibrate_table_frame,
    colorize_depth_jpeg,
    localize_rgb_region,
)


def sloped_table_fixture():
    """Synthetic ARKit-like depth for a tilted plane; not a real iPhone recording."""
    height, width = 120, 160
    fx = fy = 120.0
    cx, cy = width / 2, height / 2
    normal = np.array([0.2, 0.0, 0.979795897], dtype=float)
    normal /= np.linalg.norm(normal)
    plane_point = np.array([0.0, 0.0, -1.0])
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    rays = np.stack(((u - cx) / fx, -(v - cy) / fy, -np.ones_like(u)), axis=-1)
    scale = (plane_point @ normal) / np.einsum('ijk,k->ij', rays, normal)
    depth = scale.astype(np.float32)
    confidence = np.full((height, width), 2, dtype=np.uint8)
    polygon = [[12, 12], [148, 12], [148, 108], [12, 108]]
    transform = np.eye(4)
    intrinsics = (fx, fy, cx, cy)
    return depth, confidence, intrinsics, transform, (height, width), polygon


def test_tilted_table_plane_calibration_and_operator_axes_roundtrip():
    depth, confidence, k, transform, shape, polygon = sloped_table_fixture()
    frame = calibrate_table_frame(depth, confidence, k, transform, shape, polygon,
                                  origin_pixel=(55, 70), x_pixel=(125, 70), y_pixel=(55, 25),
                                  source_timestamp=12.5)
    assert frame.point_count > 100
    assert frame.residual_rms_m < 0.01
    assert frame.inlier_ratio > 0.8
    assert frame.confidence >= 0.55
    assert frame.valid(tracking_normal=True, now=frame.created_monotonic + 1)
    assert not frame.valid(tracking_normal=False, now=frame.created_monotonic + 1)
    assert not frame.valid(tracking_normal=True, now=frame.created_monotonic + 601)
    p_world = frame.origin_world_m + frame.axes_world @ np.array([0.12, 0.08, 0.03])
    assert frame.world_to_table_m(p_world) == pytest.approx([0.12, 0.08, 0.03], abs=1e-8)
    assert np.dot(frame.axes_world[:, 2], frame.plane_normal_world) > 0.999


def test_table_fit_rejects_insufficient_or_confidence_filtered_depth():
    depth, confidence, k, transform, shape, polygon = sloped_table_fixture()
    confidence[:] = 0
    with pytest.raises(ValueError, match='insufficient valid'):
        calibrate_table_frame(depth, confidence, k, transform, shape, polygon,
                              origin_pixel=(55, 70), x_pixel=(125, 70), y_pixel=(55, 25))


def test_table_frame_rejects_collinear_anchors_and_invalid_pose():
    depth, confidence, k, transform, shape, polygon = sloped_table_fixture()
    with pytest.raises(ValueError, match='distinct direction'):
        calibrate_table_frame(depth, confidence, k, transform, shape, polygon,
                              origin_pixel=(40, 60), x_pixel=(80, 60), y_pixel=(120, 60))
    bad = transform.copy(); bad[0, 0] = np.nan
    with pytest.raises(ValueError, match='finite 4x4'):
        localize_rgb_region(depth, confidence, k, bad, shape, polygon)


def test_plane_fit_rejects_non_planar_depth_and_region_reports_partial_depth():
    depth, confidence, k, transform, shape, polygon = sloped_table_fixture()
    rng = np.random.default_rng(44)
    depth[:] = rng.uniform(0.4, 2.0, size=depth.shape).astype(np.float32)
    with pytest.raises(ValueError, match='plane quality|stable table plane'):
        calibrate_table_frame(depth, confidence, k, transform, shape, polygon,
                              origin_pixel=(55, 70), x_pixel=(125, 70), y_pixel=(55, 25))
    depth, confidence, k, transform, shape, _ = sloped_table_fixture()
    confidence[:, :80] = 0
    partial = localize_rgb_region(depth, confidence, k, transform, shape,
                                  [[20, 20], [140, 20], [140, 100], [20, 100]])
    assert partial['visibility'] == 'partial_depth'
    assert partial['depth_quality']['coverage'] < 0.7
    confidence[:] = 0
    with pytest.raises(ValueError, match='insufficient valid'):
        localize_rgb_region(depth, confidence, k, transform, shape,
                            [[20, 20], [140, 20], [140, 100], [20, 100]])


def test_region_localization_reports_observed_surface_not_fabricated_dimensions():
    depth, confidence, k, transform, shape, _ = sloped_table_fixture()
    frame = TableFrame(np.array([0., 0., -1.]), np.eye(3), np.array([0., 0., 1.]),
                       0.001, 0.95, 0.9, 500, 2.0, time.monotonic())
    region = localize_rgb_region(depth, confidence, k, transform, shape,
                                 [[45, 35], [110, 35], [110, 90], [45, 90]], frame)
    assert region['depth_quality']['valid_samples'] > 100
    assert region['surface_distance_m'] == pytest.approx(1.0, abs=0.02)
    assert region['camera_surface_arkit_m']['z'] < 0
    assert region['table_position_m'] is not None
    assert region['visibility'] == 'visible'
    assert region['occlusion'] == 'unknown'
    assert region['dimensions']['status'] in ('observed_surface_estimate', 'unavailable')
    if region['dimensions']['status'] == 'observed_surface_estimate':
        assert 'not verified full object dimensions' in region['dimensions']['assumption']


def test_depth_preview_is_sensor_derived_and_marks_invalid_pixels_black():
    depth = np.full((10, 10), 0.7, dtype=np.float32)
    depth[0, 0] = 0.5; depth[0, 1] = np.nan; depth[0, 2] = 0.0
    confidence = np.full((10, 10), 2, dtype=np.uint8)
    confidence[0, 3] = 0
    encoded, info = colorize_depth_jpeg(depth, confidence)
    assert encoded and encoded.startswith(b'\xff\xd8')
    assert info['available'] and info['valid_pixels'] == 98
    assert info['confidence_counts']['low'] == 1
    assert info['range_m'][0] <= info['range_m'][1]
    assert info['display_range_m'] == [0.15, 3.0]
    encoded2, info2 = colorize_depth_jpeg(np.full((10, 10), 1.2, dtype=np.float32), confidence)
    assert encoded2 and info2['display_range_m'] == info['display_range_m']
    missing, missing_info = colorize_depth_jpeg(np.zeros((4, 4), dtype=np.float32))
    assert missing is None and not missing_info['available']


def test_depth_preview_rejects_mismatched_confidence():
    with pytest.raises(ValueError, match='dimensions must match'):
        colorize_depth_jpeg(np.ones((4, 4), dtype=np.float32), np.ones((3, 4), dtype=np.uint8))
