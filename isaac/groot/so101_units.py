"""SO-101 units: sim radians (6 joints) <-> real LeRobot (5 arm joints in degrees, gripper 0..100).

"deg" is LeRobot with use_degrees=True (its current default). Older LeRobot (including the commit pinned by
Isaac-GR00T examples/SO100) defaults to use_degrees=False: arm joints in -100..100 of each arm's calibrated
range. That cannot be converted without the calibration file and is deliberately not supported.

Assumed, NOT verified on a physical arm: each joint has the same zero and sign as in sim (LeRobot's zero is
the middle of the range recorded at calibration), and gripper 0 is closed, 100 is open.
"""

import json
from pathlib import Path

import numpy as np

UNITS = ("rad", "deg")
# degrees, from the Isaac so101_new_calib_SysID USD: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex,
# wrist_roll, gripper
LOWER = np.radians([-110.0, -100.0, -96.83, -95.0, -157.21, -10.0])
UPPER = np.radians([110.0, 100.0, 96.83, 95.0, 162.79, 100.0])
MARGIN = 0.5  # rad: targets and policy outputs overshoot the limits a little; a wrong unit overshoots by far more


def _check(x, unit):
    x = np.asarray(x, np.float64)
    if unit not in UNITS:
        raise ValueError(f"unknown unit {unit!r}, expected one of {UNITS}")
    if x.shape[-1:] != (6,) or not np.isfinite(x).all():
        raise ValueError(f"expected finite (..., 6) joint values, got shape {x.shape}")
    return x


def _check_range(rad):
    bad = (rad < LOWER - MARGIN) | (rad > UPPER + MARGIN)
    if bad.any():
        joints = sorted({int(i) for i in np.nonzero(bad)[-1]})
        raise ValueError(f"joints {joints} far outside the SO-101 limits: wrong unit?")


def to_rad(x, unit):
    """Values in `unit` -> radians. Raises on anything that cannot be that unit."""
    x = _check(x, unit)
    if unit == "deg":
        grip = x[..., 5]
        if (grip < -1).any() or (grip > 101).any():
            raise ValueError("gripper outside 0..100: wrong unit?")
        rad = np.radians(x)
        rad[..., 5] = LOWER[5] + np.clip(grip, 0, 100) / 100 * (UPPER[5] - LOWER[5])
    else:
        rad = x
    _check_range(rad)
    return rad.astype(np.float32)


def from_rad(rad, unit):
    """Radians -> values in `unit`."""
    rad = _check(rad, unit)
    _check_range(rad)
    if unit == "rad":
        return rad.astype(np.float32)
    out = np.degrees(rad)
    out[..., 5] = np.clip((rad[..., 5] - LOWER[5]) / (UPPER[5] - LOWER[5]) * 100, 0, 100)
    return out.astype(np.float32)


def check_units(dataset, unit):
    """Refuse a LeRobot dataset whose meta/info.json does not declare exactly `unit`."""
    found = json.loads((Path(dataset) / "meta/info.json").read_text()).get("units")
    if found != unit:
        raise ValueError(f"{dataset}: units {found!r} in meta/info.json, expected {unit!r}")
