import json
import sys
import unittest
from pathlib import Path

import numpy as np

try:
    import pytest
except ImportError:  # tests/run.py runs under Isaac's python, which has no pytest
    raise unittest.SkipTest("needs pytest")

sys.path.append(str(Path(__file__).resolve().parents[1] / "groot"))
from so101_units import LOWER, UPPER, check_units, from_rad, to_rad  # noqa: E402


@pytest.mark.parametrize("unit", ["rad", "deg"])
def test_round_trip(unit):
    rad = np.random.default_rng(0).uniform(LOWER, UPPER, (50, 6))
    np.testing.assert_allclose(to_rad(from_rad(rad, unit), unit), rad, atol=1e-5)


def test_known_values():
    np.testing.assert_allclose(to_rad([90, 0, 0, 0, 0, 0], "deg")[[0, 5]], [np.pi / 2, LOWER[5]], rtol=1e-6)
    np.testing.assert_allclose(from_rad(UPPER, "deg")[5], 100)


@pytest.mark.parametrize("values,unit", [
    ([30, 0, 0, 0, 0, 0], "rad"),  # degrees passed as radians
    ([0, 0, 0, 0, 0, 150], "deg"),
    ([0, 0, 0, 0, 0, np.nan], "rad"),
    ([0] * 5, "rad"),
    ([0] * 6, "m100_100"),
])
def test_refuses(values, unit):
    with pytest.raises(ValueError):
        to_rad(values, unit)


def test_check_units(tmp_path):
    (tmp_path / "meta").mkdir()
    for info, ok in (({"units": "rad"}, True), ({"units": "deg"}, False), ({}, False)):
        (tmp_path / "meta/info.json").write_text(json.dumps(info))
        if ok:
            check_units(tmp_path, "rad")
        else:
            with pytest.raises(ValueError):
                check_units(tmp_path, "rad")
