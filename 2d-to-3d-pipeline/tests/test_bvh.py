"""BVH reader checks with a hand-built file whose answer is known.

Behaviour under test: finale/mocap/bvh.py. No existing tests cover it yet.
Geometry: root at (1,2,3) rotated 90 degrees about Z; child offset (0,1,0) in the root frame.
Rotating (0,1,0) by 90 degrees about Z gives (-1,0,0), so the child must sit at (0,2,3).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finale.mocap import bvh  # noqa: E402

SAMPLE = """HIERARCHY
ROOT Hips
{
  OFFSET 0.0 0.0 0.0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine
  {
    OFFSET 0.0 1.0 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0.0 0.5 0.0
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.05
1 2 3 90 0 0 0 0 0
1 2 3 0 0 0 0 0 0
"""


def _write(tmp_path: Path, text: str = SAMPLE) -> Path:
    p = tmp_path / "sample.bvh"
    p.write_text(text)
    return p


def test_child_follows_parent_rotation(tmp_path):
    m = bvh.parse(_write(tmp_path))
    assert m.names == ["Hips", "Spine"]  # End Site is skipped
    assert m.positions.shape == (2, 2, 3)
    np.testing.assert_allclose(m.positions[0, 0], [1, 2, 3], atol=1e-9)
    np.testing.assert_allclose(m.positions[0, 1], [0, 2, 3], atol=1e-9)  # rotated child
    np.testing.assert_allclose(m.positions[1, 1], [1, 3, 3], atol=1e-9)  # unrotated child
    assert abs(m.fps - 20.0) < 1e-9


def test_rejects_wrong_value_count(tmp_path):
    bad = SAMPLE.replace("1 2 3 0 0 0 0 0 0\n", "1 2 3 0 0 0\n")
    try:
        bvh.parse(_write(tmp_path, bad))
    except ValueError as err:
        assert "motion values" in str(err)
    else:
        raise AssertionError("short motion data must be rejected")
