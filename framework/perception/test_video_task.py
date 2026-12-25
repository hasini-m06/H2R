import numpy as np
import pytest

from framework.perception import video_task as V

UP = np.array((0.0, 0.0, 1.0))


def test_table_frame_x_is_demonstrators_left():
    # demonstrator looks along world +y, so their left is world -x
    rows, origin = V.table_frame([np.array((0.0, 0.0, 0.0))], [np.array((0.0, 0.2, 0.0))], UP)
    assert np.allclose(rows @ (origin + (-0.1, 0.0, 0.0) - origin), (0.1, 0.0))
    assert np.allclose(rows @ (np.array((0.0, 0.2, 0.0)) - origin), (0.0, 0.1))


def test_place_then_pick_from_the_stay_that_ended():
    times = np.arange(0, 10, 1 / 30)
    t_place = V.find_place([(t, 0.01 if t < 6 else 0.1) for t in times], "red")
    assert t_place == pytest.approx(6, abs=0.05)
    cube = [(t, np.array((0.2, 0.0, 0.0)), 0.003) for t in times if t < 4]
    start, t_pick, _ = V.find_start(cube, np.zeros(3), t_place, "red")
    assert t_pick == pytest.approx(4, abs=0.05) and np.allclose(start, (0.2, 0, 0))
    with pytest.raises(V.Reject, match="NOT_ON_TARGET_END"):
        V.find_place([(t, 0.01) for t in times], "red")


def test_seed_keeps_order_and_is_reachable():
    seed = V.to_seed({"cubes": {"red": [0.3, -0.1], "blue": [0.28, -0.12], "yellow": [-0.3, -0.1]},
                      "targets": {"red": [-0.1, 0.1], "blue": [0.0, 0.1], "yellow": [0.1, 0.1]},
                      "pick_order": ["yellow", "red", "blue"]})
    assert [b[0] for b in seed["bins"]] == ["red", "blue", "yellow"]
    assert [c[0] for c in seed["cubes"]] == ["yellow", "blue", "red"]
    xs = [c[1] for c in seed["cubes"]]
    assert all(abs(x) <= V.CUBE_X for x in xs) and min(np.diff(xs)) >= V.CUBE_GAP - 1e-6
    assert all(V.CUBE_Z[0] <= c[2] <= V.CUBE_Z[1] for c in seed["cubes"])
