"""CODE RED's table, bins and cubes in Isaac. Web frame (x left+, z forward) maps to Isaac (-x, y)."""
import json
import os
from pathlib import Path

from common import *
from demo_variants import with_variants

WEB = json.loads((Path(__file__).parent / "layouts.json").read_text())
TOP = 0.98  # web table top 0.75 plus the 0.23 the Isaac robot stands higher (pelvis at 1.0)
# video-derived layouts (seeds 20000+) live in the gitignored data/ dir; each carries its own pick_order
DEMO_LAYOUTS = Path(os.environ.get("DEMO_LAYOUTS", Path(__file__).resolve().parents[2] / "data/processed/video_task/demo_layouts.json"))
if DEMO_LAYOUTS.is_file():
    _demo = with_variants(json.loads(DEMO_LAYOUTS.read_text())["layouts"])
    assert not _demo.keys() & WEB["layouts"].keys(), f"{DEMO_LAYOUTS} reuses seeds of layouts.json"
    WEB["layouts"].update(_demo)


def pick_ranks(seed):
    """Position of red, blue, yellow in the seed's pick order (red, blue, yellow when it has none)."""
    order = WEB["layouts"][str(seed)].get("pick_order") or ("red", "blue", "yellow")
    return [order.index(c) for c in ("red", "blue", "yellow")]


def check_seeds(seeds):
    missing = [s for s in seeds if str(s) not in WEB["layouts"]]
    if missing:
        raise SystemExit(f"no layout for seeds {missing[:5]}; demo layouts file: {DEMO_LAYOUTS} (set DEMO_LAYOUTS)")


RGB = {"red": (0.85, 0.05, 0.05), "blue": (0.05, 0.2, 0.85), "yellow": (0.95, 0.8, 0.05), "lime": (0.55, 0.9, 0.15)}


def scene_cfg(seed, num_envs=1, include_fourth_cube=False):
    lay, t, b, size = WEB["layouts"][str(seed)], WEB["table"], WEB["bin"], WEB["cube"]
    items = {"table": box("Table", (0.0, (t["minZ"] + t["maxZ"]) / 2, TOP - 0.025),
                          (t["maxX"] - t["minX"], t["maxZ"] - t["minZ"], 0.05), (0.45, 0.35, 0.25))}
    half, wall, height = b["inner"], b["wall"], b["height"]
    outer = 2 * (half + wall)
    for colour, x, z in lay["bins"]:
        if colour == "lime":  # the fourth cube has no verified target
            continue
        x = -x
        items[f"bin_{colour}"] = box(f"Bin_{colour}", (x, z, TOP + b["floor"] / 2), (outer, outer, b["floor"]), RGB[colour])
        for k, (dx, dy, sx, sy) in enumerate([(-1, 0, wall, outer), (1, 0, wall, outer), (0, -1, outer, wall), (0, 1, outer, wall)]):
            items[f"bin_{colour}_{k}"] = box(f"Bin_{colour}_{k}", (x + dx * (half + wall / 2), z + dy * (half + wall / 2), TOP + height / 2),
                                             (sx, sy, height), RGB[colour])
    for colour, x, z in lay["cubes"]:
        if colour == "lime" and not include_fourth_cube:
            continue
        items[f"cube_{colour}"] = cube(f"Cube_{colour}", (-x, z, TOP + size / 2), size, RGB[colour])

    @configclass
    class SceneCfg(BaseSceneCfg):
        pass

    cfg = SceneCfg(num_envs=num_envs, env_spacing=2.5)
    for name, item in items.items():
        setattr(cfg, name, item)
    return cfg
