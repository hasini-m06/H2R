"""Human demo clip -> task: cube starts, target positions, pick order and pick/place times.

  python -m framework.perception.video_task --data <dir with Front/Top/Side zips> --out <dir>

World = the ARKit /tf frame: z up, camera in OpenCV convention (checked per clip: the fitted table normal
must be within MAX_TILT of +z). Table frame: ``x`` = the demonstrator's left (web/layouts.json convention),
``z`` = forward, from the cubes toward the papers; origin midway between cube starts and targets.
Papers are found by depth (flat on the fitted table plane); a cube is the same colour seen away from its
paper, and it has arrived when the paper's appearance changes for good.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from framework.perception.depth import McapSpatialSource

COLOURS = ("red", "blue", "yellow")
# OpenCV HSV (H lo, H hi, min S, min V), from histograms of the clips. Lime is H 30-40 and skin H 5-17: both excluded.
HSV = {"red": (170, 4, 100, 80), "blue": (88, 104, 75, 90), "yellow": (19, 29, 140, 120)}
PAPER_H = 0.012           # |height| of paper pixels, metres
CUBE_BAND = (-0.02, 0.09) # depth height a resting cube's pixels may read (often flat); higher = held
CUBE_MID = 0.035          # height at which a cube blob's centroid is taken to sit, metres
STRIDE = 2                # 60 fps -> 30 fps
NEAR = 0.03               # same resting place
ON_TARGET = 0.05          # cube centre to paper centre
PATCH = 0.032             # half side of the paper patch watched for a cube
OCCUPIED = 0.042          # mean change of the normalised patch that means "something rests here"
PLACE_HOLD = 2.0          # seconds it must stay
MIN_HITS = 15             # detections (0.5 s) for a resting place to count
MAX_TILT = 6.0            # degrees
SEED0 = 20000             # first demo seed, above every key in isaac/sim/layouts.json
BIN_XS, BIN_Z = (-0.16, 0.0, 0.16), 0.37
CUBE_X, CUBE_Z, CUBE_GAP = 0.18, (0.19, 0.26), 0.09


class Reject(Exception):
    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


def world_points(frame, pose):
    k = frame.intrinsics
    h, w = frame.hw
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = frame.depth
    cam = np.stack([(u - k.cx) * z / k.fx, (v - k.cy) * z / k.fy, z], -1)
    return cam @ pose[:3, :3].T + pose[:3, 3], np.isfinite(z) & (z > 0.05) & (z < 2.0)


def fit_table(points, coloured):
    """Table plane -> (unit normal with n_z > 0, point on it). The world is gravity aligned, so first find the
    height holding the most paper-coloured points (the floor can be larger than the table but has no papers),
    then refit a plane to everything near that height around them."""
    z = coloured[:, 2]
    hist, edges = np.histogram(z, bins=np.arange(z.min() - 0.01, z.max() + 0.02, 0.01))
    z0 = float(np.median(z[np.abs(z - edges[hist.argmax()] - 0.005) < 0.01]))
    centre = np.median(coloured[np.abs(z - z0) < 0.01], axis=0)
    local = points[(np.linalg.norm(points[:, :2] - centre[:2], axis=1) < 0.4) & (np.abs(points[:, 2] - z0) < 0.04)]
    if len(local) < 500:
        raise Reject("NO_TABLE", "no horizontal surface under the coloured objects")
    normal, origin = np.array((0.0, 0.0, 1.0)), centre
    for band in (0.02, 0.012, 0.008, 0.006, 0.006):
        inliers = local[np.abs((local - origin) @ normal) < band]
        origin = inliers.mean(0)
        normal = np.linalg.svd(inliers - origin, full_matrices=False)[2][2]
        normal = normal * np.sign(normal[2])
    return normal, origin


def colour_mask(hsv, colour, ranges=HSV):
    lo, hi, smin, vmin = ranges[colour]
    hue = hsv[..., 0]
    mask = ((hue >= lo) | (hue <= hi)) if lo > hi else ((hue >= lo) & (hue <= hi))
    return mask & (hsv[..., 1] >= smin) & (hsv[..., 2] >= vmin)


def on_plane(u, v, k, pose, normal, origin, height):
    """Where the rays through pixels (u, v) cross the plane ``height`` above the table."""
    ray = np.stack([(u - k.cx) / k.fx, (v - k.cy) / k.fy, np.ones(len(u))], -1) @ pose[:3, :3].T
    scale = (height + (origin - pose[:3, 3]) @ normal) / (ray @ normal)
    return pose[:3, 3] + ray * scale[:, None]


def blobs(frame, pose, normal, origin):
    """Per-frame colour detections: (colour, kind, xyz on the table plane, area m^2).

    "paper" = large flat patch (by depth). "cube" = small blob, placed by intersecting its pixel rays with the
    plane at cube mid-height: the LiDAR often reads a small cube as flat, so its depth is not used for that.
    """
    import cv2  # noqa: PLC0415

    pw, valid = world_points(frame, pose)
    height = (pw - origin) @ normal
    hsv = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2HSV)
    k = frame.intrinsics
    out = []
    for colour in COLOURS:
        mask = colour_mask(hsv, colour) & valid
        for kind, band in (("paper", (-PAPER_H, PAPER_H)), ("cube", CUBE_BAND)):
            m = mask & (height > band[0]) & (height < band[1])
            count, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
            for i in range(1, count):
                if stats[i, cv2.CC_STAT_AREA] < 10:
                    continue
                v, u = np.nonzero(labels == i)
                area = float((frame.depth[v, u] ** 2).sum() / (k.fx * k.fy))  # fronto-parallel area
                if kind == "paper":
                    if not 0.002 < area < 0.03:
                        continue
                    c = pw[v, u].mean(0)
                    c = c - ((c - origin) @ normal) * normal
                else:
                    if not 0.0004 < area < 0.007 or np.ptp(pw[v, u], axis=0).max() > 0.12:
                        continue
                    c = on_plane(u, v, k, pose, normal, origin, CUBE_MID).mean(0) - CUBE_MID * normal
                out.append((colour, kind, c, area))
    return out


def clusters(obs, radius=NEAR):
    """Greedy spatial clustering of [(t, xyz, ...)] -> list of (centre, members), largest first."""
    groups = []
    for o in obs:
        for g in groups:
            if np.linalg.norm(o[1] - g[0]) < radius:
                g[1].append(o)
                g[0] += (o[1] - g[0]) / len(g[1])
                break
        else:
            groups.append([o[1].copy(), [o]])
    return sorted(groups, key=lambda g: -len(g[1]))


def find_paper(obs, colour):
    """obs: [(t, xyz, area)]. Position from the least occluded views of the most persistent paper-sized blob."""
    groups = clusters(obs, radius=0.04)
    groups.sort(key=lambda g: -sum(m[2] for m in g[1]))  # by total area: a resting cube is smaller than a paper
    if not groups or len(groups[0][1]) < MIN_HITS:
        raise Reject("TARGET_MISSING", f"no stable {colour} paper")
    members = groups[0][1]
    cut = np.percentile([m[2] for m in members], 75)
    return np.median([m[1] for m in members if m[2] >= cut], axis=0)


def paper_patch(frame, pose, height, paper, normal):
    """The paper seen from straight above (reprojected) -> (brightness-normalised grey, hidden-by-hand share).

    Cubes that were just put down do not show in the (temporally smoothed) LiDAR depth, so placement is read
    from the colour image; depth and skin colour are only used to tell when a hand is in the way.
    """
    import cv2  # noqa: PLC0415

    e1 = np.cross(normal, (1.0, 0.0, 0.0))
    e1 /= np.linalg.norm(e1)
    a, b = np.meshgrid(np.linspace(-PATCH, PATCH, 32), np.linspace(-PATCH, PATCH, 32))
    grid = paper + a[..., None] * e1 + b[..., None] * np.cross(normal, e1)
    cam = (grid - pose[:3, 3]) @ pose[:3, :3]
    k = frame.intrinsics
    mx = (k.fx * cam[..., 0] / cam[..., 2] + k.cx).astype(np.float32)
    my = (k.fy * cam[..., 1] / cam[..., 2] + k.cy).astype(np.float32)
    hsv = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2HSV)
    skin = (hsv[..., 0] >= 6) & (hsv[..., 0] <= 17) & (hsv[..., 1] > 60) & (hsv[..., 2] > 50)
    hand = ((height > 0.07) | skin).astype(np.float32)
    hidden = float(cv2.remap(hand, mx, my, cv2.INTER_NEAREST, borderValue=1).mean())
    grey = cv2.cvtColor(cv2.remap(frame.rgb, mx, my, cv2.INTER_LINEAR), cv2.COLOR_RGB2GRAY).astype(np.float32)
    return grey / max(float(np.median(grey)), 1.0), hidden


def occupancy(patches):
    """[(t, grey, hidden)] -> [(t, change)] for unobstructed views, change relative to the empty paper."""
    clear = [(t, g) for t, g, hidden in patches if hidden < 0.03]
    if len(clear) < 10:
        return []
    # an empty paper is the most uniform thing this patch ever shows (the first frames may not be empty or steady)
    empty = np.median(sorted((g for _, g in clear), key=lambda g: float(g.std()))[:15], axis=0)
    return [(t, float(np.abs(g - empty).mean())) for t, g in clear]


def find_place(changes, colour):
    """First time the paper changes and stays changed (PLACE_HOLD seconds of unobstructed views)."""
    seen_empty = False
    for i, (t, value) in enumerate(changes):
        seen_empty = seen_empty or value < OCCUPIED
        window = [c for u, c in changes[i:] if u < t + PLACE_HOLD]
        if len(window) >= 8 and changes[-1][0] >= t + PLACE_HOLD / 2 and window[0] > OCCUPIED and seen_empty \
                and np.mean([c > OCCUPIED for c in window]) >= 0.9:
            return t
    raise Reject("NOT_ON_TARGET_END", f"nothing is ever seen resting on the {colour} paper")


def find_start(obs, paper, t_place, colour):
    """obs: [(t, xyz, area)] of cube blobs -> (start xyz, t_pick, stats)."""
    found = []
    for centre, members in clusters(obs):
        times = sorted(m[0] for m in members if m[0] < t_place)
        # it rested there before the placement, away from its paper, and had left by the time it arrived
        if (len(times) >= MIN_HITS and np.linalg.norm(centre - paper) > ON_TARGET + 0.01
                and sum(m[0] > t_place + 1.0 for m in members) < MIN_HITS):
            found.append((times[-1], len(times), members))
    if not found:
        raise Reject("CUBE_MISSING_START", f"no {colour} cube rests elsewhere and then leaves before the paper fills")
    # the place it was picked up from = the last substantial rest it left before the paper filled
    t_pick, hits, members = max((f for f in found if f[1] >= 0.3 * max(g[1] for g in found)), key=lambda f: f[0])
    times = sorted(m[0] for m in members if m[0] < t_place)
    t_pick = next((times[i] for i in range(len(times) - 1, MIN_HITS - 2, -1)
                   if times[i] - times[i - MIN_HITS + 1] < 2 * MIN_HITS / 30), t_pick)
    start = np.median([m[1] for m in members if m[0] <= t_pick], axis=0)
    return start, t_pick, {"start_hits": hits}


def table_frame(starts, targets, normal):
    """Rows (x = demonstrator's left, z = forward) plus origin; ``p_table = rows @ (p - origin)``."""
    a, b = np.mean(starts, axis=0), np.mean(targets, axis=0)
    fwd = b - a
    fwd = fwd - (fwd @ normal) * normal
    if np.linalg.norm(fwd) < 0.05:
        raise Reject("NO_TABLE_AXIS", "cubes and papers are not separated, cannot tell which way is forward")
    fwd /= np.linalg.norm(fwd)
    return np.stack([np.cross(normal, fwd), fwd]), (a + b) / 2


def to_seed(task):
    """Task -> one layouts.json-style entry (web x, unmirrored: the sim loaders negate x themselves).

    The sim's bin slots are fixed and reach-tested, so the video decides which colour sits in which slot
    (left-to-right order); cube positions keep their relative layout, clamped into the reachable box.
    """
    bins = sorted(COLOURS, key=lambda c: task["targets"][c][0])
    cubes = {c: np.array(task["cubes"][c], float) for c in COLOURS}
    mid = np.mean(list(cubes.values()), axis=0)
    order = sorted(COLOURS, key=lambda c: cubes[c][0])
    xs = np.array([cubes[c][0] - mid[0] for c in order])
    xs *= min(1.0, CUBE_X / max(np.abs(xs).max(), 1e-9))
    for i in (1, 2):
        xs[i] = max(xs[i], xs[i - 1] + CUBE_GAP)
    xs -= max(0.0, xs[-1] - CUBE_X)
    z0 = sum(CUBE_Z) / 2
    return {"cubes": [[c, round(float(x), 4), round(float(np.clip(z0 + cubes[c][1] - mid[1], *CUBE_Z)), 4)]
                      for c, x in zip(order, xs)],
            "bins": [[c, x, BIN_Z] for c, x in zip(bins, BIN_XS)],
            "pick_order": task["pick_order"],
            # two targets side by side in depth (e.g. a 2x2 grid): their left/right slot order means little
            "bins_order_ambiguous": bool(np.diff(sorted(task["targets"][c][0] for c in COLOURS)).min() < 0.04)}


def analyse(path, preview=None):
    """One clip -> task dict (table-frame metres) or raise Reject."""
    src = McapSpatialSource(str(path))
    try:
        stamps = src._stamps
        t0 = stamps[0][0] + stamps[0][1] * 1e-9
        times = [s + ns * 1e-9 - t0 for s, ns in stamps]

        def frame(i):
            src._i = i
            f = src.read()
            if src.pose is None:
                raise Reject("NO_POSE", f"frame {i} has no /tf pose")
            return f, src.pose

        import cv2  # noqa: PLC0415

        sample, coloured = [], []
        for i in np.linspace(0, len(stamps) - 1, 14).astype(int)[2:-2]:
            f, pose = frame(i)
            pw, valid = world_points(f, pose)
            hsv = cv2.cvtColor(f.rgb, cv2.COLOR_RGB2HSV)
            sample.append(pw[valid][::3])
            coloured.append(pw[valid & np.any([colour_mask(hsv, c) for c in COLOURS], axis=0)])
        coloured = np.vstack(coloured)
        if len(coloured) < 100:
            raise Reject("TARGET_MISSING", "almost no red/blue/yellow pixels")
        normal, origin = fit_table(np.vstack(sample), coloured)
        tilt = float(np.degrees(np.arccos(min(1.0, normal[2]))))
        if tilt > MAX_TILT:
            raise Reject("CAMERA_MOVED", f"table normal is {tilt:.1f} deg from gravity")

        obs = {(c, k): [] for c in COLOURS for k in ("paper", "cube")}
        for i in range(0, len(stamps), STRIDE):
            for colour, kind, xyz, area in blobs(*frame(i), normal, origin):
                obs[colour, kind].append((times[i], xyz, area))

        papers = {c: find_paper(obs[c, "paper"], c) for c in COLOURS}
        patches = {c: [] for c in COLOURS}
        for i in range(0, len(stamps), 2 * STRIDE):
            f, pose = frame(i)
            pw, valid = world_points(f, pose)
            height = np.where(valid, (pw - origin) @ normal, 0.0).astype(np.float32)
            for c in COLOURS:
                patches[c].append((times[i], *paper_patch(f, pose, height, papers[c], normal)))

        centre = np.mean(list(papers.values()), axis=0)
        moves = {}
        for c in COLOURS:
            changes = occupancy(patches[c])
            t_place = find_place(changes, c)
            near = [o for o in obs[c, "cube"] if np.linalg.norm(o[1] - centre) < 0.5]  # drops the door etc.
            start, t_pick, stats = find_start(near, papers[c], t_place, c)
            later = [v for t, v in changes if t >= t_place]
            stats["occupied_share"] = float(np.mean([v > OCCUPIED for v in later]))
            stats["empty_change"] = float(np.median([v for t, v in changes if t < t_pick] or [0.0]))
            if stats["occupied_share"] < 0.9:
                raise Reject("NOT_ON_TARGET_END", f"{c} paper is empty again later (cube removed or table reset)")
            moves[c] = (start, papers[c], t_pick, t_place, stats)
        for c, m in moves.items():
            if m[3] - m[2] < 0.3:
                raise Reject("AMBIGUOUS_BLOB", f"{c} would be carried to its paper in {m[3] - m[2]:.2f} s")
        order = sorted(COLOURS, key=lambda c: moves[c][3])
        if min(np.diff([moves[c][3] for c in order])) < 0.3:
            raise Reject("ORDER_AMBIGUOUS", "two cubes reach their papers within 0.3 s")
        rows, mid = table_frame([moves[c][0] for c in COLOURS], [papers[c] for c in COLOURS], normal)

        def table(p):
            return [round(float(v), 4) for v in rows @ (p - mid)]

        task = {"frame": "table: metres, x = demonstrator's left, z = forward (cubes -> papers)",
                "cubes": {c: table(moves[c][0]) for c in COLOURS},
                "targets": {c: table(papers[c]) for c in COLOURS},
                "pick_order": order,
                "events": [{"colour": c, "t_pick_s": round(moves[c][2], 2), "t_place_s": round(moves[c][3], 2)} for c in order],
                "quality": {"table_tilt_deg": round(tilt, 2),
                            **{c: {k: round(v, 4) for k, v in moves[c][4].items()} for c in COLOURS}},
                "duration_s": round(times[-1], 2), "frames": len(stamps)}
        if preview:
            draw(preview, frame, len(stamps), papers, moves, order)
        return task
    finally:
        src.close()


def draw(path, frame, n, papers, moves, order):
    """Frame at 1 s and last frame side by side: circle = cube (start / end), square = paper, number = pick order."""
    import cv2  # noqa: PLC0415

    panels = []
    for i, which in ((min(60, n - 1), 0), (n - 1, 1)):  # 1 s in: the first poses can lag
        f, pose = frame(i)
        k, scale = f.intrinsics, 3
        img = cv2.resize(cv2.cvtColor(f.rgb, cv2.COLOR_RGB2BGR), None, fx=scale, fy=scale)

        def pixel(p):
            c = (p - pose[:3, 3]) @ pose[:3, :3]
            return int((k.fx * c[0] / c[2] + k.cx) * scale), int((k.fy * c[1] / c[2] + k.cy) * scale)

        for colour in COLOURS:
            u, v = pixel(papers[colour])
            cv2.rectangle(img, (u - 8, v - 8), (u + 8, v + 8), (0, 0, 0), 1)
            cube = moves[colour][which] + np.array((0, 0, 0.05))
            cv2.circle(img, pixel(cube), 11, (0, 0, 0), 2)
            cv2.putText(img, f"{order.index(colour) + 1} {colour}", pixel(cube), 0, 0.5, (0, 0, 0), 1)
        cv2.putText(img, "start" if which == 0 else "end", (5, 18), 0, 0.6, (0, 0, 0), 2)
        panels.append(img)
    cv2.imwrite(str(path), np.hstack(panels))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/raw/GR00T"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/video_task"))
    args = ap.parse_args()
    clips = sorted(args.data.glob("*/*.zip"))
    if not clips:
        ap.error(f"no */*.zip under {args.data}")
    (args.out / "previews").mkdir(parents=True, exist_ok=True)
    seeds, rejected = {}, []
    for path in clips:
        clip = f"{path.parent.name}_{path.stem}"
        try:
            task = analyse(path, args.out / "previews" / f"{clip}.png")
        except (Reject, ValueError) as err:
            code = getattr(err, "code", "UNREADABLE")
            rejected.append({"clip_id": clip, "code": code, "detail": getattr(err, "detail", str(err))})
            (args.out / f"{clip}.json").unlink(missing_ok=True)  # never leave a stale accept from an earlier run
            print(f"REJECT {clip} {code}: {rejected[-1]['detail']}", flush=True)
            continue
        seed = str(SEED0 + len(seeds))  # contiguous: the sim scripts run a seed range
        task = {"clip_id": clip, "seed": int(seed), **task,
                "lineage": {"source": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "extractor": "framework/perception/video_task.py"}}
        (args.out / f"{clip}.json").write_text(json.dumps(task, indent=1))
        seeds[seed] = {**to_seed(task), "clip_id": clip}
        print(f"ACCEPT {clip} seed {seed} order {task['pick_order']} "
              f"events {[(e['t_pick_s'], e['t_place_s']) for e in task['events']]}", flush=True)
    (args.out / "demo_layouts.json").write_text(json.dumps({"layouts": seeds}, indent=1))
    (args.out / "rejected.json").write_text(json.dumps(rejected, indent=1))
    print(f"accepted {len(seeds)}/{len(clips)} -> {args.out}")


if __name__ == "__main__":
    main()
