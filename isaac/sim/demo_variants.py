"""Seeded cube-position jitter of the video-derived layouts, so there are enough human-derived episodes.

The last HELD_OUT clips (by seed) are never trained on: their variants get seeds of their own (22000+), used only
for testing. Training clips' variants are 21000+. Bin order and pick order are copied; "lineage" names the source.
"""
import random

HELD_OUT, JITTER = 2, 0.012  # metres
X, Z, GAP = (-0.18, 0.18), (0.19, 0.26), 0.07  # the range and cube spacing of the original layouts


def jitter(cubes, seed):
    rng = random.Random(seed)
    for _ in range(1000):
        out = [[c, round(min(max(x + rng.uniform(-JITTER, JITTER), X[0]), X[1]), 4),
                round(min(max(z + rng.uniform(-JITTER, JITTER), Z[0]), Z[1]), 4)] for c, x, z in cubes]
        if all((a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2 >= GAP ** 2 for i, a in enumerate(out) for b in out[i + 1:]):
            return out
    raise ValueError(f"cannot jitter seed {seed}: cubes too close")


def with_variants(demo):
    """{seed: layout} of the originals -> the originals (now with lineage) plus their variants."""
    seeds = sorted((s for s in demo if not demo[s].get("judge")), key=int)
    out = {s: {**demo[s], "lineage": {"source_seed": int(s), "clip_id": demo[s].get("clip_id"), "jittered": False,
                                    "held_out": s in seeds[-HELD_OUT:]}}
           for s in seeds}
    out.update({s: v for s, v in demo.items() if v.get("judge")})  # a judge's layout: no clip behind it, no variants
    for base, clips, count in ((21000, seeds[:-HELD_OUT], 28), (22000, seeds[-HELD_OUT:], 7)):
        for v in range(count):
            for i, source in enumerate(clips):
                seed = base + v * len(clips) + i
                out[str(seed)] = {**demo[source], "cubes": jitter(demo[source]["cubes"], seed),
                                  "lineage": {**out[source]["lineage"], "jittered": True}}
    return out
