"""Quality gates for a 3D keypoint motion. Each gate reports a number and a pass or fail.

Callers: finale/mocap/stage.py, which writes the results to report.json.
Input : {keypoint: (T, 3)} in metres, Z up, at `fps`.
Thresholds are defaults; change them in one place (DEFAULTS) and the report records the values used.
"""
import numpy as np

DEFAULTS = {
    "min_seconds": 1.0,        # shorter clips are too short to train on
    "max_jitter_mm": 5.0,      # mean |second difference| of positions, per frame
    "contact_height_m": 0.05,  # ankle within 5 cm of the lowest ankle counts as on the ground
    "max_skate_mps": 0.10,     # horizontal ankle speed while on the ground
}


def evaluate(kp: dict[str, np.ndarray], fps: float, limits: dict | None = None,
             check_skate: bool = True) -> dict:
    lim = {**DEFAULTS, **(limits or {})}
    stacked = np.stack([kp[k] for k in sorted(kp)], axis=1)  # (T, K, 3)
    T = stacked.shape[0]
    report = {"frames": int(T), "fps": float(fps), "limits": lim, "gates": {}}

    finite = bool(np.isfinite(stacked).all())
    report["gates"]["finite"] = {"value": finite, "pass": finite}

    seconds = T / fps
    report["gates"]["duration"] = {"value": round(seconds, 3), "pass": seconds >= lim["min_seconds"]}

    if T >= 3:
        d2 = stacked[2:] - 2 * stacked[1:-1] + stacked[:-2]
        jitter_mm = float(np.linalg.norm(d2, axis=2).mean() * 1000)
    else:
        jitter_mm = float("nan")
    report["gates"]["jitter"] = {"value": round(jitter_mm, 3),
                                 "pass": bool(jitter_mm <= lim["max_jitter_mm"])}

    if not check_skate:
        report["gates"]["foot_skate"] = {"value": None, "pass": True, "reason": "not applied to this backend"}
    elif "l_ankle" in kp and "r_ankle" in kp and T >= 2:
        ankles = np.stack([kp["l_ankle"], kp["r_ankle"]], axis=1)  # (T, 2, 3)
        floor = ankles[:, :, 2].min()
        on_ground = ankles[:, :, 2] - floor <= lim["contact_height_m"]  # (T, 2)
        vel = np.diff(ankles[:, :, :2], axis=0) * fps                  # horizontal m/s
        speed = np.linalg.norm(vel, axis=2)                            # (T-1, 2)
        contact = on_ground[1:] & on_ground[:-1]
        skate = float(speed[contact].mean()) if contact.any() else 0.0
        report["gates"]["foot_skate"] = {"value": round(skate, 4),
                                         "contact_frames": int(contact.sum()),
                                         "pass": bool(skate <= lim["max_skate_mps"])}
    else:
        report["gates"]["foot_skate"] = {"value": None, "pass": False,
                                         "reason": "ankles missing or clip too short"}

    report["pass"] = all(g["pass"] for g in report["gates"].values())
    return report
