"""CLI: run the live pick-and-place loop. Fully offline with mocks; later swap in G1/GR00T by name.

    python framework/demo_live.py --robot mock --model mock --task cube_sort --camera mock --steps 100

Prints achieved row-Hz, per-step predict latency and a summary. Real backends are selectable
(--robot g1_inspire --model groot_n16 --camera webcam:0) but surface a clear message instead of a crash
when their env/server isn't available.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `import framework` works when run directly

import framework  # noqa: F401,E402  (registers g1_inspire, groot_n16, mock model, cube_sort)
import framework.robots.mock  # noqa: F401,E402  (registers the "mock" robot; not auto-registered)
from framework.models.scripted_pickplace import ScriptedPickPlace  # noqa: E402
from framework.registry import get_model, get_robot, get_task  # noqa: E402
from framework.runtime.camera import open_camera  # noqa: E402
from framework.runtime.live import LiveController  # noqa: E402
from framework.runtime.viewer import make_viewer  # noqa: E402


def _build_robot(name: str, camera: str):
    """mock -> MockRobotAdapter with the chosen camera; others -> registered class (may need a live backend)."""
    cls = get_robot(name)
    if name.startswith("mock"):
        return cls(camera=open_camera(camera, cls().spec.cameras[0]))
    # Real robots (e.g. g1_inspire) take a prebuilt Isaac env; --camera does not apply (sim provides frames).
    return cls()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Live pick-and-place runtime demo.")
    p.add_argument("--robot", default="mock", help="mock | mock_so101 | g1_inspire | so101")
    p.add_argument("--model", default="mock", help="mock | scripted_pickplace | groot_n16 | groot_so101")
    p.add_argument("--port", type=int, default=5555, help="groot_so101 server port")
    p.add_argument("--task", default="cube_sort")
    p.add_argument("--camera", default="mock",
                   help="mock | webcam[:index] | video:<path>  (only used by --robot mock; the sim robot "
                        "gets frames from Isaac)")
    p.add_argument("--steps", type=int, default=100, help="number of chunk steps (each = 1 policy re-query)")
    p.add_argument("--rate", type=float, default=None, help="row application rate Hz (default: robot's action_hz)")
    p.add_argument("--instruction", default="sort")
    p.add_argument("--view", action="store_true", help="show the live camera with an overlay (needs a display)")
    args = p.parse_args(argv)

    try:
        robot = _build_robot(args.robot, args.camera)
        task = get_task(args.task)
        if args.model == "scripted_pickplace":
            if robot.spec.action_dim != 38:
                raise ValueError("scripted_pickplace only drives the 38-D G1 action space")
            policy = ScriptedPickPlace.from_task(task, robot.read_object_positions)
        else:
            policy = get_model(args.model)(**({"port": args.port} if args.model == "groot_so101" else {}))
    except (RuntimeError, ImportError, NotImplementedError, ValueError, KeyError) as e:
        print(f"ERROR: cannot set up '{args.robot}'/'{args.model}'/'{args.task}': {e}")
        if args.robot == "g1_inspire":
            print("  g1_inspire needs a prebuilt Isaac env passed in (see G1InspireAdapter.build_env docstring).")
        if args.model.startswith("groot"):
            print(f"  {args.model} needs the GR00T inference server running (zmq on 127.0.0.1:5555).")
        return 2

    ctrl = LiveController(robot, policy, task, rate_hz=args.rate, instruction_key=args.instruction)
    viewer = make_viewer() if args.view else None

    def on_step(r):
        if r.index % 10 == 0 or r.index == args.steps - 1:
            print(f"  step {r.index:3d}  chunk={r.chunk_shape}  predict={r.predict_ms:6.1f}ms  "
                  f"apply={r.apply_ms:7.1f}ms  rows={r.rows_applied}")
        if viewer is not None:
            frame = next(iter(robot.read_cameras().values()))
            viewer(frame, [ctrl._instruction(), f"step {r.index} target {ctrl.rate_hz:.0f}Hz",
                           f"predict {r.predict_ms:.0f}ms"])

    print(f"Running: robot={args.robot} model={args.model} task={args.task} camera={args.camera} "
          f"steps={args.steps} rate={ctrl.rate_hz:.1f}Hz")
    try:
        ctrl.run(max_chunks=args.steps, on_step=on_step)
    except (RuntimeError, ImportError, NotImplementedError, TimeoutError) as e:  # TimeoutError: no policy server
        print(f"ERROR during run (backend not available?): {e}")
        return 2
    finally:
        if viewer is not None:
            viewer.close()

    print("\n=== summary ===")
    print(f"chunks run          : {args.steps}")
    print(f"rows applied        : {ctrl._rows_total}")
    print(f"wall time           : {ctrl._run_seconds:.2f} s")
    print(f"achieved row rate   : {ctrl.achieved_hz:.2f} Hz   (target {ctrl.rate_hz:.1f} Hz)")
    print(f"avg predict latency : {ctrl.avg_predict_ms:.2f} ms/step")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
