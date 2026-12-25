"""record_front.py's logic on the fake world in fake_isaac.py (no Isaac Sim, no GPU)."""
import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
class RecordFront(unittest.TestCase):
    def run_it(self, tmp, *args, **extra):
        layouts = json.loads((HERE.parent / "sim/layouts.json").read_text())["layouts"]
        demo = {str(20000 + i): {**layouts[str(9000 + i)], "pick_order": order}
                for i, order in enumerate((["yellow", "blue", "red"], ["blue", "red", "yellow"], ["red", "yellow", "blue"]))}
        (tmp / "demo.json").write_text(json.dumps({"layouts": demo}))
        env = {**os.environ, "DEMO_LAYOUTS": str(tmp / "demo.json"), "CUDA_VISIBLE_DEVICES": "",
               "PYTHONDONTWRITEBYTECODE": "1", **extra}
        r = subprocess.run([sys.executable, str(HERE / "fake_isaac.py"), "--no-video", "--tag", "t", *args], cwd=tmp,
                           env=env, capture_output=True, text=True, timeout=600)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-4000:])
        return r.stdout, demo

    def test_batches_pick_order_and_episodes(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            out, demo = self.run_it(tmp, "--seeds", "20000", "20001", "--batch", "1", "--record", "raw")
            for seed, lay in list(demo.items())[:2]:
                (r,) = json.loads((tmp / f"front_sort_{seed}_t.json").read_text())
                self.assertTrue(r["success"], out)
                self.assertEqual([a["cube"] for a in r["attempt_log"]], [f"cube_{c}" for c in lay["pick_order"]])
                self.assertEqual({a["outcome"] for a in r["attempt_log"]}, {"released"})
                with np.load(tmp / f"raw/episode_{int(seed) * 2:06d}.npz") as z:
                    self.assertEqual([len(z[k]) for k in ("state", "action", "frames")], [r["steps"]] * 3)
                    self.assertEqual(json.loads(str(z["augmentation"]))["source_seed"], int(seed))
            self.assertFalse(list((tmp / "raw").glob(".part*")))

    def test_miss_is_logged_and_retried(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            out, _ = self.run_it(tmp, "--seeds", "20000", "20000", "--record", "raw", FAKE_SLIP_STEPS="250")
            (r,) = json.loads((tmp / "front_sort_20000_t.json").read_text())
            self.assertEqual([a["outcome"] for a in r["attempt_log"]], ["missed at lift"] + ["released"] * 3, out)
            self.assertTrue(r["success"], out)
            self.assertTrue((tmp / "raw/episode_040000.npz").is_file())

    def test_policy_server_loop(self):
        with tempfile.TemporaryDirectory() as d:
            self.run_it(Path(d), "--seeds", "20000", "20001", "--groot", "127.0.0.1:1")
            results = json.loads((Path(d) / "front_sort_20000_t.json").read_text())
            self.assertEqual([(r["task"], r["success"], r["steps"]) for r in results], [("groot_sort", False, 3600)] * 2)
            self.assertFalse({"outcome", "assist_events"} & results[0].keys())

    def test_assist_recovers_and_is_not_counted_as_learned(self):
        with tempfile.TemporaryDirectory() as d:  # the fake server holds still, so every cube is the scripted policy's
            out, _ = self.run_it(Path(d), "--seeds", "20000", "20001", "--groot", "127.0.0.1:1", "--assist")
            results = json.loads((Path(d) / "front_sort_20000_t.json").read_text())
            self.assertEqual([(r["task"], r["success"], r["outcome"]) for r in results],
                             [("assisted_groot_sort", True, "assisted_success")] * 2, out)
            for r in results:
                taken = [ev for ev in r["assist_events"] if ev["took_over"]]
                self.assertEqual(sorted(ev["cube"] for ev in taken), ["cube_blue", "cube_red", "cube_yellow"])
                self.assertEqual([ev["recovered"] for ev in taken], [True] * 3)
            self.assertIn("learned_success=0 assisted_success=2 failure=0 interventions=6", out)


class CameraAndInstructions(unittest.TestCase):
    """What record_front records and evaluates with is what policy_client tells every other caller to use."""

    def test_record_front_matches_policy_client(self):
        client = (HERE.parent / "groot/policy_client.py").read_text()  # not imported: it needs zmq
        want = {}
        for node in ast.parse(client).body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    names = target.elts if isinstance(target, ast.Tuple) else [target]
                    try:
                        value = ast.literal_eval(node.value)
                    except ValueError:
                        continue
                    want.update(zip([n.id for n in names], value if len(names) > 1 else [value]))
        src = (HERE.parent / "sim/record_front.py").read_text()
        size = want["CAMERA_SIZE"]
        self.assertIn(f"height={size}, width={size}", src)
        self.assertIn(f"focal_length={want['CAMERA_FOCAL']}, clipping_range={want['CAMERA_CLIP']}", src)
        view = re.search(r'cams\["camera"\]\.set_world_poses_from_view\(origin \+ torch\.tensor\((\(.*?\)), device=dev\), '
                         r'origin \+ torch\.tensor\((\(.*?\)), device=dev\)\)', src)
        self.assertEqual([ast.literal_eval(v) for v in view.groups()], [want["CAMERA_EYE"], want["CAMERA_TARGET"]])
        recorded = re.search(r"text = (\{.*?\})\[args\.task\]", src)
        self.assertEqual(ast.literal_eval(recorded[1]), want["INSTRUCTIONS"])


if __name__ == "__main__":
    unittest.main()
