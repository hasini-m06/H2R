"""record_front.py's logic on the fake world in fake_isaac.py (no Isaac Sim, no GPU)."""
import ast
import collections
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parents[1] / "studio/web/core/run-record.js"


def records(case, tmp):
    """The run records of a run, each checked by the contract's own validator."""
    out = [json.loads(p.read_text()) for p in sorted((tmp / "runs").glob("*.json"))]
    if shutil.which("node"):
        js = ("const C=require(process.argv[1]).runRecord, fs=require('fs');"
              "for (const f of process.argv.slice(2)) { const why = C.validate(JSON.parse(fs.readFileSync(f)));"
              " if (why) throw new Error(f + ': ' + why); }")
        r = subprocess.run(["node", "-e", js, CONTRACT, *sorted((tmp / "runs").glob("*.json"))], capture_output=True, text=True)
        case.assertEqual(r.returncode, 0, r.stderr)
    for rec in out:
        case.assertEqual(rec["simulator"], "fake")
        case.assertFalse([e for e in rec["events"] if e["t"] > rec["time_s"]])
    return sorted(out, key=lambda r: r["seed"])


def colours(log):
    """attempt_log -> attempts per colour."""
    return collections.Counter(a["cube"].split("_")[1] for a in log)


def pixel(path, x, y):
    """RGB of one pixel of the first frame."""
    raw = subprocess.check_output(["ffmpeg", "-loglevel", "error", "-i", str(path), "-frames:v", "1",
                                   "-vf", f"format=rgb24,crop=1:1:{x}:{y}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    return list(raw)


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
class RecordFront(unittest.TestCase):
    def run_it(self, tmp, *args, demo=None, video=False, **extra):
        layouts = json.loads((HERE.parent / "sim/layouts.json").read_text())["layouts"]
        demo = demo or {str(20000 + i): {**layouts[str(9000 + i)], "pick_order": order, "clip_id": f"clip{i}"}
                for i, order in enumerate((["yellow", "blue", "red"], ["blue", "red", "yellow"], ["red", "yellow", "blue"]))}
        (tmp / "demo.json").write_text(json.dumps({"layouts": demo}))
        env = {**os.environ, "DEMO_LAYOUTS": str(tmp / "demo.json"), "CUDA_VISIBLE_DEVICES": "",
               "PYTHONDONTWRITEBYTECODE": "1", "CODERED_RUNS": str(tmp / "runs"), "CODERED_VIDEOS": str(tmp / "videos"),
               "CODERED_SERVERS": str(tmp / "servers"), **extra}
        r = subprocess.run([sys.executable, str(HERE / "fake_isaac.py"), *([] if video else ["--no-video"]), "--tag", "t", *args],
                           cwd=tmp,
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
                    # the second batch must not start where the first one ended
                    np.testing.assert_allclose(z["state"][0][[0, 1, 2, 7, 8, 9]], [-0.30, 0.10, 1.16, 0.30, 0.10, 1.16], atol=1e-6)
            self.assertFalse(list((tmp / "raw").glob(".part*")))
            for seed, rec in zip((20000, 20001), records(self, tmp)):
                (r,) = json.loads((tmp / f"front_sort_{seed}_t.json").read_text())
                self.assertEqual({c["color"]: c["attempts"] for c in rec["cubes"]}, colours(r["attempt_log"]))
                self.assertEqual((rec["seed"], rec["mode"], rec["success"], rec["attempts"], rec["retries"], rec["drops"]),
                                 (seed, "scripted", True, 3, 0, 0))
                self.assertEqual(rec["source"], {"clip_id": f"clip{seed - 20000}", "source_seed": seed, "jittered": False,
                                                 "held_out": seed > 20000})  # the last two clips are held out
                self.assertEqual((rec["time_s"], rec["checkpoint"], rec["video"], rec["camera_image"]),
                                 (r["steps"] / 20, None, None, None))
                self.assertEqual(collections.Counter(e["type"] for e in rec["events"]), {"grasp": 3, "place": 3})

    def test_miss_is_logged_and_retried(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            out, _ = self.run_it(tmp, "--seeds", "20000", "20000", "--record", "raw", FAKE_SLIP_STEPS="250")
            (r,) = json.loads((tmp / "front_sort_20000_t.json").read_text())
            self.assertEqual([a["outcome"] for a in r["attempt_log"]], ["missed at lift"] + ["released"] * 3, out)
            self.assertTrue(r["success"], out)
            self.assertFalse((tmp / "raw/episode_040000.npz").exists(), "an episode with a miss must not become training data")
            (rec,) = records(self, tmp)
            self.assertEqual({c["color"]: c["attempts"] for c in rec["cubes"]}, colours(r["attempt_log"]))
            self.assertEqual((rec["attempts"], rec["retries"], rec["drops"], [c["label"] for c in rec["cubes"]]),
                             (4, 1, 0, [None] * 3))
            self.assertEqual([e["type"] for e in rec["events"]].count("miss"), 1)

    def test_live_and_play_windows_run_until_closed(self):
        for flag in ("--live", "--play"):
            with self.subTest(flag), tempfile.TemporaryDirectory() as d:
                out, _ = self.run_it(Path(d), "--seeds", "20000", "20000", flag, FAKE_APP_CALLS="50")
                self.assertIn("starting 1 environments", out)

    def test_policy_server_loop(self):
        with tempfile.TemporaryDirectory() as d:
            out, _ = self.run_it(Path(d), "--seeds", "20000", "20001", "--groot", "127.0.0.1:1")
            self.assertIn("MODEL task=groot_sort episodes=2 full_success=0 cubes=0/6 first_try=0", out)
            self.assertNotIn("EXPERT", out)
            for rec in records(self, Path(d)):
                self.assertEqual((rec["mode"], rec["policy"]["kind"], rec["checkpoint"], rec["attempts"], rec["time_s"]),
                                 ("model", "groot", None, 0, 180.0))
                self.assertEqual([c["label"] for c in rec["cubes"]], ["unfinished"] * 3)
                self.assertEqual(pixel(Path(d) / "runs" / rec["camera_image"], 5, 5), [0, 200, 0])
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
            self.assertIn("ASSISTED task=assisted_groot_sort episodes=2 full_success=2 cubes=6/6 first_try=2", out)
            for r, rec in zip(results, records(self, Path(d))):
                self.assertEqual((rec["mode"], rec["success"], rec["attempts"], r["attempts"]), ("assisted", True, 3, 3))
                self.assertEqual(collections.Counter(e["type"] for e in rec["events"]), {"assist": 3, "grasp": 3, "place": 3})

    def test_a_cube_leaving_its_bin_after_the_solve_is_still_counted(self):
        with tempfile.TemporaryDirectory() as d:  # env 0 is delayed, so env 1 solves while the batch is still running
            out, _ = self.run_it(Path(d), "--seeds", "20000", "20001", "--groot", "127.0.0.1:1", "--assist",
                                 FAKE_SLIP_STEPS="250", FAKE_EJECT="45")
            _, rec = records(self, Path(d))
            red = next(c for c in rec["cubes"] if c["color"] == "red")
            # without resuming the count this run reads as failed, solved at the old time, with no second attempt
            self.assertEqual((rec["success"], red["attempts"], red["label"]), (True, 2, None), out)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not on PATH")
    def test_video_inset_and_variation(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            self.run_it(tmp, "--seeds", "20000", "20000", "--groot", "127.0.0.1:1", "--assist", "--light", "0.5",
                        "--table-color", "0.1", "0.2", "0.3", "--cube-shade", "1.4", video=True)
            (rec,) = records(self, tmp)
            self.assertEqual(rec["variation"], {"light": 0.5, "table": [0.1, 0.2, 0.3], "cube_shade": 1.4})
            video = tmp / "runs" / rec["video"]
            (original,) = (tmp / "videos").rglob("seed_20000.mp4")
            self.assertTrue(video.samefile(original))
            r, g, b = pixel(video, 1280 - 100, 100)  # inside the inset; the view itself is black
            self.assertTrue(g > 180 and r < 30 and b < 30, (r, g, b))

    def test_disturbed_run_still_makes_a_valid_record(self):
        with tempfile.TemporaryDirectory() as d:
            self.run_it(Path(d), "--seeds", "20000", "20001", "--disturb")
            results = json.loads((Path(d) / "front_sort_20000_t.json").read_text())
            for r, rec in zip(results, records(self, Path(d))):
                self.assertEqual(len(rec["cubes"]), r["cubes_present"])
                self.assertEqual([e["type"] for e in rec["events"]].count("disturb"), len(r["events"]))

    def test_judge_layout_from_studio(self):
        judge = {"30000": {"cubes": [["red", -0.15, 0.2], ["blue", 0.02, 0.25], ["yellow", 0.14, 0.21]],
                           "bins": [["blue", -0.16, 0.37], ["yellow", 0.0, 0.37], ["red", 0.16, 0.37]],
                           "pick_order": ["blue", "yellow", "red"], "judge": True}}
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            out, _ = self.run_it(tmp, "--seeds", "30000", "30000", demo=judge)
            (r,) = json.loads((tmp / "front_sort_30000_t.json").read_text())
            self.assertTrue(r["success"], out)
            self.assertEqual([a["cube"] for a in r["attempt_log"]], ["cube_blue", "cube_yellow", "cube_red"])
            (rec,) = records(self, tmp)
            self.assertEqual(rec["layout"], {k: judge["30000"][k] for k in ("cubes", "bins", "pick_order")})  # web frame
            self.assertIsNone(rec["source"])


class Reset(unittest.TestCase):
    def test_env_reset_restores_the_robot(self):
        src = (HERE.parent / "sim/common.py").read_text()  # not imported: it needs Isaac
        self.assertIn('EventTerm(func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True})', src)
        self.assertIn("events: ResetCfg = ResetCfg()", src)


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
