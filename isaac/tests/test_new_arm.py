"""new_arm.py without GR00T: layout, config text and the read-only dataset view."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.append(str(Path(__file__).resolve().parents[1] / "groot"))
import new_arm  # noqa: E402
from new_arm import build_view, config_source, convert_v3, groups, layout  # noqa: E402

SO101 = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]


def info(state=SO101, action=SO101, version="v2.1"):
    feature = lambda names: {"dtype": "float32", "shape": [len(names)], "names": names}  # noqa: E731
    return {"codebase_version": version, "features": {
        "observation.state": feature(state), "action": feature(action),
        "observation.images.front": {"dtype": "video", "shape": [480, 640, 3]}}}


class NewArm(unittest.TestCase):
    def test_single_arm(self):
        modality, cameras, reps = layout(info())
        self.assertEqual(modality["action"], {"single_arm": {"start": 0, "end": 5}, "gripper": {"start": 5, "end": 6}})
        self.assertEqual(cameras, {"front": (480, 640)})
        self.assertEqual(reps, {"single_arm": "RELATIVE", "gripper": "ABSOLUTE"})
        compile(config_source(modality, reps), "config", "exec")

    def test_bimanual_and_override(self):
        names = ["l1", "l2", "l_gripper", "r1", "r2", "r_jaw"]
        self.assertEqual(list(groups(names)), ["single_arm", "gripper", "single_arm_2", "gripper_2"])
        self.assertEqual(groups(["a", "b", "c"], {2}), {"single_arm": (0, 2), "gripper": (2, 3)})

    def test_absolute_when_state_does_not_match(self):
        _, _, reps = layout(info(state=["a", "b", "gripper"], action=SO101))
        self.assertEqual(set(reps.values()), {"ABSOLUTE"})
        self.assertEqual(layout(info(), absolute=True)[2]["single_arm"], "ABSOLUTE")

    def test_refuses(self):
        with self.assertRaisesRegex(ValueError, "v3.0"):
            layout(info(version="v3.0"))

    def test_convert_v3_leaves_source_alone(self):
        def fake(cmd, **_):  # what the real converter does to the folder it is given
            root = Path(cmd[cmd.index("--root") + 1]) / cmd[cmd.index("--repo-id") + 1]
            root.rename(f"{root}_v3.0")
            root.mkdir()

        with tempfile.TemporaryDirectory() as tmp:
            src, out, repo = Path(tmp) / "src", Path(tmp) / "out", Path(tmp) / "repo"
            (repo / "scripts/lerobot_conversion").mkdir(parents=True)
            (repo / "scripts/lerobot_conversion/convert_v3_to_v2.py").write_text("")
            src.mkdir()
            (src / "keep").write_text("x")
            env = {"GROOT_REPO": str(repo), "LEROBOT_PYTHON": sys.executable}
            with mock.patch.dict(os.environ, env), mock.patch.object(new_arm.subprocess, "run", fake):
                self.assertEqual(convert_v3(src, out), out / "converted")
                self.assertEqual([p.name for p in out.iterdir()], ["converted"])
                self.assertEqual((src / "keep").read_text(), "x")
                with self.assertRaisesRegex(ValueError, "new OUT"):
                    convert_v3(src, out)
                with self.assertRaisesRegex(ValueError, "outside"):
                    convert_v3(src, src / "x")

    def test_check_frames(self):
        meta = {**info(), "chunks_size": 1000, "video_path": "{video_key}_{episode_index}_{episode_chunk}.mp4"}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "meta").mkdir()
            (Path(tmp) / "meta/episodes.jsonl").write_text('{"episode_index": 0, "length": 20}\n')
            with mock.patch.object(new_arm.subprocess, "check_output", return_value=b"20\n"):
                new_arm.check_frames(Path(tmp), meta)
            with mock.patch.object(new_arm.subprocess, "check_output", return_value=b"21\n"):
                with self.assertRaisesRegex(ValueError, "21 video frames for 20 rows"):
                    new_arm.check_frames(Path(tmp), meta)

    def test_view_leaves_source_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "src", Path(tmp) / "out"
            for d in ("meta", "data", "videos"):
                (src / d).mkdir(parents=True)
            (src / "meta/info.json").write_text("{}")
            (src / "meta/stats.json").write_text("stale")
            before = sorted(p.relative_to(src) for p in src.rglob("*"))
            view = build_view(src, out, {"state": {}})
            self.assertEqual(json.loads((view / "meta/modality.json").read_text()), {"state": {}})
            self.assertFalse((view / "meta/stats.json").exists())
            self.assertEqual(sorted(p.relative_to(src) for p in src.rglob("*")), before)
            with self.assertRaisesRegex(ValueError, "exists"):
                build_view(src, out, {})
            with self.assertRaisesRegex(ValueError, "outside"):
                build_view(src, src / "x", {})


if __name__ == "__main__":
    unittest.main()
