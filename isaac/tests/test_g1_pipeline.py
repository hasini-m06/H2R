"""g1_pipeline.sh resume logic and train.sh's DiT probe, with stub pythons. No GPU, no Isaac, nothing outside a tmp dir."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

GROOT = Path(__file__).resolve().parents[1] / "groot"


def stub(path, body):
    path.write_text(f"#!/bin/bash\n{body}\n")
    path.chmod(0o755)
    return path


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)


class Pipeline(Base):
    def sh(self, code, **env):
        stub(self.tmp / "nvidia-smi", "echo 0")  # otherwise wait_gpu waits for a real GPU
        env = {**os.environ, "PATH": f"{self.tmp}:{os.environ['PATH']}", "RUN": str(self.tmp / "run"),
               "ISAAC_PY": "/bin/false", "GROOT_PYTHON": "/bin/false", **env}  # never the real ones
        return subprocess.run(["bash", "-c", f'. "$1"; {code}', "test", GROOT / "g1_pipeline.sh"], env=env,
                              capture_output=True, text=True, timeout=60)

    def test_record_resumes_after_a_mid_run_crash(self):
        # stands in for record_front.py: writes STOP batches' JSONs, then exits 0 as a crashed Isaac can
        py = stub(self.tmp / "isaac", '''shift 2
while [ $# -gt 0 ]; do case $1 in --seeds) s=$2 l=$3;; --tag) tag=$2;; --batch) b=$2;; esac; shift; done
echo "$s $l" >>calls
for ((i = 0; s <= l && i < ${STOP:-99}; i++, s += b)); do : >front_sort_${s}_$tag.json; echo "EXPERT task=sort seed=$s"; done''')
        logs = self.tmp / "run/logs"
        logs.mkdir(parents=True)
        mark = logs / "human-train-10.done"
        (logs / "front_sort_10_human-train.json").touch()  # first batch already on disk
        run = "record human train 10 15 --no-video --batch 2"
        self.assertNotEqual(self.sh(run, ISAAC_PY=str(py), STOP="1").returncode, 0)  # a crash must stop the pipeline
        self.assertFalse(mark.exists())
        mark.touch()  # a wrong mark must not hide the missing batch
        self.sh(run, ISAAC_PY=str(py))
        self.sh(run, ISAAC_PY=str(py))
        self.assertEqual((logs / "calls").read_text().splitlines(), ["12 15", "14 15"])
        self.assertTrue(mark.exists())

    def test_crashed_conversion_is_set_aside(self):
        py = stub(self.tmp / "groot", '''mkdir -p "$3/test/meta" && mkdir "$3/train" || exit 1
[ -z "${CRASH:-}" ] || exit 1
: >"$3/test/meta/episodes.jsonl"''')
        for name in ("control", "human"):
            for split in ("train", "test"):
                d = self.tmp / "run/raw" / name / split
                d.mkdir(parents=True)
                (d / "episode_000001.npz").touch()
        self.assertNotEqual(self.sh("convert", GROOT_PYTHON=str(py), CRASH="1").returncode, 0)
        out = self.tmp / "run/lerobot-1"
        (out / "control/keep").touch()
        r = self.sh("convert", GROOT_PYTHON=str(py))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((out / "control/test/meta/episodes.jsonl").exists())
        self.assertEqual(len(list(out.glob("control.partial-*/keep"))), 1)

    def test_eval_needs_every_batch(self):
        log = self.tmp / "eval.log"
        log.write_text("EXPERT a\nMODEL b\nASSISTED c\nASSIST episodes=1\n")
        for mode in ("EXPERT", "MODEL", "ASSISTED"):
            self.assertEqual(self.sh(f"complete {log} 1 {mode}").returncode, 0)
            for wrong in ({"EXPERT", "MODEL", "ASSISTED"} - {mode}):
                self.assertNotEqual(self.sh(f"complete {log} 1 {wrong}").returncode, 0, f"accepted {wrong} for {mode}")
        self.assertNotEqual(self.sh(f"complete {log} 2 MODEL").returncode, 0, "incomplete expected mode count")
        self.assertNotEqual(self.sh(f"complete {log} 1 OTHER").returncode, 0, "arbitrary mode must be rejected")


class TrainSh(Base):
    def train(self, probe="", valid=0, resume=0):
        py = stub(self.tmp / "py", f'''case "$*" in
*validate_dataset.py*) echo validate >>{self.tmp}/calls; exit {valid};;
*--trim-stats*) exit 0;;
*--same-actions*) exit {resume};;
*"--max-steps 20"*) echo probe >>{self.tmp}/calls; {f'echo "{probe}" >&2; exit 1' if probe else 'exit 0'};;
*) echo "train $GROOT_DIT_BLOCKS" >>{self.tmp}/calls;; esac''')
        stub(self.tmp / "git", "echo ref")
        env = {**os.environ, "PATH": f"{self.tmp}:{os.environ['PATH']}", "GROOT_PYTHON": str(py), "DIT_BLOCKS": "4",
               "GROOT_REPO": str(self.tmp), "BASE_MODEL": str(self.tmp), "DATA": str(self.tmp / "data"),
               "OUT": str(self.tmp / "ckpt/human")}
        r = subprocess.run(["bash", GROOT / "train.sh"], env=env, capture_output=True, text=True, timeout=60)
        return r.returncode, (self.tmp / "calls").read_text().splitlines(), self.tmp / "ckpt/dit_blocks"

    def test_probe_passes(self):
        code, calls, recipe = self.train()
        self.assertEqual((code, calls, recipe.read_text()), (0, ["validate", "probe", "train 4"], "4\n"))

    def test_out_of_memory_falls_back(self):
        code, calls, recipe = self.train(probe="torch.OutOfMemoryError: CUDA out of memory.")
        self.assertEqual((code, calls[-1], recipe.read_text()), (0, "train 0", "0\n"))

    def test_other_probe_error_stops(self):
        code, calls, recipe = self.train(probe="KeyError: modality")
        self.assertNotEqual(code, 0)
        self.assertEqual((calls, recipe.exists()), (["validate", "probe"], False))

    def test_checkpoint_with_another_action_layout_is_not_resumed(self):
        (self.tmp / "ckpt/human/checkpoint-10").mkdir(parents=True)
        for verdict, trained in ((1, False), (0, True)):
            code, calls, _ = self.train(resume=verdict)
            self.assertEqual((code == 0, "train 4" in calls), (trained, trained))

    def test_invalid_data_stops_before_the_probe(self):
        code, calls, _ = self.train(valid=1)
        self.assertNotEqual(code, 0)
        self.assertEqual(calls, ["validate"])


if __name__ == "__main__":
    unittest.main()
