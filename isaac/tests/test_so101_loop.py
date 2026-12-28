"""so101_loop.sh end to end on CPU: stub stage script, stub nvidia-smi, stub policy server."""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

GROOT = Path(__file__).resolve().parents[1] / "groot"
sys.path.append(str(GROOT))
import so101_rounds  # noqa: E402
import so101_targeted  # noqa: E402

# the stages the real script has, writing only the files the loop checks
STUB = r'''#!/usr/bin/env bash
set -e
echo "$1 ${2:-}" >>"$RUN/calls"
[ "$1" != "${FAIL_STAGE:-}" ] || exit 1
case "$1" in
serve) touch "$RUN/serving"; exec python3 -c 'import socket,os,time
s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", int(os.environ["PORT"]))); s.listen(64)
while True: s.accept()[0].close()' ;;
eval) python3 - "$2" <<'PY'
import json, os, sys
good = json.loads(os.environ["SCORES"]).get(sys.argv[1], 0)
with open(os.environ["RESULTS"], "w") as f:
    for i in range(30):
        print(json.dumps({"split": ("in", "wide", "out")[i // 10], "success": i < good,
                          "seed": int(os.environ["SEED"]), "cube_xy_yaw": [0.2, i / 1000, 0]}), file=f)
PY
   rm "$RUN/serving" ;;
sources) echo "SCRIPTED SUCCESS 39/40"; echo x >"$W/scripted_annotated.hdf5" ;;
generate) echo x >"${GEN_OUT:-$W/mimic_wide.hdf5}" ;;
convert) mkdir -p "$2/train/meta"; echo {} >"$2/train/meta/relative_stats.json"; echo {} >"$2/train/meta/episodes.jsonl" ;;
smoke) echo SMOKE OK ;;
train) mkdir -p "$TRAIN_OUT/checkpoint-$STEPS" ;;
esac
'''
SMI = '#!/bin/sh\n[ -e "$RUN/serving" ] && echo 9000 || echo 100\n'
DF = '#!/bin/sh\nprintf "Avail\\n100G\\n"\n'


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("flock"), "needs ffmpeg and flock")
class Loop(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.run_dir, data, bin_ = root / "run", root / "data", root / "bin"
        (data / "ckpt/checkpoint-5000").mkdir(parents=True)
        (data / "mimic160.hdf5").write_text("x")
        bin_.mkdir()
        for path, text in ((bin_ / "nvidia-smi", SMI), (bin_ / "df", DF), (bin_ / "conda", "#!/bin/sh\n"),
                           (bin_ / "wide.sh", STUB)):
            path.write_text(text)
            path.chmod(0o755)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "DATA": str(data), "RUN": str(self.run_dir),
                    "SO101_WIDE": str(bin_ / "wide.sh"), "PORT": str(port), "WAIT_S": "0", "MIN_FREE_GB": "0",
                    "WAIT_PATTERN": "no-such-process-so101", "CUDA_VISIBLE_DEVICES": ""}

    def loop(self, scores, until="2099-01-01", **env):
        r = subprocess.run(["bash", str(GROOT / "so101_loop.sh"), "--until", until], text=True, capture_output=True,
                           env={**self.env, "SCORES": json.dumps(scores), **env}, timeout=300)
        return r.returncode, r.stdout + r.stderr

    def table(self):
        return {r["round"]: r for r in json.loads((self.run_dir / "rounds.json").read_text())}

    def test_success_targets_failures_and_reports_a_fresh_seed(self):
        code, out = self.loop({"r0": 3, "r1": 12, "r2": 30, "rfinal0": 28})
        self.assertEqual(code, 0, out)
        self.assertIn("FINISHED (success)", out)
        rows = self.table()
        self.assertEqual([rows[k]["total"] for k in ("0", "1", "2", "final0")], [3, 12, 30, 28])
        self.assertEqual((rows["2"]["seed"], rows["final0"]["seed"], rows["2"]["steps"]), (1000, 7777, 9000))
        self.assertEqual(len(json.loads((self.run_dir / "targets_r2.json").read_text())), 18)

    def test_plateau_then_best_checkpoint(self):
        code, out = self.loop({"r0": 3, "r1": 12, "r2": 12, "r3": 11})
        self.assertIn("FINISHED (plateau)", out)
        self.assertIn("ckpt_r2/checkpoint-2000", self.table()["final0"]["checkpoint"])

    def test_failed_stage_stops_and_resumes(self):
        code, out = self.loop({"r0": 3, "r1": 30}, FAIL_STAGE="train")
        self.assertNotEqual(code, 0)
        self.assertIn("stage train-r1 failed", out)
        code, out = self.loop({"r0": 3, "r1": 30})
        self.assertIn("FINISHED (success)", out)
        calls = (self.run_dir / "calls").read_text().splitlines()
        self.assertEqual([sum(c.startswith(s) for c in calls) for s in ("sources", "eval r0", "convert")], [1, 1, 1])

    def test_time_limit_scores_the_start_checkpoint_only(self):
        code, out = self.loop({"r0": 3}, until="2000-01-01")
        self.assertIn("FINISHED (time limit", out)
        self.assertNotIn("train", (self.run_dir / "calls").read_text())


class Rules(unittest.TestCase):
    def test_final_rows_never_drive_decisions(self):
        rows = [{"round": "0", "total": 3, "episodes": 30, "checkpoint": "a"},
                {"round": "final0", "total": 30, "episodes": 30, "checkpoint": "b"}]
        self.assertEqual((so101_rounds.decide(rows), so101_rounds.best(rows)), ("continue", "a"))

    def test_box_is_around_a_failure(self):
        b = so101_targeted.box([[0.2, 0.1]])
        self.assertAlmostEqual(sum(b["x"]) / 2, 0.2)
        self.assertAlmostEqual(b["y"][1] - b["y"][0], 2 * so101_targeted.SPREAD)


if __name__ == "__main__":
    unittest.main()
