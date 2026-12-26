"""Each script's own self-test, in a subprocess: exit status AND its final OK line."""
import importlib.util
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROOT = ROOT.parent / "robotics"  # same default as groot/
GROOT_PY = Path(os.environ.get("GROOT_PYTHON", GROOT / "groot-n16-venv/bin/python"))
GROOT_REPO = Path(os.environ.get("GROOT_REPO", GROOT / "Isaac-GR00T"))
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}


def has(python, modules):
    code = f"import {','.join(modules)}"
    return subprocess.run([python, "-c", code], env=ENV, capture_output=True).returncode == 0


class SelfTests(unittest.TestCase):
    def run_script(self, script, ok, *args, modules=(), tools=(), python=sys.executable):
        for tool in tools:
            if not shutil.which(tool):
                self.skipTest(f"{tool} not on PATH")
        missing = [m for m in modules if not importlib.util.find_spec(m)]
        if missing and python == sys.executable:
            self.skipTest(f"missing in {python}: {', '.join(missing)}")
        path = ROOT / script
        r = subprocess.run([python, path.name, *args], cwd=path.parent, env=ENV, text=True,
                           capture_output=True, timeout=600)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-4000:])
        self.assertIn(ok, r.stdout)

    def converter(self, script, modules=("numpy", "pandas", "pyarrow", "scipy"), fallback=GROOT_PY, **kw):
        """isaac62 has no pandas; fall back to the GR00T venv, which train.sh uses for these."""
        python = sys.executable
        if not has(python, modules):
            if not (fallback.is_file() and has(fallback, modules)):
                self.skipTest(f"need {', '.join(modules)}: not in {python} nor {fallback}")
            python = str(fallback)
            print(f"[{python}] ", end="", file=sys.stderr, flush=True)
        self.run_script(script, "self-test OK", "--self-test", python=python, **kw)

    def test_bc(self):
        self.run_script("sim/bc.py", "bc self-test OK", "--self-test", modules=("numpy", "torch"))

    def test_perception(self):
        self.run_script("sim/perception.py", "self-test passed", modules=("numpy", "cv2"))

    def test_recorder(self):
        self.run_script("sim/recorder.py", "recorder self-test OK", modules=("numpy",), tools=("ffmpeg",))

    def test_gallery(self):
        self.run_script("tools/gallery.py", "gallery self-test OK", "--self-test")

    def test_augment(self):
        self.run_script("tools/augment.py", "augment self-test OK", "--self-test", modules=("numpy", "cv2"))

    def test_to_lerobot(self):
        self.converter("groot/to_lerobot.py", tools=("ffmpeg",))

    def test_g1_sort_config(self):
        if not (GROOT_PY.is_file() and GROOT_REPO.is_dir()):
            self.skipTest(f"needs {GROOT_PY} and {GROOT_REPO}")
        self.run_script("groot/g1_sort_config.py", "self-test OK", "--self-test", python=str(GROOT_PY))

    def test_validate_dataset(self):
        self.converter("groot/validate_dataset.py", tools=("ffmpeg", "ffprobe"))

    def test_so101_to_lerobot(self):
        self.converter("groot/so101_to_lerobot.py", modules=("numpy", "h5py", "pyarrow"), tools=("ffmpeg",),
                       fallback=Path(os.environ.get("CODERED_PYTHON", "")))  # Isaac python: the one with h5py

    def test_eval_metrics(self):
        self.run_script("groot/eval_metrics.py", "self-test OK", "--self-test")

    def test_so101_eval_layouts(self):
        self.run_script("groot/so101_eval.py", "self-test OK", "--self-test")

    def test_policy_client(self):
        # GROOT_PYLIBS may be built for another Python version, so use the GR00T python if ours lacks zmq/msgpack
        python = sys.executable
        if not has(python, ("zmq", "msgpack")):
            python = str(GROOT_PY)
        for path in (GROOT_PY, GROOT_REPO):
            if not path.exists():
                self.skipTest(f"{path} not found (fake GR00T server needs it)")
        self.run_script("groot/policy_client.py", "self-test OK", "--self-test", modules=("numpy", "scipy"),
                        python=python)
