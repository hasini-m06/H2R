"""Shared test setup. Fake upload bytes are not real video, so the upload probe is stubbed out here.

The real probe is kept as pipeline._real_is_video; test_fixes_e2e.py checks it directly.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finale import pipeline  # noqa: E402

pipeline._real_is_video = pipeline._is_video
pipeline._real_normalize = pipeline._normalize


@pytest.fixture(autouse=True)
def _fake_video_probe(monkeypatch, tmp_path):
    import shutil
    monkeypatch.setattr(pipeline, "GPU_LOCK", tmp_path / "gpu.lock")  # never wait on the real GPU lock
    monkeypatch.setattr(pipeline, "_is_video", lambda path: True)
    # Fake bytes cannot be transcoded; the working copy is a plain copy in these tests.
    monkeypatch.setattr(pipeline, "_normalize", lambda src, out: shutil.copyfile(src, out) and out)
