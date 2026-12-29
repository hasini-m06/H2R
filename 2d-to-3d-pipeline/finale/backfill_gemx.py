"""Run the GEM-X mocap stage for every clip that has a source video but no GEM-X output.

Usage: python -m finale.backfill_gemx   (app env; each clip runs through pipeline.run_clip, same as an upload)
"""
from pathlib import Path

from . import pipeline

CLIPS = Path(__file__).resolve().parents[1] / "data" / "clips"


def main() -> None:
    for d in sorted(CLIPS.iterdir()):
        if not (d / "input" / "source.mp4").exists() or (d / "mocap" / "gemx" / "motion.pt").exists():
            continue
        print("backfill", d.name[:8], flush=True)
        try:
            pipeline.run_clip(d.name)
            print("  done", d.name[:8], pipeline.read_status(d.name).get("mocap", {}).get("state") if hasattr(pipeline, "read_status") else "", flush=True)
        except Exception as err:  # keep going; report each clip
            print("  error", d.name[:8], err, flush=True)


if __name__ == "__main__":
    main()
