"""Bookkeeping of so101_loop.sh (stdlib only): scores, proof table, stop rules, failed positions.

  so101_rounds.py record RUN ROUND CKPT STEPS DEMOS RESULTS COMMIT   add a row to RUN/rounds.json + rounds.csv
  so101_rounds.py decide RUN          success | plateau | continue
  so101_rounds.py best RUN            checkpoint with the highest tuning score (latest wins ties)
  so101_rounds.py targets RUN OUT     failed cube positions of the last tuning round -> OUT (prints how many)
A ROUND that is not a number (final0, ...) is a fresh-seed report row: never used by decide, best or targets.
"""

import csv
import json
import os
import sys
from pathlib import Path

SPLITS = ("in", "wide", "out")
FIELDS = ["round", "checkpoint", "steps", "demos", "in", "wide", "out", "total", "episodes", "seed", "results",
          "commit"]


def load(run):
    path = Path(run) / "rounds.json"
    return json.loads(path.read_text()) if path.is_file() else []


def results(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def record(run, rnd, ckpt, steps, demos, path, commit):
    rows = results(path)
    row = {"round": rnd, "checkpoint": ckpt, "steps": int(steps), "demos": int(demos), "results": str(path),
           "commit": commit, "seed": rows[0]["seed"], "episodes": len(rows),
           **{s: sum(r["success"] for r in rows if r["split"] == s) for s in SPLITS}}
    row["total"] = sum(row[s] for s in SPLITS)
    table = load(run)
    done = next((r for r in table if r["round"] == rnd), None)
    if done:  # a resumed loop passes finished rounds again: keep their place and commit
        return done
    table.append(row)
    (Path(run) / "rounds.json").write_text(json.dumps(table, indent=1))
    with open(Path(run) / "rounds.csv", "w", newline="") as f:
        out = csv.DictWriter(f, FIELDS)
        out.writeheader()
        out.writerows(table)
    return row


def tuning(table):
    return [r for r in table if str(r["round"]).isdigit()]


def decide(table):
    rows = tuning(table)
    if not rows:
        return "continue"
    if rows[-1]["total"] == rows[-1]["episodes"]:
        return "success"
    best, stale = -1, 0
    for r in rows:
        stale = 0 if r["total"] > best else stale + 1
        best = max(best, r["total"])
    return "plateau" if stale >= 2 else "continue"


def best(table):
    return max(reversed(tuning(table)), key=lambda r: r["total"])["checkpoint"]


def targets(table, out_split=True):
    return [r["cube_xy_yaw"][:2] for r in results(tuning(table)[-1]["results"])
            if not r["success"] and (out_split or r["split"] != "out")]


if __name__ == "__main__":
    cmd, run, *rest = sys.argv[1:]
    if cmd == "record":
        r = record(run, *rest)
        print(f"round {r['round']}: in {r['in']} wide {r['wide']} out {r['out']} (of {r['episodes'] // 3} each)")
    elif cmd == "decide":
        print(decide(load(run)))
    elif cmd == "best":
        print(best(load(run)))
    elif cmd == "targets":
        found = targets(load(run), os.environ.get("TARGET_OUT", "1") == "1")
        Path(rest[0]).write_text(json.dumps(found))
        print(len(found))
    else:
        sys.exit(__doc__)
