#!/usr/bin/env python3
"""One static HTML page from real artifacts (stdlib only). Missing data says "not run yet".

python3 tools/showcase.py --data /path/to/data     # writes <data>/showcase/index.html
"""
import argparse
import base64
import hashlib
import html
import json
import re
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NOT_RUN = "<p class=missing>not run yet</p>"
# {path under data/: sha256}. Add an entry only after looking at that exact file: no faces, no hands or bodies.
# Empty: every human-demo preview checked so far shows part of a person.
REVIEWED = {}
SIM_IMAGES = sorted((REPO / "docs/evidence/so101_arm/scene_samples").glob("*.png"))  # rendered, no people
esc = html.escape


def markdown(path):
    """Headings, tables, lists and paragraphs: what our docs use."""
    if not path.is_file():
        return NOT_RUN

    def inline(s):
        s = re.sub(r"`([^`]*)`", r"<code>\1</code>", esc(s))
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        return re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)

    out = []
    for block in re.split(r"\n\s*\n", path.read_text()):
        lines = block.strip().splitlines()
        while lines and lines[0].startswith("#"):
            out.append(f"<h3>{inline(lines.pop(0).lstrip('# '))}</h3>")
        if not lines:
            continue
        if lines[0].startswith("|"):
            rows = [[inline(c.strip()) for c in ln.strip().strip("|").split("|")]
                    for ln in lines if not re.fullmatch(r"[|\s:-]+", ln)]
            out.append(table(rows[0], rows[1:]))
        elif lines[0].startswith("- "):
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in "\n".join(lines)[2:].split("\n- ")) + "</ul>")
        else:
            out.append(f"<p>{inline(' '.join(lines))}</p>")
    return "".join(out)


def table(head, rows):
    """Cells must already be escaped."""
    tr = lambda cells, tag: "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"
    return f"<div class=scroll><table>{tr(head, 'th')}{''.join(tr(r, 'td') for r in rows)}</table></div>"


def records(rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    return table([esc(k) for k in keys],
                 [[esc(v if isinstance(v := r.get(k, ""), str) else json.dumps(v)) for k in keys] for r in rows])


def parse_log(text):
    """[(step, loss)], last step, total. The loss dicts carry no step: use the progress bar just before each."""
    points, step, total = [], 0, 0
    for m in re.finditer(r"(\d+)/(\d+) \[|\{'loss': ([\d.eE+-]+),", text):
        if m[3]:
            points.append((step, float(m[3])))
        else:
            step, total = int(m[1]), int(m[2])
    return points, step, total


def loss_chart(log):
    if not log.is_file():
        return NOT_RUN
    points, step, total = parse_log(log.read_text(errors="replace"))
    if not points:
        return NOT_RUN
    w, h, pad = 720, 260, 45
    top, last = max(v for _, v in points), max(step, 1)
    xy = " ".join(f"{pad + s / last * (w - pad - 10):.1f},{h - pad - v / top * (h - pad - 10):.1f}" for s, v in points)
    state = "complete" if step >= total else "in progress, not a final result"
    return (f"<p>Step {step} of {total} ({state}). Last logged loss {points[-1][1]:.4f}.</p>"
            f"<svg viewBox='0 0 {w} {h}' role=img aria-label='training loss against step'>"
            f"<path d='M{pad} 10V{h - pad}H{w - 10}' fill=none stroke=currentColor opacity=.4 />"
            f"<polyline points='{xy}' fill=none stroke='#2a78d6' stroke-width=2 />"
            f"<g fill=currentColor font-size=12><text x=4 y=18>{top:.2f}</text><text x=20 y={h - pad}>0</text>"
            f"<text x={pad} y={h - 25}>0</text><text x={w - 10} y={h - 25} text-anchor=end>{step}</text>"
            f"<text x={w / 2} y={h - 8} text-anchor=middle>training step (y: loss)</text></g></svg>")


def load_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def video_task(data):
    root = data / "processed/video_task"
    accepted, rejected = load_json(root / "demo_layouts.json"), load_json(root / "rejected.json")
    if accepted is None or rejected is None:
        return NOT_RUN
    accepted = accepted["layouts"]
    out = (f"<p><b>{len(accepted)}</b> clips accepted, <b>{len(rejected)}</b> rejected, "
           f"of {len(accepted) + len(rejected)}. No ground truth; not the same as sim success.</p>")
    if accepted:
        out += "<p>Accepted: " + esc(", ".join(v["clip_id"] for v in accepted.values())) + "</p>"
    return out + (records(rejected) if rejected else "")


def experts(data):
    out = ""
    for path in sorted({*(REPO / "docs/evidence").rglob("*expert*.json"), *data.rglob("*expert_*.json")}):
        rows = load_json(path)
        if not isinstance(rows, list) or not rows:
            continue
        keys = ("seed", "task", "cubes_correct", "cubes_present", "success", "attempts")
        got, n = sum(r.get("cubes_correct", 0) for r in rows), sum(r.get("cubes_present", 0) for r in rows)
        out += (f"<h3>{esc(path.name)}</h3><p>{sum(bool(r.get('success')) for r in rows)} of {len(rows)} full sorts, "
                f"{got} of {n} cubes. Scripted expert, not a trained policy.</p>"
                + records([{k: r[k] for k in keys if k in r} for r in rows]))
    return out or NOT_RUN


def evals(data):
    out = "<h3>SO-101</h3>"
    path = data / "so101/eval_results.jsonl"
    rows = []
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass  # half-written last line
    rows = [r for r in rows if isinstance(r, dict)]
    out += records(rows) if rows else NOT_RUN
    out += "<h3>G1 (run1)</h3>"
    found = {}
    for p in sorted((data / "g1/run1/eval").rglob("*.json")):
        if isinstance(ep := load_json(p), dict):
            found.setdefault(str(p.parent.relative_to(data)), []).append(ep)
    return out + ("".join(f"<h4>{esc(k)}</h4>{records(v)}" for k, v in found.items()) or NOT_RUN)


def images(data):
    def img(path, caption):
        src = base64.b64encode(path.read_bytes()).decode()
        return f"<figure><img alt='{esc(caption)}' src='data:image/png;base64,{src}'><figcaption>{esc(caption)}</figcaption></figure>"

    out = "".join(
        img(data / rel, f"Human demo, top view, start and end with detected cubes ({Path(rel).stem})")
        for rel, sha in REVIEWED.items()
        if (data / rel).is_file() and hashlib.sha256((data / rel).read_bytes()).hexdigest() == sha)
    out += "".join(img(p, f"Simulation render, SO-101 reference scene: {p.stem}") for p in SIM_IMAGES)
    return out or NOT_RUN


def build(data):
    sections = [
        ("Journey", markdown(REPO / "docs/JOURNEY.md")),
        ("Training loss (SO-101 GR00T fine-tune)", loss_chart(data / "so101/train.log")),
        ("Human video to task", video_task(data)),
        ("Simulation expert", experts(data)),
        ("Trained-policy evaluation", evals(data)),
        ("Pictures", images(data)),
        ("Health check", markdown(REPO / "docs/STATUS.md")),
        ("Judge questions", markdown(REPO / "docs/JUDGE_QA.md")),
    ]
    return (
        "<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
        "<title>CODE RED VORTEX</title><style>:root{color-scheme:light dark}body{font:16px/1.5 system-ui,sans-serif;"
        "max-width:900px;margin:auto;padding:16px}table{border-collapse:collapse;font-size:14px}td,th{border:1px solid #8886;"
        "padding:4px 8px;text-align:left;vertical-align:top}.scroll{overflow-x:auto}img,svg{max-width:100%}"
        "figure{margin:16px 0}.missing{font-style:italic;opacity:.7}code{overflow-wrap:anywhere}</style>"
        f"<h1>CODE RED VORTEX (PS-02)</h1><p>Generated {time.strftime('%Y-%m-%d %H:%M')} from files on disk.</p>"
        + "".join(f"<h2>{esc(t)}</h2>{body}" for t, body in sections))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=REPO / "data")
    ap.add_argument("--out", type=Path, help="default: <data>/showcase/index.html")
    args = ap.parse_args()
    if not args.data.is_dir():
        ap.error(f"no data folder: {args.data}")
    out = args.out or args.data / "showcase/index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(args.data), encoding="utf-8")
    print(out)
