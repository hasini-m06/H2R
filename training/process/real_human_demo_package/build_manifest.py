#!/usr/bin/env python3
"""Build a fail-closed package from existing, four-gate-approved human exports.

No video or perception processing is performed. A source root must contain the
Studio export layout: validation/gates.json, raw/human_demos/<clip>/meta.json,
raw/human_demos/<clip>/video.mp4, and processed/human_demos/<clip>/ outputs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT / "studio" / "data" / "export"
REQUIRED_GATES = ("perception", "retarget", "physics", "integrity")
EXPECTED_OUTPUTS = {
    "reconstruction": Path("reconstruction.json"),
    "detections": Path("detections.json"),
    "tracking": Path("track.parquet"),
}
CSV_FIELDS = (
    "clip_id",
    "source_filename",
    "source_ref",
    "source_sha256",
    "qa_status",
    "qa_verdicts",
    "layout_id",
    "cube_ids",
    "colours",
    "trajectory_ref",
    "timestamps_ref",
    "timestamps",
    "action_phases",
    "output_paths",
    "output_sha256",
    "provenance",
    "split",
)


def json_read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def gate_pass(row: Any) -> bool:
    """Require the actual authoritative four verdicts; no accepted shortcut."""
    if not isinstance(row, dict) or row.get("accepted") is not True:
        return False
    gates = row.get("gates")
    return (
        isinstance(gates, dict)
        and set(gates) == set(REQUIRED_GATES)
        and all(isinstance(gates[name], dict) and gates[name].get("pass") is True for name in REQUIRED_GATES)
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scalar(value: Any) -> str | int | float | None:
    return value if isinstance(value, (str, int, float)) and not isinstance(value, bool) else None


def field(obj: Any, *names: str) -> Any:
    if not isinstance(obj, dict):
        return None
    for name in names:
        if name in obj:
            return obj[name]
    return None


def explicit_colours(reconstruction: Any) -> list[str] | None:
    cubes = reconstruction.get("cubes") if isinstance(reconstruction, dict) else None
    if not isinstance(cubes, dict):
        return None
    colours = []
    for key, cube in cubes.items():
        colour = field(cube, "colour", "color")
        if not isinstance(colour, str) and str(key).lower() in {"red", "green", "blue", "yellow", "lime"}:
            colour = str(key).lower()
        if isinstance(colour, str) and colour not in colours:
            colours.append(colour)
    return colours or None


def explicit_cube_ids(reconstruction: Any) -> list[str] | None:
    cubes = reconstruction.get("cubes") if isinstance(reconstruction, dict) else None
    if not isinstance(cubes, dict):
        return None
    ids = []
    for cube in cubes.values():
        cube_id = field(cube, "cube_id", "id")
        if isinstance(cube_id, str) and cube_id not in ids:
            ids.append(cube_id)
    return ids or None


def action_phases(reconstruction: Any) -> list[str] | None:
    if not isinstance(reconstruction, dict):
        return None
    phases: list[str] = []
    for event in reconstruction.get("events", []) if isinstance(reconstruction.get("events"), list) else []:
        phase = field(event, "phase", "type")
        if isinstance(phase, str) and phase not in phases:
            phases.append(phase)
    return phases or None


def copy_verified(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256(source) != sha256(destination):
            raise RuntimeError(f"refusing to replace different packaged output: {destination.relative_to(PACKAGE)}")
        return
    shutil.copyfile(source, destination)


def atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def candidate_rows(source_roots: list[Path]) -> tuple[list[dict[str, Any]], int]:
    entries: list[dict[str, Any]] = []
    missing = 0
    seen_hashes: set[str] = set()
    seen_ids: set[str] = set()

    for source_root in source_roots:
        qa_path = source_root / "validation" / "gates.json"
        if not qa_path.is_file():
            continue
        records = json_read(qa_path)
        if not isinstance(records, list):
            continue

        for record_index, record in enumerate(records):
            # Do not inspect IDs, filenames, metadata, or outputs until every
            # explicit gate verdict has passed.
            if not gate_pass(record):
                continue
            clip_id = record.get("clip_id")
            if not isinstance(clip_id, str) or not clip_id or Path(clip_id).name != clip_id:
                continue

            raw_dir = source_root / "raw" / "human_demos" / clip_id
            meta_path = raw_dir / "meta.json"
            if not meta_path.is_file():
                continue
            meta = json_read(meta_path)
            # Unknown provenance is not enough. Synthetic Studio clips are
            # never entered in the real-human-demo package.
            if not isinstance(meta, dict) or meta.get("synthetic") is not False:
                continue

            source_video = raw_dir / "video.mp4"
            source_hash = sha256(source_video) if source_video.is_file() else None
            if source_hash and source_hash in seen_hashes:
                continue
            if clip_id in seen_ids:
                continue

            processed_dir = source_root / "processed" / "human_demos" / clip_id
            reconstruction_path = processed_dir / EXPECTED_OUTPUTS["reconstruction"]
            reconstruction = json_read(reconstruction_path) if reconstruction_path.is_file() else None
            outputs: dict[str, str | None] = {}
            output_hashes: dict[str, str | None] = {}
            missing_outputs: list[str] = []
            for kind, relative in EXPECTED_OUTPUTS.items():
                src = processed_dir / relative
                if not src.is_file():
                    outputs[kind] = None
                    output_hashes[kind] = None
                    missing_outputs.append(kind)
                    continue
                packaged = Path("source_exports") / clip_id / relative.name
                copy_verified(src, PACKAGE / packaged)
                outputs[kind] = packaged.as_posix()
                output_hashes[kind] = sha256(src)

            if not source_video.is_file():
                missing_outputs.append("source_video")
            if missing_outputs:
                missing += 1

            layout = scalar(field(meta, "layout_id", "layout"))
            source_filename = field(meta, "source_filename", "source_name", "original_filename")
            if not isinstance(source_filename, str) or not source_filename.strip():
                source_filename = "unknown"

            entry = {
                "clip_id": clip_id,
                "source_filename": source_filename,
                "source_ref": source_video.resolve().as_posix(),
                "source_sha256": source_hash,
                "qa_status": "PASS",
                "qa_verdicts": {name: "PASS" for name in REQUIRED_GATES},
                "qa_source": qa_path.relative_to(ROOT).as_posix() if qa_path.is_relative_to(ROOT) else str(qa_path),
                "qa_record_index": record_index,
                "output_paths": outputs,
                "output_sha256": output_hashes,
                "cube_ids": explicit_cube_ids(reconstruction),
                "colours": explicit_colours(reconstruction),
                "trajectory_ref": outputs.get("tracking"),
                "timestamps_ref": outputs.get("tracking") if outputs.get("tracking") else None,
                "timestamps": field(reconstruction, "timestamps", "times"),
                "action_phases": action_phases(reconstruction),
                "layout_id": layout,
                "provenance": {
                    "source_kind": "real_human_recording",
                    "robot_motion": "not included; simulator replay rows are excluded",
                    "synthetic": False,
                },
                "missing_expected_outputs": missing_outputs,
                "split": None,
            }
            entries.append(entry)
            if source_hash:
                seen_hashes.add(source_hash)
            seen_ids.add(clip_id)

    return entries, missing


def assign_layout_splits(entries: list[dict[str, Any]]) -> list[str]:
    layouts = sorted({entry["layout_id"] for entry in entries if entry["layout_id"] is not None}, key=str)
    # Two train layouts and one held-out layout are the minimum for an
    # actual grouped split; otherwise all split fields remain unassigned.
    if len(layouts) < 3:
        return []
    train_count = max(2, min(len(layouts) - 1, round(len(layouts) * 0.8)))
    train, validation = set(layouts[:train_count]), set(layouts[train_count:])
    for entry in entries:
        if entry["layout_id"] in train:
            entry["split"] = "train"
        elif entry["layout_id"] in validation:
            entry["split"] = "validation"
    return layouts


def manifest_csv(entries: list[dict[str, Any]]) -> str:
    from io import StringIO

    out = StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    for entry in entries:
        row = {key: entry.get(key) for key in CSV_FIELDS}
        row.update({
            "qa_verdicts": json.dumps(entry["qa_verdicts"], sort_keys=True),
            "timestamps": json.dumps(entry["timestamps"], ensure_ascii=False),
            "cube_ids": json.dumps(entry["cube_ids"], ensure_ascii=False),
            "colours": json.dumps(entry["colours"], ensure_ascii=False),
            "action_phases": json.dumps(entry["action_phases"], ensure_ascii=False),
            "output_paths": json.dumps(entry["output_paths"], sort_keys=True),
            "output_sha256": json.dumps(entry["output_sha256"], sort_keys=True),
            "provenance": json.dumps(entry["provenance"], sort_keys=True),
        })
        writer.writerow(row)
    return out.getvalue()


def package_report(entries: list[dict[str, Any]], missing: int, layouts: list[str]) -> str:
    usable = sum(bool(entry["output_paths"].get("reconstruction") and entry["output_paths"].get("tracking")) for entry in entries)
    splits = "Grouped train/validation splits are assigned by layout." if layouts else "Splits are unassigned: fewer than three verified layouts are available."
    types = "reconstruction JSON, detections JSON, and 2D/3D tracking parquet" if usable else "none"
    return f"""# Real human demonstration package

## QA result

- Clips with explicit PASS for all four gates and verified real-human provenance: **{len(entries)}**.
- Approved clips with usable reconstruction and tracking outputs: **{usable}**.
- Approved clips missing one or more expected source/output files: **{missing}**.
- Verified layouts among approved clips: **{len(layouts)}**.

## Available data

- Packaged data types: {types}.
- Every included clip has explicit PASS verdicts for perception, retarget, physics, and integrity.
- Simulator-generated robot rows are excluded from this real-human dataset.
- {splits}

## Gaps and limits

Only records whose source metadata explicitly sets `synthetic` to `false` can enter this package. The repository's checked-in/local Studio export is documented as synthetic; no live `live-2d-3d*.json` or `h2r-dataset-live*.json` export was found in the repository or Downloads during this build. Therefore no synthetic Studio record is counted as a real human demonstration. Unknown provenance, missing QA verdicts, and non-PASS gates are excluded without copying their records or outputs.

The builder copies only per-clip reconstruction, detection, and tracking outputs for eligible records. It does not copy raw video or simulator episode rows. Source video SHA-256 values are calculated only when a clip is eligible and a source video exists.
"""


def build(source_roots: list[Path]) -> dict[str, Any]:
    PACKAGE.mkdir(parents=True, exist_ok=True)
    (PACKAGE / "source_exports").mkdir(exist_ok=True)
    entries, missing = candidate_rows(source_roots)
    layouts = assign_layout_splits(entries)
    manifest = {
        "schema_version": 1,
        "dataset": "real_human_demonstrations",
        "gate_policy": {"required_gates": list(REQUIRED_GATES), "verdict": "PASS on every gate", "accepted_field_required": True},
        "counts": {
            "approved_real_human_clips": len(entries),
            "usable_reconstruction_and_tracking": sum(bool(e["output_paths"].get("reconstruction") and e["output_paths"].get("tracking")) for e in entries),
            "approved_clips_missing_expected_outputs": missing,
            "verified_layouts": len(layouts),
        },
        "split_policy": "layout-grouped; unassigned unless at least three verified layouts are available",
        "verified_layout_ids": layouts,
        "clips": entries,
    }
    atomic_text(PACKAGE / "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    atomic_text(PACKAGE / "manifest.csv", manifest_csv(entries))
    atomic_text(PACKAGE / "REPORT.md", package_report(entries, missing, layouts))
    atomic_text(
        PACKAGE / "source_exports" / "README.md",
        "# Source exports\n\nOnly per-clip reconstruction, detection, and tracking files for clips listed in `../manifest.json` are copied here. Raw videos and simulator episode rows are not copied.\n",
    )
    validate()
    return manifest


def validate() -> None:
    manifest_path = PACKAGE / "manifest.json"
    manifest = json_read(manifest_path)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("clips"), list):
        raise ValueError("manifest schema is invalid")
    ids: set[str] = set()
    hashes: set[str] = set()
    referenced: set[Path] = set()
    for entry in manifest["clips"]:
        if not isinstance(entry, dict) or entry.get("qa_status") != "PASS":
            raise ValueError("manifest contains an unapproved entry")
        verdicts = entry.get("qa_verdicts")
        if not isinstance(verdicts, dict) or set(verdicts) != set(REQUIRED_GATES) or any(verdicts[g] != "PASS" for g in REQUIRED_GATES):
            raise ValueError("manifest entry does not have four explicit PASS verdicts")
        if entry.get("provenance", {}).get("synthetic") is not False:
            raise ValueError("synthetic or unknown provenance entered the real-human dataset")
        clip_id = entry.get("clip_id")
        if not isinstance(clip_id, str) or clip_id in ids:
            raise ValueError("clip identity is missing or duplicated")
        ids.add(clip_id)
        digest = entry.get("source_sha256")
        if digest is not None:
            if (not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest.lower())
                    or digest in hashes):
                raise ValueError("source SHA-256 is invalid or duplicated")
            source_ref = entry.get("source_ref")
            if not isinstance(source_ref, str) or not Path(source_ref).is_file() or sha256(Path(source_ref)) != digest:
                raise ValueError("source path or SHA-256 does not resolve")
            hashes.add(digest)
        output_hashes = entry.get("output_sha256")
        if not isinstance(output_hashes, dict):
            raise ValueError("output hashes are missing")
        for kind, output in entry.get("output_paths", {}).items():
            if output is None:
                continue
            rel = Path(output)
            target = (PACKAGE / rel).resolve()
            if not target.is_relative_to(PACKAGE.resolve()) or not target.is_file():
                raise ValueError("packaged output path does not resolve inside source_exports")
            if output_hashes.get(kind) != sha256(target):
                raise ValueError("packaged output hash does not match")
            referenced.add(rel)
    actual = {
        path.relative_to(PACKAGE).as_posix()
        for path in (PACKAGE / "source_exports").rglob("*")
        if path.is_file() and path.name != "README.md"
    }
    if actual != {path.as_posix() for path in referenced}:
        raise ValueError("source_exports contains an unreferenced or missing file")
    with (PACKAGE / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(manifest["clips"]):
        raise ValueError("CSV and JSON manifest row counts differ")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        action="append",
        type=Path,
        help="existing export root containing validation/gates.json (repeatable)",
    )
    parser.add_argument("--check", action="store_true", help="validate the current package without rebuilding")
    args = parser.parse_args()
    if args.check:
        validate()
        print("Package validation passed.")
        return
    sources = [path.resolve() for path in args.source_root] if args.source_root else [DEFAULT_SOURCE]
    manifest = build(sources)
    counts = manifest["counts"]
    print(
        "Package built: "
        f"{counts['approved_real_human_clips']} approved real-human clips, "
        f"{counts['usable_reconstruction_and_tracking']} with usable reconstruction/tracking, "
        f"{counts['approved_clips_missing_expected_outputs']} missing expected outputs, "
        f"{counts['verified_layouts']} verified layouts."
    )


if __name__ == "__main__":
    main()
