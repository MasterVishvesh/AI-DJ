"""Write ``report.md`` for one run folder."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from aidj.logs.record import is_risky
from aidj.logs.writer import SCHEMA_VERSION


def write_report(run_dir: Path) -> Path:
    """Build ``report.md`` from the run folder and return its path."""
    folder = _folder(run_dir)
    manifest = _read_json(folder / "run_manifest.json")
    plays = _read_csv(folder / "plays.csv")
    joins = _read_csv(folder / "joins.csv")
    events = _read_events(folder)
    lines = [
        f"# {folder.name}",
        "",
        f"Schema {manifest.get('schema_version', SCHEMA_VERSION)}. "
        f"Mode {manifest.get('mode', '')}. Seed {manifest.get('seed', '')}.",
        "",
        "## Timeline",
        "",
        "| mix | song | window | entry | exit | solo |",
        "|---|---|---|---|---|---|",
    ]
    for row in plays:
        lines.append(
            "| {mix} | {title} | {window} | {entry} | {exit} | {solo} |".format(
                mix=_mix(row),
                title=row.get("title", ""),
                window=row.get("window_id", ""),
                entry=row.get("entry_point_clock", ""),
                exit=row.get("exit_clock", ""),
                solo=row.get("solo_seconds", ""),
            )
        )
    lines.extend(["", "## Joins", ""])
    lines.append(
        "| mix | A exit | B entry | move | length | tempo | BPMs | lock | vocals | reason |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    dossiers = _dossiers(folder)
    for row in joins:
        dossier = dossiers.get(row.get("join_id", ""), {})
        side_a = dossier.get("a") or {}
        side_b = dossier.get("b") or {}
        pair = dossier.get("pair") or {}
        beats = dossier.get("beats") or {}
        lines.append(
            "| {mix} | {a} {exit} | {b} {entry} | {move} | {length} | {ratio} | "
            "{bpm_a}/{bpm_b} | {lock} | {vocals} | {reason} |".format(
                mix=row.get("join_id", ""),
                a=row.get("title_a", ""),
                exit=_clock(side_a.get("file_end")),
                b=row.get("title_b", ""),
                entry=_clock(side_b.get("file_start")),
                move=row.get("move", ""),
                length=row.get("length_seconds", ""),
                ratio=pair.get("tempo_ratio", row.get("tempo_ratio", "")),
                bpm_a=side_a.get("local_bpm", ""),
                bpm_b=side_b.get("local_bpm", ""),
                lock=beats.get("lock_max_ms", row.get("beat_lock_max_ms", "")),
                vocals=row.get("vocals", ""),
                reason=row.get("move_reason", ""),
            )
        )
    risky = [row for row in joins if is_risky(row)]
    lines.extend(["", "## Risky joins", ""])
    if not risky:
        lines.append("None.")
    for row in risky:
        lines.append(
            f"- {row.get('join_id')} {row.get('title_a')} into {row.get('title_b')} "
            f"{row.get('move')} {row.get('length_seconds')}s {row.get('downgrade_reason')}"
        )
    lines.extend(["", "## Fallbacks, underruns, warnings", ""])
    flags = [
        event
        for event in events
        if str(event.get("ev", "")).startswith(("player.", "warn.", "error."))
        or event.get("lvl") in {"WARNING", "ERROR"}
    ]
    if not flags:
        lines.append("None.")
    for event in flags:
        lines.append(f"- {event.get('ts')} {event.get('ev')} {event.get('data', {})}")
    lines.extend(["", "## Jobs", ""])
    job_names = {"stems.job", "analysis.stage", "song.status"}
    jobs = [event for event in events if event.get("ev") in job_names]
    if not jobs:
        lines.append("None.")
    for event in jobs:
        lines.append(f"- {event.get('ev')} {event.get('data', {})}")
    settings_text = json.dumps(manifest.get("settings", {}), indent=2)
    lines.extend(["", "## Settings", "", "```json", settings_text, "```", ""])
    path = folder / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    """Write the report for ``RUN_ID``."""
    sys.stdout.reconfigure(encoding="utf-8")
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("usage: python -m aidj.logs.report RUN_ID")
        return 2
    path = write_report(Path(args[0]))
    print(path)
    return 0


def _folder(run_dir: Path) -> Path:
    """A run folder, or ``data/logs/RUN_ID`` when only the id is given."""
    if run_dir.is_dir():
        return run_dir
    from aidj.config import settings

    nested = settings.data_dir / "logs" / run_dir.name
    return nested if nested.is_dir() else run_dir


def _read_json(path: Path) -> dict[str, Any]:
    """JSON object, or an empty object when the file is missing."""
    if not path.is_file():
        return {}
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def _read_csv(path: Path) -> list[dict[str, str]]:
    """CSV rows. An empty list when the file is missing."""
    import csv

    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_events(folder: Path) -> list[dict[str, Any]]:
    """Every event line, including rotated files."""
    paths = sorted(folder.glob("events*.jsonl"))
    events: list[dict[str, Any]] = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                events.append(item)
    return events


def _dossiers(folder: Path) -> dict[str, dict[str, Any]]:
    """Join id to dossier."""
    found: dict[str, dict[str, Any]] = {}
    for path in (folder / "joins").glob("*.json") if (folder / "joins").is_dir() else []:
        loaded = _read_json(path)
        join_id = str(loaded.get("join_id") or path.stem)
        found[join_id] = loaded
    return found


def _mix(row: dict[str, str]) -> str:
    """The master time a play starts, or a dash."""
    value = row.get("mix_t_start") or ""
    if not value:
        return "—"
    try:
        return _clock(float(value))
    except ValueError:
        return value


def _clock(value: object) -> str:
    """Seconds as m:ss. A missing value is a dash."""
    if value is None or value == "":
        return "—"
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return str(value)
    whole = max(0, int(round(seconds)))
    return f"{whole // 60}:{whole % 60:02d}"


if __name__ == "__main__":
    sys.exit(main())
