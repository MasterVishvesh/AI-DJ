"""Zip one run folder without any audio."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

from aidj.logs.report import write_report


def pack_run(run_dir: Path) -> Path:
    """Write ``RUN_ID.zip`` next to the run folder and return its path."""
    folder = run_dir if run_dir.is_dir() else _find(run_dir)
    write_report(folder)
    destination = folder.parent / f"{folder.name}.zip"
    names = (
        "run_manifest.json",
        "events.jsonl",
        "plays.csv",
        "joins.csv",
        "perf.csv",
        "summary.md",
        "report.md",
        "chat.jsonl",
        "chat.md",
        "app.log",
    )
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            path = folder / name
            if path.is_file():
                archive.write(path, arcname=f"{folder.name}/{name}")
        for path in sorted(folder.glob("events-*.jsonl")):
            archive.write(path, arcname=f"{folder.name}/{path.name}")
        joins = folder / "joins"
        if joins.is_dir():
            for path in sorted(joins.glob("*.json")):
                archive.write(path, arcname=f"{folder.name}/joins/{path.name}")
    return destination


def main(argv: list[str] | None = None) -> int:
    """Zip ``RUN_ID``."""
    sys.stdout.reconfigure(encoding="utf-8")
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("usage: python -m aidj.logs.pack RUN_ID")
        return 2
    print(pack_run(_find(Path(args[0]))))
    return 0


def _find(run_dir: Path) -> Path:
    """The folder itself, or ``data/logs/RUN_ID``."""
    if run_dir.is_dir():
        return run_dir
    from aidj.config import settings

    nested = settings.data_dir / "logs" / run_dir.name
    return nested if nested.is_dir() else run_dir


if __name__ == "__main__":
    sys.exit(main())
