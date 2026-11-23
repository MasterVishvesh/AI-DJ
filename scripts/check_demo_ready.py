"""Print whether every demo song has stems and a play window."""

from __future__ import annotations

import sys
from pathlib import Path

from aidj.analyzer.window_options import window_options
from aidj.schemas import SongProfile
from aidj.session.playlist import profiles_in_file_order
from aidj.session.stem_queue import demo_playlist_path, stems_ready


def inspect_song(song: SongProfile) -> dict[str, object]:
    """One demo song: status, stems, grid, and whether a window was found."""
    return {
        "title": Path(song.file_path).name,
        "status": song.status or "",
        "stems": stems_ready(song),
        "beat_quality": song.beat_quality,
        "usable": bool(song.has_usable_grid),
        "windows": bool(window_options(song)),
    }


def report_lines(rows: list[dict[str, object]]) -> list[str]:
    """One line per song. The last line is READY, or the list of what is missing."""
    lines: list[str] = []
    missing: list[str] = []
    for row in rows:
        title = str(row["title"])
        stems = bool(row["stems"])
        windows = bool(row["windows"])
        usable = "yes" if row["usable"] else "no"
        lines.append(
            f"{title}  status {row['status']}  stems {'yes' if stems else 'no'}  "
            f"beat_quality {row['beat_quality']}  usable {usable}  "
            f"window {'yes' if windows else 'no'}"
        )
        gaps = []
        if not stems:
            gaps.append("stems")
        if not windows:
            gaps.append("window")
        if gaps:
            missing.append(f"{title} ({', '.join(gaps)})")
    if rows and not missing:
        lines.append("READY")
    else:
        detail = "; ".join(missing) if missing else "no songs"
        lines.append(f"missing: {detail}")
    return lines


def main(argv: list[str] | None = None) -> int:
    """Check ``data/output/demo.m3u``. Exit 0 only when every song is ready."""
    sys.stdout.reconfigure(encoding="utf-8")
    source = demo_playlist_path() if not argv else Path(argv[0])
    lines = report_lines([inspect_song(song) for song in profiles_in_file_order(source)])
    print("\n".join(lines))
    return 0 if lines[-1] == "READY" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
