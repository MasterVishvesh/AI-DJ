"""Print one join dossier, and write a click clip when the songs are on disk."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from aidj.logs.pack import _find


def show_join(run_dir: Path, join_id: str) -> str:
    """The dossier as readable text. A clip is written when both songs load."""
    folder = _find(run_dir)
    path = folder / "joins" / f"{join_id}.json"
    if not path.is_file():
        return f"no dossier {path}"
    dossier = json.loads(path.read_text(encoding="utf-8"))
    lines = [
        f"{dossier.get('join_id')}  {dossier.get('title_a')} -> {dossier.get('title_b')}",
        f"move {dossier.get('move')}  {dossier.get('length_seconds')}s  "
        f"{dossier.get('tempo_mode')}  because {dossier.get('move_reason')}",
    ]
    pair = dossier.get("pair") or {}
    beats = dossier.get("beats") or {}
    lines.append(
        f"tempo ratio {pair.get('tempo_ratio')}  match {pair.get('match_quality')}  "
        f"lock {beats.get('lock_max_ms')} ms"
    )
    for label in ("a", "b"):
        side = dossier.get(label) or {}
        lines.append(
            f"{label} {side.get('file_start')}–{side.get('file_end')}  "
            f"bpm {side.get('local_bpm')}  vocals {side.get('vocals')}  "
            f"reliable {side.get('reliable')}"
        )
    clip = _clip(folder, dossier)
    if clip is not None:
        lines.append(f"clip {clip}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Print ``RUN_ID JOIN_ID``."""
    sys.stdout.reconfigure(encoding="utf-8")
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 2:
        print("usage: python -m aidj.logs.join RUN_ID JOIN_ID")
        return 2
    print(show_join(Path(args[0]), args[1]))
    return 0


def _clip(folder: Path, dossier: dict) -> Path | None:
    """Write the 40 s click file when both profiles can be loaded. Otherwise None."""
    try:
        from aidj.schemas import Play
        from aidj.store.database import get_profile
        from scripts.join_clicks import render_join_files
    except Exception:
        return None
    outgoing = get_profile(str(dossier.get("song_id_a", "")))
    incoming = get_profile(str(dossier.get("song_id_b", "")))
    if outgoing is None or incoming is None:
        return None
    side_a = dossier.get("a") or {}
    side_b = dossier.get("b") or {}
    out_play = Play(
        song_id=outgoing.song_id,
        window_start=float(side_a.get("file_start") or 0.0),
        window_end=float(side_a.get("file_end") or 0.0),
        planned_end=float(side_a.get("file_start") or 0.0),
        transition_seconds=float(dossier.get("length_seconds") or 0.0),
    )
    in_play = Play(
        song_id=incoming.song_id,
        window_start=float(side_b.get("file_start") or 0.0),
        window_end=float(side_b.get("file_end") or 0.0) + 30.0,
        main_start=float(side_b.get("file_end") or 0.0),
        entry_point=float(side_b.get("file_start") or 0.0),
        move=str(dossier.get("move") or ""),
        transition_seconds=float(dossier.get("length_seconds") or 0.0),
        stretch_incoming=float(side_b.get("stretch_start") or 1.0) - 1.0,
        stretch_outgoing=float(side_a.get("stretch_start") or 1.0) - 1.0,
    )
    try:
        _plain, clicks = render_join_files(
            outgoing,
            incoming,
            out_play,
            in_play,
            folder,
            str(dossier.get("join_id") or "join"),
        )
    except Exception:
        return None
    return clicks


if __name__ == "__main__":
    sys.exit(main())
