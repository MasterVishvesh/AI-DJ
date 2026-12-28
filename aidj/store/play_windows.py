"""Hand-checked play windows. A song may have several, and may be played again.

Nothing here stops the same song from returning later in a set, or from using
a different window the second time. Rows are added, not replaced.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from aidj.store.database import _connect

ENTRY_TYPES = ("intro_entry", "mid_entry")
EXIT_TYPES = ("vocal_phrase_end", "break_start", "other")


@dataclass(frozen=True)
class PlayWindowRow:
    """One stored window. ``entry_point`` is when the song is first heard.

    ``main_start`` is when it takes over after the intro. Those two times are
    allowed to differ. ``skips`` are instrumental jumps inside this window.
    """

    window_id: int
    song_id: str
    entry_point: float | None
    main_start: float | None
    preferred_end: float | None
    max_end: float | None
    skips: list[tuple[float, float]]
    entry_type: str
    exit_type: str
    notes: str
    source: str


def save_window(
    song_id: str,
    *,
    entry_point: float | None = None,
    main_start: float | None = None,
    preferred_end: float | None = None,
    max_end: float | None = None,
    skips: list[tuple[float, float]] | None = None,
    entry_type: str = "intro_entry",
    exit_type: str = "other",
    notes: str = "",
    source: str = "user",
    database_path: Path | None = None,
) -> PlayWindowRow:
    """Insert one window. A second call for the same song stores a second row."""
    if entry_type not in ENTRY_TYPES:
        raise ValueError(f"entry_type must be one of {ENTRY_TYPES}")
    if exit_type not in EXIT_TYPES:
        raise ValueError(f"exit_type must be one of {EXIT_TYPES}")
    regions = [(float(start), float(end)) for start, end in (skips or [])]
    first_from = regions[0][0] if regions else None
    first_to = regions[0][1] if regions else None
    payload = json.dumps(regions)
    with _connect(database_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO play_windows (
                song_id, entry_point, main_start, preferred_end, max_end,
                skip_from, skip_to, skips_json, entry_type, exit_type, notes, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                song_id,
                entry_point,
                main_start,
                preferred_end,
                max_end,
                first_from,
                first_to,
                payload,
                entry_type,
                exit_type,
                notes,
                source,
            ),
        )
        window_id = int(cursor.lastrowid or 0)
    return PlayWindowRow(
        window_id=window_id,
        song_id=song_id,
        entry_point=entry_point,
        main_start=main_start,
        preferred_end=preferred_end,
        max_end=max_end,
        skips=regions,
        entry_type=entry_type,
        exit_type=exit_type,
        notes=notes,
        source=source,
    )


def delete_windows(song_id: str, database_path: Path | None = None) -> None:
    """Remove every stored window for ``song_id``."""
    with _connect(database_path) as connection:
        connection.execute("DELETE FROM play_windows WHERE song_id = ?", (song_id,))


def list_windows(
    song_id: str | None = None,
    database_path: Path | None = None,
) -> list[PlayWindowRow]:
    """Return every window, or the windows for one song. Oldest first."""
    with _connect(database_path) as connection:
        if song_id is None:
            rows = connection.execute(
                """
                SELECT window_id, song_id, entry_point, main_start, preferred_end, max_end,
                       skip_from, skip_to, skips_json, entry_type, exit_type, notes, source
                FROM play_windows
                ORDER BY window_id
                """
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT window_id, song_id, entry_point, main_start, preferred_end, max_end,
                       skip_from, skip_to, skips_json, entry_type, exit_type, notes, source
                FROM play_windows
                WHERE song_id = ?
                ORDER BY window_id
                """,
                (song_id,),
            ).fetchall()
    return [_row(row) for row in rows]


def _row(row: sqlite3.Row) -> PlayWindowRow:
    """Build a window from one SQLite row, including every skip region."""
    raw = json.loads(row["skips_json"] or "[]")
    skips = [(float(start), float(end)) for start, end in raw]
    if not skips and row["skip_from"] is not None and row["skip_to"] is not None:
        skips = [(float(row["skip_from"]), float(row["skip_to"]))]
    return PlayWindowRow(
        window_id=int(row["window_id"]),
        song_id=str(row["song_id"]),
        entry_point=_optional(row["entry_point"]),
        main_start=_optional(row["main_start"]),
        preferred_end=_optional(row["preferred_end"]),
        max_end=_optional(row["max_end"]),
        skips=skips,
        entry_type=str(row["entry_type"]),
        exit_type=str(row["exit_type"]),
        notes=str(row["notes"]),
        source=str(row["source"]),
    )


def _optional(value: object) -> float | None:
    """Return a float, or None when the column is empty."""
    if value is None:
        return None
    return float(value)
