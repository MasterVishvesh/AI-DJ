"""SQLite store for song profiles. Uses the standard-library sqlite3 module."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from aidj.config import settings
from aidj.schemas import SongProfile

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS songs (
    song_id TEXT PRIMARY KEY,
    file_hash TEXT NOT NULL UNIQUE,
    bpm REAL,
    camelot_code TEXT,
    profile_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_songs_bpm ON songs (bpm);
CREATE INDEX IF NOT EXISTS idx_songs_camelot ON songs (camelot_code);
CREATE TABLE IF NOT EXISTS play_windows (
    window_id INTEGER PRIMARY KEY AUTOINCREMENT,
    song_id TEXT NOT NULL,
    entry_point REAL,
    main_start REAL,
    preferred_end REAL,
    max_end REAL,
    skip_from REAL,
    skip_to REAL,
    skips_json TEXT NOT NULL DEFAULT '[]',
    entry_type TEXT NOT NULL,
    exit_type TEXT NOT NULL,
    notes TEXT NOT NULL,
    source TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_play_windows_song ON play_windows (song_id);
CREATE TABLE IF NOT EXISTS transition_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL,
    from_song TEXT NOT NULL,
    to_song TEXT NOT NULL,
    rating INTEGER,
    tags TEXT NOT NULL,
    note TEXT NOT NULL,
    features_json TEXT NOT NULL
);
"""


def _resolve_path(database_path: Path | None) -> Path:
    """Return the requested database path, or the path from settings."""
    if database_path is None:
        return settings.database_path
    return database_path


@contextmanager
def _connect(database_path: Path | None) -> Iterator[sqlite3.Connection]:
    """Open the database, create the table when missing, and close on exit."""
    path = _resolve_path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        connection.row_factory = sqlite3.Row
        connection.executescript(_SCHEMA)
        columns = {row[1] for row in connection.execute("PRAGMA table_info(songs)")}
        if "status" not in columns:
            connection.execute("ALTER TABLE songs ADD COLUMN status TEXT NOT NULL DEFAULT ''")
        yield connection
        connection.commit()
    finally:
        connection.close()


def save_profile(profile: SongProfile, database_path: Path | None = None) -> None:
    """Insert the profile, or replace the row when the song id already exists."""
    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO songs (song_id, file_hash, bpm, camelot_code, profile_json, status)
            VALUES (:song_id, :file_hash, :bpm, :camelot_code, :profile_json, :status)
            ON CONFLICT(song_id) DO UPDATE SET
                file_hash = excluded.file_hash,
                bpm = excluded.bpm,
                camelot_code = excluded.camelot_code,
                profile_json = excluded.profile_json,
                status = excluded.status
            """,
            {
                "song_id": profile.song_id,
                "file_hash": profile.file_hash,
                "bpm": profile.bpm,
                "camelot_code": profile.camelot_code,
                "profile_json": profile.to_json(),
                "status": profile.status,
            },
        )
    logger.info("saved profile %s", profile.song_id)


def get_profile(song_id: str, database_path: Path | None = None) -> SongProfile | None:
    """Return the profile for this song id, or None when it is not stored."""
    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT profile_json FROM songs WHERE song_id = ?",
            (song_id,),
        ).fetchone()
    if row is None:
        return None
    return SongProfile.from_json(row["profile_json"])


def get_profile_by_hash(file_hash: str, database_path: Path | None = None) -> SongProfile | None:
    """Return the profile whose file hash matches, or None."""
    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT profile_json FROM songs WHERE file_hash = ?",
            (file_hash,),
        ).fetchone()
    if row is None:
        return None
    return SongProfile.from_json(row["profile_json"])


def list_songs(database_path: Path | None = None) -> list[SongProfile]:
    """Return every stored profile, ordered by song id."""
    with _connect(database_path) as connection:
        rows = connection.execute(
            "SELECT profile_json FROM songs ORDER BY song_id"
        ).fetchall()
    return [SongProfile.from_json(row["profile_json"]) for row in rows]


def delete_profile(song_id: str, database_path: Path | None = None) -> None:
    """Remove one song row. Missing ids are ignored."""
    with _connect(database_path) as connection:
        connection.execute("DELETE FROM songs WHERE song_id = ?", (song_id,))
    logger.info("deleted profile %s", song_id)
