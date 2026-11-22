"""Ratings and notes for rendered transitions. A second rating keeps its own row."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from aidj.analyzer.transition_map import FEATURE_KEYS, features_json
from aidj.store.database import _connect

_CSV_FIELDS = (
    "id",
    "created_at",
    "source",
    "rating",
    "tags",
    "note",
    *FEATURE_KEYS,
)


@dataclass(frozen=True)
class TransitionRating:
    """One saved listen, including an earlier seed label."""

    id: int
    created_at: str
    source: str
    from_song: str
    to_song: str
    rating: int | None
    tags: list[str]
    note: str
    features: dict[str, object]


def save_rating(
    features: dict[str, object],
    *,
    tags: list[str],
    note: str = "",
    rating: int | None = None,
    source: str = "user",
    database_path: Path | None = None,
) -> TransitionRating:
    """Insert one rating row. Calling this twice stores two rows."""
    if rating is not None and not 1 <= rating <= 5:
        raise ValueError("rating must be from 1 to 5")
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    from_song = str(features.get("from_song", ""))
    to_song = str(features.get("to_song", ""))
    payload = features_json(features)
    with _connect(database_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO transition_log (
                created_at, source, from_song, to_song, rating, tags, note, features_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (created, source, from_song, to_song, rating, json.dumps(tags), note, payload),
        )
        row_id = int(cursor.lastrowid or 0)
    return TransitionRating(
        id=row_id,
        created_at=created,
        source=source,
        from_song=from_song,
        to_song=to_song,
        rating=rating,
        tags=list(tags),
        note=note,
        features=dict(features),
    )


def list_ratings(database_path: Path | None = None) -> list[TransitionRating]:
    """Return every rating, oldest first."""
    with _connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT id, created_at, source, from_song, to_song, rating, tags, note, features_json
            FROM transition_log
            ORDER BY id
            """
        ).fetchall()
    return [_row(row) for row in rows]


def export_csv(destination: Path, database_path: Path | None = None) -> Path:
    """Write every rating, with the feature fields expanded into columns."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    ratings = list_ratings(database_path)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for rating in ratings:
            row: dict[str, object] = {
                "id": rating.id,
                "created_at": rating.created_at,
                "source": rating.source,
                "rating": "" if rating.rating is None else rating.rating,
                "tags": ",".join(rating.tags),
                "note": rating.note,
            }
            for key in FEATURE_KEYS:
                value = rating.features.get(key)
                if isinstance(value, (dict, list)):
                    row[key] = json.dumps(value, sort_keys=True)
                elif value is None:
                    row[key] = ""
                else:
                    row[key] = value
            writer.writerow(row)
    return destination


def _row(row: object) -> TransitionRating:
    """Build a rating from one SQLite row."""
    features = json.loads(str(row["features_json"]))  # type: ignore[index]
    rating = row["rating"]  # type: ignore[index]
    return TransitionRating(
        id=int(row["id"]),  # type: ignore[index]
        created_at=str(row["created_at"]),  # type: ignore[index]
        source=str(row["source"]),  # type: ignore[index]
        from_song=str(row["from_song"]),  # type: ignore[index]
        to_song=str(row["to_song"]),  # type: ignore[index]
        rating=None if rating is None else int(rating),
        tags=list(json.loads(str(row["tags"]))),  # type: ignore[index]
        note=str(row["note"]),  # type: ignore[index]
        features=features if isinstance(features, dict) else {},
    )
