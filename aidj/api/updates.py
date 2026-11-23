"""Small state messages for the control page.

The first message is the whole snapshot. Later messages carry only the fields
and queue rows that changed.
"""

from __future__ import annotations


def diff_update(
    previous: dict[str, object] | None,
    current: dict[str, object],
) -> dict[str, object]:
    """A full snapshot, or just the fields and queue rows that changed."""
    if previous is None:
        return {"full": True, **current}
    changed: dict[str, object] = {"full": False}
    for key, value in current.items():
        if key == "queue":
            continue
        if previous.get(key) != value:
            changed[key] = value
    upserts, removed = queue_delta(
        _rows(previous.get("queue")),
        _rows(current.get("queue")),
    )
    if upserts:
        changed["queue_upserts"] = upserts
    if removed:
        changed["queue_removed"] = removed
    return changed


def queue_delta(
    previous: list[dict[str, object]],
    current: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[str]]:
    """Rows that were added or edited, and the keys of rows that left."""
    before = {_row_key(item): item for item in previous}
    after = {_row_key(item): item for item in current}
    upserts = [item for key, item in after.items() if before.get(key) != item]
    removed = [key for key in before if key not in after]
    return upserts, removed


def _rows(value: object) -> list[dict[str, object]]:
    """Queue rows from a snapshot. Anything else is an empty list."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _row_key(item: dict[str, object]) -> str:
    """The stable name of one queue row."""
    song_id = item.get("song_id")
    if isinstance(song_id, str) and song_id:
        return song_id
    title = item.get("title")
    if isinstance(title, str) and title:
        return title
    return ""
