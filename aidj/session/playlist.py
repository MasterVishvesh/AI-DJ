"""Load a playlist from a folder, an m3u file, or a text file of paths."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path

from aidj.ingest.loader import compute_file_hash
from aidj.schemas import SongProfile
from aidj.store.database import get_profile_by_hash

logger = logging.getLogger(__name__)

AUDIO_SUFFIXES = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"}
_HELPER_ENDINGS = (".beat-check.wav", ".grid-check.wav", ".instrumental.wav")


def load_playlist(source: str | Path) -> list[Path]:
    """Return audio paths from a folder, an m3u, or a text file.

    Missing files are logged and skipped. The same hash, and songs already
    grouped as near-duplicates, appear once.
    """
    path = Path(source)
    if path.is_dir():
        found = [
            item
            for item in path.rglob("*")
            if item.suffix.lower() in AUDIO_SUFFIXES and not _is_helper(item)
        ]
    elif path.suffix.lower() in {".m3u", ".m3u8", ".txt"}:
        found = _read_list(path)
    elif path.suffix.lower() in AUDIO_SUFFIXES and path.is_file():
        found = [path]
    else:
        logger.warning("playlist %s is not a folder or a list", path)
        return []
    return _dedupe(found)


def paths_in_file_order(source: str | Path) -> list[Path]:
    """Audio paths in the order they appear in an m3u or text file.

    A folder still uses the sorted playlist load. Missing files are skipped.
    """
    path = Path(source)
    if path.suffix.lower() in {".m3u", ".m3u8", ".txt"} and path.is_file():
        return _read_list(path)
    return load_playlist(path)


def profiles_in_file_order(source: str | Path) -> list[SongProfile]:
    """Profiles for ``source``, in file order. A path with no profile is skipped."""
    found: list[SongProfile] = []
    seen: set[str] = set()
    for path in paths_in_file_order(source):
        try:
            digest = compute_file_hash(path)
        except OSError as exc:
            logger.warning("could not read %s: %s", path, exc)
            continue
        profile = get_profile_by_hash(digest)
        if profile is None or profile.song_id in seen:
            continue
        seen.add(profile.song_id)
        found.append(profile)
    return found


def watch(
    source: str | Path,
    on_change: Callable[[list[Path], list[Path]], None],
    *,
    interval: float = 10.0,
    stop: threading.Event | None = None,
) -> threading.Thread:
    """Poll ``source`` and report paths that appeared or disappeared."""
    flag = stop or threading.Event()
    seen = {item.resolve() for item in load_playlist(source)}

    def _loop() -> None:
        while not flag.wait(interval):
            current = {item.resolve() for item in load_playlist(source)}
            added = sorted(current - seen, key=str)
            removed = sorted(seen - current, key=str)
            seen.clear()
            seen.update(current)
            if added or removed:
                logger.info("playlist added %s removed %s", len(added), len(removed))
                on_change(added, removed)

    thread = threading.Thread(target=_loop, name="playlist-watch", daemon=True)
    thread.start()
    return thread


def _read_list(path: Path) -> list[Path]:
    """One path per line. Comment lines and blank lines are ignored."""
    found: list[Path] = []
    text = path.read_text(encoding="utf-8")
    root = path.parent
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        candidate = Path(line)
        if not candidate.is_absolute():
            candidate = root / candidate
        if not candidate.is_file():
            logger.warning("playlist entry is missing: %s", candidate)
            continue
        if candidate.suffix.lower() not in AUDIO_SUFFIXES or _is_helper(candidate):
            continue
        found.append(candidate)
    return found


def _dedupe(paths: list[Path]) -> list[Path]:
    """Keep the first file for each hash and each stored duplicate group."""
    kept: list[Path] = []
    hashes: set[str] = set()
    groups: set[str] = set()
    for path in sorted(paths, key=lambda item: str(item).lower()):
        if not path.is_file():
            logger.warning("playlist file is missing: %s", path)
            continue
        try:
            digest = compute_file_hash(path)
        except OSError as exc:
            logger.warning("could not read %s: %s", path, exc)
            continue
        if digest in hashes:
            continue
        profile = get_profile_by_hash(digest)
        group = _group(profile)
        if group and group in groups:
            continue
        hashes.add(digest)
        if group:
            groups.add(group)
        kept.append(path)
    return kept


def _is_helper(path: Path) -> bool:
    """True for beat-check, grid-check, and instrumental files left beside the songs."""
    name = path.name.casefold()
    return any(name.endswith(ending) for ending in _HELPER_ENDINGS)


def _group(profile: SongProfile | None) -> str:
    """The near-duplicate group, or an empty string."""
    if profile is None or not profile.duplicate_group:
        return ""
    return profile.duplicate_group
