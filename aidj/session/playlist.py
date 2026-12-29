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


def load_playlist(source: str | Path, *, recursive: bool = False) -> list[Path]:
    """Return audio paths from a folder, an m3u, or a text file.

    A folder load uses only the files sitting in that folder. Subfolders stay
    out of the automatic set unless ``recursive`` is true. Missing files are
    logged and skipped. The same hash, and songs already grouped as
    near-duplicates, appear once.
    """
    return [item for item, _digest in load_playlist_hashes(source, recursive=recursive)]


def load_playlist_hashes(
    source: str | Path, *, recursive: bool = False
) -> list[tuple[Path, str]]:
    """The same songs as ``load_playlist``, each paired with its file hash."""
    path = Path(source)
    if path.is_dir():
        found = _audio_files(path, recursive=recursive)
    elif path.suffix.lower() in {".m3u", ".m3u8", ".txt"}:
        found = _read_list(path)
    elif path.suffix.lower() in AUDIO_SUFFIXES and path.is_file():
        found = [path]
    else:
        logger.warning("playlist %s is not a folder or a list", path)
        return []
    hashes: dict[Path, str] = {}
    kept = _dedupe(found, hashes)
    return [(item, hashes[item]) for item in kept]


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
    extra_paths: Callable[[], list[Path]] | None = None,
) -> threading.Thread:
    """Poll ``source`` and report paths that appeared or disappeared.

    ``extra_paths`` are session files, such as songs added from a subfolder.
    They are watched for deletion. A new top-level file is still reported as added.
    """
    flag = stop or threading.Event()
    seen = _watched_paths(source, extra_paths)

    def _loop() -> None:
        while not flag.wait(interval):
            current = _watched_paths(source, extra_paths)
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


def _watched_paths(
    source: str | Path,
    extra_paths: Callable[[], list[Path]] | None,
) -> set[Path]:
    """Top-level playlist files, plus any session files that still exist."""
    found = {item.resolve() for item in load_playlist(source)}
    if extra_paths is None:
        return found
    for item in extra_paths():
        if item.is_file():
            found.add(item.resolve())
    return found


def subfolder_songs(source: str | Path) -> list[dict[str, str]]:
    """Songs in folders under ``source``, grouped by that subfolder name.

    Top-level playlist files are left out. The same recording appears once.
    """
    root = Path(source)
    if not root.is_dir():
        return []
    top = {path.resolve() for path in load_playlist(root)}
    found: list[dict[str, str]] = []
    seen: set[str] = set()
    for path in _dedupe(_audio_files(root, recursive=True)):
        resolved = path.resolve()
        if resolved in top or resolved.parent == root.resolve():
            continue
        try:
            digest = compute_file_hash(path)
        except OSError:
            continue
        if digest in seen:
            continue
        seen.add(digest)
        folder = str(resolved.parent.relative_to(root.resolve())).replace("\\", "/")
        found.append(
            {
                "path": str(path),
                "title": path.name,
                "folder": folder,
                "song_id": digest,
            }
        )
    return found


def _audio_files(folder: Path, *, recursive: bool) -> list[Path]:
    """Audio files in ``folder``, and in its subfolders when ``recursive`` is true."""
    items = folder.rglob("*") if recursive else folder.iterdir()
    return [
        item
        for item in items
        if item.is_file() and item.suffix.lower() in AUDIO_SUFFIXES and not _is_helper(item)
    ]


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


def _dedupe(paths: list[Path], found: dict[Path, str] | None = None) -> list[Path]:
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
        if found is not None:
            found[path] = digest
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
