"""Drop stored analysis when a playlist file is gone.

The song id is the file hash. Data is removed only after no remaining
playlist file still has that hash.
"""

from __future__ import annotations

import logging
import shutil
import unicodedata
from pathlib import Path

from aidj.config import Settings, settings
from aidj.ingest.loader import compute_file_hash
from aidj.schemas import SongProfile
from aidj.session.playlist import load_playlist
from aidj.store.database import delete_profile, get_profile, list_songs
from aidj.store.play_windows import delete_windows
from aidj.store.vector_index import VectorIndex

logger = logging.getLogger(__name__)


def same_path(left: str | Path, right: str | Path) -> bool:
    """True when two paths name the same file, ignoring case."""
    first = Path(left)
    second = Path(right)
    if str(first).casefold() == str(second).casefold():
        return True
    try:
        return str(first.resolve()).casefold() == str(second.resolve()).casefold()
    except OSError:
        return False


def profile_for_path(
    path: str | Path,
    songs: list[SongProfile] | None = None,
) -> SongProfile | None:
    """Return the stored profile whose saved path matches ``path``."""
    pool = songs if songs is not None else list_songs()
    for song in pool:
        if same_path(song.file_path, path):
            return song
    name = unicodedata.normalize("NFC", Path(path).name).casefold()
    hits = [
        song
        for song in pool
        if unicodedata.normalize("NFC", Path(song.file_path).name).casefold() == name
    ]
    if len(hits) == 1:
        return hits[0]
    return None


def refresh_playlist_paths(source: str | Path, *, config: Settings | None = None) -> int:
    """Point stored profiles at the playlist file that still has the same hash."""
    from aidj.store.database import get_profile_by_hash, save_profile

    cfg = config or settings
    updated = 0
    for path in load_playlist(source):
        try:
            digest = compute_file_hash(path)
        except OSError:
            continue
        profile = get_profile_by_hash(digest, cfg.database_path)
        if profile is None or same_path(profile.file_path, path):
            continue
        save_profile(profile.model_copy(update={"file_path": str(path)}), cfg.database_path)
        updated += 1
    return updated


def playlist_hashes(source: str | Path | None) -> set[str]:
    """Hashes of audio files that are still in ``source``."""
    if not source:
        return set()
    found: set[str] = set()
    source_path = Path(source)
    paths = load_playlist(source_path, recursive=source_path.is_dir())
    for path in paths:
        try:
            found.add(compute_file_hash(path))
        except OSError:
            continue
    return found


def hash_still_in_playlist(file_hash: str, source: str | Path | None) -> bool:
    """True when another file in the playlist still has this hash."""
    return bool(file_hash) and file_hash in playlist_hashes(source)


def purge_song(
    song_id: str,
    file_hash: str = "",
    *,
    config: Settings | None = None,
) -> None:
    """Delete one song's profile, windows, embedding, cache wav, and stems."""
    cfg = config or settings
    profile = get_profile(song_id, cfg.database_path)
    digest = file_hash or (profile.file_hash if profile is not None else song_id)
    delete_profile(song_id, cfg.database_path)
    delete_windows(song_id, cfg.database_path)
    index = VectorIndex(cfg.data_dir / "embeddings").load()
    if index.remove(song_id):
        index.save()
    cache = cfg.cache_dir / f"{digest}.wav"
    if cache.is_file():
        cache.unlink()
    for folder in (cfg.stems_dir / song_id, cfg.stems_dir / digest):
        if folder.is_dir():
            shutil.rmtree(folder)
    logger.info("removed stored data for %s", song_id[:8])


def purge_missing_playlist_songs(
    source: str | Path,
    *,
    config: Settings | None = None,
) -> list[str]:
    """Delete stored songs whose playlist file is gone and whose hash is unused."""
    cfg = config or settings
    present = playlist_hashes(source)
    removed: list[str] = []
    for song in list_songs(cfg.database_path):
        path = Path(song.file_path)
        if path.is_file():
            continue
        if song.file_hash in present:
            continue
        purge_song(song.song_id, song.file_hash, config=cfg)
        removed.append(song.song_id)
    return removed
