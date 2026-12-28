"""Missing playlist files drop their stored analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile

from aidj.config import Settings
from aidj.ingest.loader import compute_file_hash
from aidj.live.player import LivePlayer
from aidj.schemas import SongProfile, TimeSpan
from aidj.store.cleanup import purge_missing_playlist_songs, purge_song
from aidj.store.database import get_profile, save_profile
from aidj.store.vector_index import VectorIndex


def _settings(tmp_path: Path) -> Settings:
    """Settings that keep every stored file inside ``tmp_path``."""
    data = tmp_path / "data"
    return Settings(
        data_dir=data,
        raw_tracks_dir=data / "raw_tracks",
        cache_dir=data / "cache",
        stems_dir=data / "stems",
        database_path=data / "features.db",
    )


def _write_tone(path: Path, frequency: float = 220.0) -> None:
    """Write a short wav the playlist loader will accept."""
    sample_rate = 8000
    times = np.arange(sample_rate, dtype=np.float32) / sample_rate
    soundfile.write(path, 0.1 * np.sin(2.0 * np.pi * frequency * times), sample_rate)


def _store_song(cfg: Settings, path: Path) -> SongProfile:
    """Save one profile, embedding, cache wav, and stem folder for ``path``."""
    digest = compute_file_hash(path)
    profile = SongProfile(
        song_id=digest,
        file_path=str(path),
        file_hash=digest,
        duration=1.0,
        bpm=120.0,
        embedding=[1.0, 0.0],
        status="ready_fast",
    )
    save_profile(profile, cfg.database_path)
    index = VectorIndex(cfg.data_dir / "embeddings")
    index.add(digest, np.array([1.0, 0.0]))
    index.save()
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    (cfg.cache_dir / f"{digest}.wav").write_bytes(b"cache")
    stem = cfg.stems_dir / digest
    stem.mkdir(parents=True, exist_ok=True)
    (stem / "vocals.flac").write_bytes(b"stem")
    return profile


def test_purge_song_removes_profile_embedding_cache_and_stems(tmp_path: Path) -> None:
    """One missing song loses every stored artifact."""
    cfg = _settings(tmp_path)
    song = tmp_path / "gone.wav"
    _write_tone(song)
    profile = _store_song(cfg, song)
    purge_song(profile.song_id, profile.file_hash, config=cfg)
    assert get_profile(profile.song_id, cfg.database_path) is None
    index = VectorIndex(cfg.data_dir / "embeddings").load()
    assert profile.song_id not in index.ids
    assert not (cfg.cache_dir / f"{profile.file_hash}.wav").exists()
    assert not (cfg.stems_dir / profile.song_id).exists()


def test_startup_purge_keeps_a_song_whose_hash_is_still_in_the_playlist(tmp_path: Path) -> None:
    """A stale stored path is kept when the same recording is still in the folder."""
    cfg = _settings(tmp_path)
    folder = tmp_path / "playlist"
    folder.mkdir()
    song = folder / "kept.wav"
    _write_tone(song)
    profile = _store_song(cfg, song)
    moved = folder / "renamed.wav"
    song.replace(moved)
    save_profile(profile.model_copy(update={"file_path": str(song)}), cfg.database_path)
    dropped = purge_missing_playlist_songs(folder, config=cfg)
    assert dropped == []
    assert get_profile(profile.song_id, cfg.database_path) is not None


def test_startup_purge_drops_a_song_that_left_the_playlist(tmp_path: Path) -> None:
    """A deleted playlist file removes the stored song."""
    cfg = _settings(tmp_path)
    folder = tmp_path / "playlist"
    folder.mkdir()
    song = folder / "gone.wav"
    _write_tone(song)
    profile = _store_song(cfg, song)
    song.unlink()
    dropped = purge_missing_playlist_songs(folder, config=cfg)
    assert dropped == [profile.song_id]
    assert get_profile(profile.song_id, cfg.database_path) is None


def test_forget_file_purges_a_song_that_is_not_playing(tmp_path: Path, monkeypatch) -> None:
    """Deleting a waiting playlist file removes it from the set and the store."""
    cfg = _settings(tmp_path)
    folder = tmp_path / "playlist"
    folder.mkdir()
    first = folder / "one.wav"
    second = folder / "two.wav"
    _write_tone(first, 220.0)
    _write_tone(second, 330.0)
    kept = _store_song(cfg, first)
    gone = _store_song(cfg, second)
    monkeypatch.setattr("aidj.store.cleanup.settings", cfg)
    monkeypatch.setattr(
        "aidj.live.player.purge_song",
        lambda song_id, file_hash="": purge_song(song_id, file_hash, config=cfg),
    )
    monkeypatch.setattr(
        "aidj.live.player.get_profile_by_hash",
        lambda digest: get_profile(digest, cfg.database_path),
    )
    songs = [
        kept.model_copy(
            update={
                "downbeat_times": [0.0, 2.0],
                "grid_reliable_regions": [TimeSpan(start=0.0, end=1.0, local_bpm=120.0)],
            }
        ),
        gone,
    ]
    player = LivePlayer(songs, seed=1, sample_rate=8000, audio_for={kept.song_id: np.zeros(8000)})
    player.playlist_path = str(folder)
    player._remember_playlist_files()
    second.unlink()
    player.forget_file(second)
    assert gone.song_id not in player.library
    assert get_profile(gone.song_id, cfg.database_path) is None
    assert kept.song_id in player.library
