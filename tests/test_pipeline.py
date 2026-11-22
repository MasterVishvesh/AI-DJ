"""The analysis pipeline stores profiles and can find similar songs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile

from aidj.config import Settings
from aidj.pipeline import analyze_folder, analyze_song
from aidj.store.database import get_profile
from aidj.store.vector_index import VectorIndex


def _settings(tmp_path: Path) -> Settings:
    """Settings that keep the test database and cache inside tmp_path."""
    data = tmp_path / "data"
    return Settings(
        data_dir=data,
        raw_tracks_dir=data / "raw_tracks",
        cache_dir=data / "cache",
        stems_dir=data / "stems",
        database_path=data / "features.db",
    )


def _write_tone(path: Path, frequency: float) -> None:
    """Write a five-second tone. That length is enough for the loudness meter."""
    sample_rate = 22050
    frames = 5 * sample_rate
    times = np.arange(frames, dtype=np.float32) / sample_rate
    tone = (0.2 * np.sin(2.0 * np.pi * frequency * times)).astype(np.float32)
    soundfile.write(path, tone, sample_rate)


class _CountingBackend:
    """Records how many times the pipeline asks for an embedding."""

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Return a fixed unit vector and count the call."""
        self.calls += 1
        return np.array([1.0, 0.0], dtype=np.float64)


def test_pipeline_stores_profiles_and_finds_neighbours(tmp_path: Path) -> None:
    """Three synthetic songs land in the database and the index can search them."""
    folder = tmp_path / "songs"
    folder.mkdir()
    for name, frequency in (("low.wav", 110.0), ("mid.wav", 440.0), ("high.wav", 880.0)):
        _write_tone(folder / name, frequency)
    config = _settings(tmp_path)
    index = VectorIndex(config.data_dir / "embeddings")

    profiles = analyze_folder(
        folder,
        stems=False,
        embedding_backend="mfcc",
        beat_backend="librosa",
        config=config,
        index=index,
    )

    assert len(profiles) == 3
    assert all(profile.embedding for profile in profiles)
    for profile in profiles:
        stored = get_profile(profile.song_id, config.database_path)
        assert stored is not None
        assert stored.embedding == profile.embedding
    reloaded = VectorIndex(config.data_dir / "embeddings").load()
    neighbours = reloaded.search(profiles[0].embedding, k=2, exclude_ids={profiles[0].song_id})
    assert len(neighbours) == 2
    assert {song_id for song_id, _score in neighbours} == {profiles[1].song_id, profiles[2].song_id}
    assert all(-1.0 <= score <= 1.0 for _song_id, score in neighbours)


def test_second_analyze_does_not_recompute_the_embedding(tmp_path: Path) -> None:
    """A finished song is returned from the database. ``force`` embeds it again."""
    source = tmp_path / "tone.wav"
    _write_tone(source, 440.0)
    config = _settings(tmp_path)
    backend = _CountingBackend()
    options = {
        "stems": False,
        "embedding_backend": backend,
        "beat_backend": "librosa",
        "config": config,
        "index": VectorIndex(config.data_dir / "embeddings"),
    }

    analyze_song(source, **options)
    analyze_song(source, **options)
    assert backend.calls == 1

    analyze_song(source, force=True, **options)
    assert backend.calls == 2
