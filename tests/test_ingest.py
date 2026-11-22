"""Acceptance checks for ingestion and the song-profile store."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import soundfile

from aidj.config import Settings
from aidj.ingest.loader import compute_file_hash, ingest
from aidj.schemas import DeckState, MixPlan, SongProfile, TempoStrategy, TransitionType
from aidj.store.database import get_profile, list_songs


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


def _write_sine(path: Path, seconds: float = 5.0, sample_rate: int = 44100) -> None:
    """Write a 440 Hz sine. Five seconds is long enough for a LUFS meter."""
    frames = int(seconds * sample_rate)
    times = np.arange(frames, dtype=np.float32) / sample_rate
    tone = (0.2 * np.sin(2.0 * np.pi * 440.0 * times)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(path, tone, sample_rate)


def test_ingest_sine_caches_and_round_trips_profile(tmp_path: Path) -> None:
    """A synthetic file hashes stably, caches, hits the loudness target, and reloads."""
    source = tmp_path / "tone.wav"
    _write_sine(source)
    config = _settings(tmp_path)

    first_hash = compute_file_hash(source)
    assert first_hash == hashlib.sha256(source.read_bytes()).hexdigest()
    assert compute_file_hash(source) == first_hash

    result = ingest(source, config)
    cache_path = config.cache_dir / f"{first_hash}.wav"

    assert result.song_id == first_hash
    assert result.profile.file_hash == first_hash
    assert cache_path.is_file()
    assert result.profile.loudness_lufs == pytest.approx(config.target_loudness_lufs, abs=0.5)
    assert result.profile.duration == 5.0
    assert result.profile.bpm is None
    assert result.profile.beat_times == []

    loaded = get_profile(result.song_id, config.database_path)
    assert loaded == result.profile


def test_ingesting_the_same_file_twice_does_not_duplicate(tmp_path: Path) -> None:
    """The second ingest keeps the original song id and a single database row."""
    source = tmp_path / "tone.wav"
    _write_sine(source)
    config = _settings(tmp_path)

    first = ingest(source, config)
    second = ingest(source, config)

    assert second.song_id == first.song_id
    stored = list_songs(config.database_path)
    assert len(stored) == 1
    assert stored[0].song_id == first.song_id


def test_contracts_round_trip_through_json() -> None:
    """Song, mix, and deck objects survive to_json / from_json, including tuples."""
    profile = SongProfile(song_id="abc", file_path="song.wav", file_hash="abc", duration=5.0)
    assert SongProfile.from_json(profile.to_json()) == profile

    plan = MixPlan(
        from_song="abc",
        to_song="def",
        mix_out_time=30.0,
        mix_in_time=0.0,
        duration_bars=16,
        tempo_strategy=TempoStrategy.half_time,
        transition_type=TransitionType.bass_swap,
        automation={"gain_a": [(0.0, 1.0), (8.0, 0.0)]},
    )
    restored = MixPlan.from_json(plan.to_json())
    assert restored == plan
    assert restored.automation["gain_a"][0] == (0.0, 1.0)

    deck = DeckState(
        song_id="abc",
        position=1.5,
        tempo_ratio=1.0,
        gains={"deck": 0.8},
        active_effects=["filter"],
    )
    assert DeckState.from_json(deck.to_json()) == deck
