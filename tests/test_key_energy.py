"""Acceptance checks for key detection and the energy curve."""

from __future__ import annotations

import numpy as np

from aidj.analyzer.energy import analyze_energy, measure_energy
from aidj.analyzer.key_detector import (
    _KEY_NAMES,
    CAMELOT_BY_KEY,
    analyze_key,
    camelot_distance,
    detect_key,
)
from aidj.schemas import SongProfile


def _profile() -> SongProfile:
    """A profile with no analysis yet."""
    return SongProfile(song_id="tone", file_path="tone.wav", file_hash="tone")


def _c_major_chord(seconds: float = 10.0, sr: int = 22050) -> np.ndarray:
    """C, E, and G as steady sines. C major's relative minor is A minor."""
    times = np.arange(int(seconds * sr), dtype=np.float32) / sr
    tones = [261.6256, 329.6276, 391.9954]
    chord = sum(np.sin(2.0 * np.pi * freq * times) for freq in tones)
    return (chord / len(tones)).astype(np.float32)


def test_c_major_chord_is_c_major_or_a_minor() -> None:
    """A C major chord is accepted as C major (8B) or its relative A minor (8A)."""
    estimate = detect_key(_c_major_chord(), 22050)
    assert (estimate.key, estimate.camelot_code) in {("C major", "8B"), ("A minor", "8A")}
    assert 0.0 <= estimate.confidence <= 1.0

    profile = analyze_key(_c_major_chord(), 22050, _profile())
    assert profile.key == estimate.key
    assert profile.camelot_code == estimate.camelot_code
    assert profile.beat_times == []


def test_camelot_table_has_all_24_keys() -> None:
    """Every major and minor key has one Camelot code, and none are repeated."""
    assert len(CAMELOT_BY_KEY) == 24
    assert len(set(CAMELOT_BY_KEY.values())) == 24
    assert set(_KEY_NAMES.values()) == set(CAMELOT_BY_KEY)
    assert CAMELOT_BY_KEY["C major"] == "8B"
    assert CAMELOT_BY_KEY["A minor"] == "8A"


def test_camelot_distance_same_code_and_wheel_wrap() -> None:
    """The same code is a perfect match, and 12A sits next to 1A."""
    assert camelot_distance("8A", "8A") == 1.0
    assert camelot_distance("12A", "1A") == 0.8
    assert camelot_distance("8A", "8B") == 0.8
    assert camelot_distance("8A", "9A") == 0.8


def test_rising_signal_has_a_rising_energy_curve() -> None:
    """A tone that gets louder produces an energy curve that rises."""
    sr = 22050
    frames = sr * 8
    ramp = np.linspace(0.05, 1.0, frames, dtype=np.float32)
    tone = np.sin(2.0 * np.pi * 110.0 * np.arange(frames) / sr).astype(np.float32)
    audio = ramp * tone

    estimate = measure_energy(audio, sr)
    curve = np.asarray(estimate.energy_curve)
    assert curve[-1] > curve[0]
    assert float(np.mean(np.diff(curve))) > 0
    assert float(np.min(curve)) >= 0.0
    assert float(np.max(curve)) <= 1.0
    assert len(estimate.bass_energy_curve) == len(estimate.energy_curve)

    profile = analyze_energy(audio, sr, _profile())
    assert profile.energy_curve == estimate.energy_curve
