"""Acceptance checks for beat, downbeat, and tempo analysis."""

from __future__ import annotations

import numpy as np
import pytest

from aidj.analyzer.beat_tracker import (
    BackendUnavailable,
    LibrosaBackend,
    analyze_beats,
    build_tempo_candidates,
    get_backend,
)
from aidj.schemas import SongProfile


def _click_track(
    bpm: float = 120.0,
    seconds: float = 30.0,
    sr: int = 44100,
) -> tuple[np.ndarray, list[float]]:
    """Return a click track and the true click times."""
    interval = 60.0 / bpm
    frames = int(seconds * sr)
    audio = np.zeros(frames, dtype=np.float32)
    times = np.arange(0.0, seconds - 0.05, interval)
    for beat_time in times:
        audio[int(round(float(beat_time) * sr))] = 1.0
    return audio, [float(value) for value in times]


def _profile() -> SongProfile:
    """A profile with no analysis yet."""
    return SongProfile(song_id="clicks", file_path="clicks.wav", file_hash="clicks")


def test_librosa_tracks_a_120_bpm_click_track() -> None:
    """Beats land on the clicks, BPM is 120 or its octave, and bars are four beats."""
    audio, truth = _click_track()
    profile = analyze_beats(audio, 44100, _profile(), backend="librosa")

    assert profile.bpm is not None
    assert any(abs(profile.bpm - target) / target <= 0.02 for target in (60.0, 120.0, 240.0))
    assert profile.beat_times
    detected = np.asarray(profile.beat_times)
    truth_array = np.asarray(truth)
    matched = sum(float(np.min(np.abs(truth_array - beat))) <= 0.05 for beat in detected)
    assert matched / len(detected) >= 0.9

    assert len(profile.downbeat_times) >= 4
    beat_gap = float(np.median(np.diff(detected)))
    bar_gap = float(np.median(np.diff(profile.downbeat_times)))
    assert bar_gap == pytest.approx(4.0 * beat_gap, rel=0.15)

    candidate_bpms = [item.bpm for item in profile.tempo_candidates]
    assert profile.bpm in candidate_bpms
    assert any(item < 70 for item in candidate_bpms)
    assert any(item > 180 for item in candidate_bpms)


def test_tempo_candidates_keep_half_and_double_time() -> None:
    """A 240 BPM reading folds to 120 and still keeps 240 as a candidate."""
    candidates = build_tempo_candidates(240.0)
    by_bpm = {round(item.bpm, 3): item.confidence for item in candidates}
    assert by_bpm[120.0] == 1.0
    assert 60.0 in by_bpm
    assert 240.0 in by_bpm
    assert by_bpm[60.0] < 1.0
    assert by_bpm[240.0] < 1.0


def test_auto_falls_back_to_librosa_when_beat_this_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing Beat This! install selects LibrosaBackend instead of crashing."""

    class _Missing:
        def __init__(self) -> None:
            raise BackendUnavailable("Beat This! is not installed")

    monkeypatch.setattr("aidj.analyzer.beat_tracker.BeatThisBackend", _Missing)
    backend = get_backend("auto")
    assert isinstance(backend, LibrosaBackend)

    audio, _truth = _click_track(seconds=8.0)
    profile = analyze_beats(audio, 44100, _profile(), backend="auto")
    assert profile.bpm is not None


def test_named_librosa_backend_does_not_require_beat_this() -> None:
    """Asking for librosa returns that backend without constructing Beat This!."""
    backend = get_backend("librosa")
    assert isinstance(backend, LibrosaBackend)
