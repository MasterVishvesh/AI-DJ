"""Vocal-estimate metrics, the gap rule, and the decision to use the estimate."""

from __future__ import annotations

import numpy as np
import pytest

from aidj.analyzer.vocal_estimate import (
    apply_gap,
    estimate_is_accepted,
    estimate_vocal_activity,
    frame_scores,
    macro_f1,
    set_estimate_accepted,
    vocal_mode,
)
from aidj.schemas import SongProfile


def test_frame_scores_cover_vocal_on_and_vocal_off() -> None:
    """Precision, recall, and F1 are reported for both classes."""
    truth = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    guess = [1.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    scores = frame_scores(truth, guess)
    assert scores["on"]["precision"] == pytest.approx(2.0 / 3.0)
    assert scores["on"]["recall"] == pytest.approx(2.0 / 3.0)
    assert scores["on"]["f1"] == pytest.approx(2.0 / 3.0)
    assert scores["off"]["precision"] == pytest.approx(2.0 / 3.0)
    assert scores["off"]["recall"] == pytest.approx(2.0 / 3.0)
    assert scores["off"]["f1"] == pytest.approx(2.0 / 3.0)
    assert macro_f1(scores) == pytest.approx(2.0 / 3.0)

    perfect = frame_scores(truth, truth)
    assert perfect["on"]["f1"] == pytest.approx(1.0)
    assert perfect["off"]["f1"] == pytest.approx(1.0)


def test_gaps_shorter_than_the_phrase_gap_do_not_split_vocals() -> None:
    """A short silence stays vocal, and a short burst does not."""
    hop = 0.05
    gap = 0.4
    split = [True] * 20 + [False] + [True] * 20
    assert all(apply_gap(split, hop, gap))
    burst = [False] * 20 + [True] + [False] * 20
    assert not any(apply_gap(burst, hop, gap))


def test_the_center_speech_band_is_vocal_and_the_side_is_not() -> None:
    """A 1 kHz center tone reads as vocal. Silence, and the same tone on the side, do not."""
    sample_rate = 8000
    times = np.arange(sample_rate, dtype=np.float32) / sample_rate
    tone = (0.4 * np.sin(2.0 * np.pi * 1000.0 * times)).astype(np.float32)
    silence = np.zeros(sample_rate, dtype=np.float32)
    center = np.stack([np.concatenate([silence, tone]), np.concatenate([silence, tone])])
    activity = estimate_vocal_activity(center, sample_rate)
    assert activity[0] < 0.3
    assert activity[-1] > 0.5

    side = np.stack([tone, -tone])
    assert max(estimate_vocal_activity(side, sample_rate)) < 0.2


def test_an_estimate_is_used_only_after_the_gate_passes() -> None:
    """Stored stem activity is stems. An estimate waits for the F1 gate."""
    song = SongProfile(
        song_id="song",
        file_path="song.wav",
        file_hash="song",
        vocal_activity=[0.0, 1.0],
    )
    assert vocal_mode(song) == "stems"
    estimated = song.model_copy(update={"vocal_estimated": True})
    set_estimate_accepted(False)
    try:
        assert vocal_mode(estimated) == "none"
        assert estimate_is_accepted() is False
        set_estimate_accepted(True)
        assert vocal_mode(estimated) == "estimate"
    finally:
        set_estimate_accepted(None)
    stemmed = song.model_copy(update={"stem_paths": {"vocals": "vocals.flac"}})
    assert vocal_mode(stemmed) == "stems"
