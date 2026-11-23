"""The tempo of one play is one curve: hold, glide, steady, glide, hold."""

from __future__ import annotations

import numpy as np

from aidj.engine.time_map import build_curve, glide_seconds, map_window
from aidj.engine.time_stretch import glide_source_seconds


def _assert_continuous(curve, limit: float = 0.005) -> None:
    """No beat-to-beat tempo step larger than ``limit``."""
    assert curve.max_change_per_beat <= limit + 1e-6
    beat = 60.0 / curve.bpm
    end = curve.segments[-1].output_end
    previous = curve.rate_at_output(0.0)
    step = 0.0
    while step + beat <= end + 1e-9:
        step += beat
        rate = curve.rate_at_output(min(end, step))
        assert abs(rate - previous) <= limit + 1e-6
        previous = rate


def test_a_normal_window_holds_glides_and_settles() -> None:
    """Eight-bar cosines around a steady middle. Six percent never steps."""
    curve = build_curve(80.0, 120.0, 1.06, 0.94, 12.0, 12.0)
    assert curve.entry_ratio == 1.06
    assert curve.exit_ratio == 0.94
    assert curve.glide_bars == 8.0
    assert curve.rate_at_output(0.0) == 1.06
    assert curve.rate_at_output(curve.segments[-1].output_end) == 0.94
    middle = curve.segments[-1].output_end / 2.0
    assert curve.rate_at_output(middle) == 1.0
    _assert_continuous(curve)


def test_a_short_window_shortens_the_glides_without_a_step() -> None:
    """Eight bars do not fit. The cosine gets shorter and the overlaps stay."""
    curve = build_curve(20.0, 120.0, 1.04, 0.96, 2.0, 2.0)
    assert curve.glide_bars < 8.0
    assert curve.glide_bars > 0.0
    assert curve.entry_overlap == 2.0
    assert curve.exit_overlap == 2.0
    assert curve.rate_at_output(0.0) == 1.04
    assert curve.rate_at_output(curve.segments[-1].output_end) == 0.96
    _assert_continuous(curve)


def test_a_very_short_window_is_still_a_cosine() -> None:
    """A few bars cannot take eight-bar glides. The step stays under half a percent."""
    curve = build_curve(6.0, 120.0, 1.016, 0.984, 0.0, 0.0)
    assert curve.glide_bars < 8.0
    assert curve.rate_at_output(0.0) == 1.016
    assert abs(curve.rate_at_output(curve.segments[-1].output_end) - 0.984) < 1e-6
    _assert_continuous(curve)


def test_a_ratio_within_one_and_a_half_percent_does_not_glide() -> None:
    """Close tempos stay at 1.0, including a window only two bars long."""
    curve = build_curve(4.0, 120.0, 1.014, 0.99, 1.0, 1.0)
    assert curve.entry_ratio == 1.0
    assert curve.exit_ratio == 1.0
    assert curve.glide_bars == 0.0
    assert curve.max_change_per_beat == 0.0
    end = curve.segments[-1].output_end
    assert curve.rate_at_output(end / 2.0) == 1.0


def test_play_next_approaches_the_exit_ratio_without_a_step() -> None:
    """The lead into Play next is the same cosine, from the current tempo to the exit."""
    glide = glide_seconds(120.0, 1.0, 1.06)
    source = glide_source_seconds(glide, 1.0, 1.06)
    curve = build_curve(source, 120.0, 1.0, 1.06, 0.0, 0.0)
    assert curve.rate_at_output(0.0) == 1.0
    assert abs(curve.rate_at_output(curve.segments[-1].output_end) - 1.06) < 1e-6
    _assert_continuous(curve)


def test_a_skip_stays_on_the_same_curve() -> None:
    """Dropping up to four seconds still lands on a beat that moves by under half a percent."""
    curve = build_curve(80.0, 120.0, 1.06, 0.94, 12.0, 12.0)
    beat = 0.5
    end = curve.segments[-1].output_end
    landed = 0.0
    while landed + 4.0 < end:
        arrived = min(end, landed + 4.0)
        nxt = min(end, arrived + beat)
        change = abs(curve.rate_at_output(nxt) - curve.rate_at_output(arrived))
        assert change <= 0.005 + 1e-6
        landed += beat
    _assert_continuous(curve)


def test_overlap_beats_lock_within_10_ms() -> None:
    """Both songs are already at the meeting tempo, so the mix does not stretch them again."""
    sr = 8000
    duration = 4.0
    target = 123.0
    left = _clicks(120.0, sr, duration)
    right = _clicks(126.0, sr, duration)
    outgoing = map_window(
        left, sr, build_curve(duration, 120.0, target / 120.0, target / 120.0, duration, 0.0)
    )
    incoming = map_window(
        right, sr, build_curve(duration, 126.0, target / 126.0, target / 126.0, duration, 0.0)
    )
    left_onsets = _onsets(outgoing.audio, sr)
    right_onsets = _onsets(incoming.audio, sr)
    assert left_onsets.size >= 4
    assert right_onsets.size >= 4
    count = min(left_onsets.size, right_onsets.size, 6)
    for index in range(count):
        assert abs(float(left_onsets[index]) - float(right_onsets[index])) <= 0.010


def _clicks(bpm: float, sr: int, duration: float) -> np.ndarray:
    """A short burst on each beat."""
    audio = np.zeros(int(duration * sr), dtype=np.float32)
    period = 60.0 / bpm
    burst = max(int(0.003 * sr), 8)
    wave = np.hanning(burst).astype(np.float32)
    time = 0.0
    while time < duration - 0.01:
        start = int(round(time * sr))
        if start + burst < audio.size:
            audio[start : start + burst] += 0.8 * wave
        time += period
    return audio


def _onsets(audio: np.ndarray, sr: int) -> np.ndarray:
    """Onset times in seconds."""
    import librosa

    return librosa.onset.onset_detect(y=audio, sr=sr, units="time", hop_length=64, backtrack=False)
