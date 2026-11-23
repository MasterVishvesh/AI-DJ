"""The refined grid follows regular beats and reports doubled or missing ones."""

from __future__ import annotations

import numpy as np

from aidj.analyzer.beat_grid import find_beat_faults, refine_beat_grid


def test_regular_beats_get_a_stable_grid() -> None:
    """A steady pulse is stable and the line stays on the detected beats."""
    times = [index * 0.5 for index in range(40)]

    fit = refine_beat_grid(times, duration=20.0)

    assert fit.tempo_stable is True
    assert fit.grid_bpm == 120.0
    assert fit.grid_offset is not None
    residuals = _residuals(times, fit.grid_offset, 60.0 / fit.grid_bpm)
    assert float(np.max(residuals)) * 1000.0 <= 20.0


def test_quantized_beats_stay_within_20_ms() -> None:
    """Beats snapped to a 20 ms grid still sit on the fitted line."""
    true_period = 0.487
    raw = [index * true_period for index in range(50)]
    quantized = [round(beat / 0.02) * 0.02 for beat in raw]

    fit = refine_beat_grid(quantized, duration=quantized[-1])

    assert fit.tempo_stable is True
    assert fit.grid_bpm is not None
    residuals = _residuals(quantized, fit.grid_offset or 0.0, 60.0 / fit.grid_bpm)
    assert float(np.max(residuals)) * 1000.0 <= 20.0


def test_doubled_beats_are_named_without_moving_the_grid() -> None:
    """An extra hit is reported, and the regular pulses stay on the fitted line."""
    times = [index * 0.5 for index in range(80)]
    extras = (5.15, 10.15)
    times = sorted([*times, *extras])

    fit = refine_beat_grid(times, duration=times[-1])
    doubled = [fault for fault in find_beat_faults(times) if fault.kind == "doubled"]
    regular = [beat for beat in times if beat not in extras]

    assert len(doubled) == 2
    assert fit.tempo_stable is True
    assert fit.grid_offset is not None and fit.grid_bpm is not None
    residuals = _residuals(regular, fit.grid_offset, 60.0 / fit.grid_bpm)
    assert float(np.max(residuals)) * 1000.0 <= 20.0


def test_a_phase_jump_is_not_one_stable_tempo() -> None:
    """A beat grid that shifts halfway through the song is not one stable tempo."""
    first = [index * 0.5 for index in range(40)]
    second = [20.0 + index * 0.5 + 0.08 for index in range(40)]

    fit = refine_beat_grid(first + second, duration=second[-1])

    assert fit.tempo_stable is False
    assert fit.phrases
    assert any(phrase.regular for phrase in fit.phrases)


def test_a_long_gap_is_a_missing_beat() -> None:
    """A gap of two periods is reported as one missing beat."""
    times = [index * 0.5 for index in range(10)]
    restart = times[-1] + 1.0
    times.append(restart)
    times.extend(restart + index * 0.5 for index in range(1, 8))

    missing = [fault for fault in find_beat_faults(times) if fault.kind == "missing"]

    assert len(missing) == 1
    assert missing[0].missing_count == 1


def _residuals(times: list[float], offset: float, period: float) -> np.ndarray:
    """Distance from each detected beat to the nearest fitted grid line."""
    array = np.asarray(times, dtype=float)
    nearest = np.round((array - offset) / period)
    return np.abs(array - (offset + nearest * period))
