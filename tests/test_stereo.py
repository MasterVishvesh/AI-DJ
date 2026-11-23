"""Stereo stays two channels through the time map and a mix."""

from __future__ import annotations

import numpy as np

from aidj.analyzer.stems import instrumental_channels_swapped
from aidj.engine.mixer import equal_power_blend
from aidj.engine.time_map import curve_for_stretches, map_window


def test_left_and_right_stay_on_their_own_sides() -> None:
    """A click on one side does not move to the other when the tempo is unchanged."""
    rate = 8000
    left = np.zeros(rate, dtype=np.float32)
    right = np.zeros(rate, dtype=np.float32)
    left[100] = 0.5
    right[400] = 0.4
    stereo = np.stack([left, right])
    curve = curve_for_stretches(1.0, 120.0, 0.0, 0.0, 0.0, 0.0)
    mapped = map_window(stereo, rate, curve)
    assert mapped.audio.shape[0] == 2
    assert abs(float(mapped.audio[0, 100])) > abs(float(mapped.audio[1, 100]))
    assert abs(float(mapped.audio[1, 400])) > abs(float(mapped.audio[0, 400]))


def test_opposite_channels_are_not_cancelled_or_clipped() -> None:
    """A blend keeps both sides, and a hot mix is pulled under full scale."""
    rate = 8000
    step = np.arange(rate, dtype=np.float32) / rate
    tone = np.sin(2.0 * np.pi * 220.0 * step).astype(np.float32)
    stereo = np.stack([tone, -tone])
    mixed = equal_power_blend(stereo, stereo)
    assert mixed.shape[0] == 2
    assert float(np.corrcoef(mixed[0], mixed[1])[0, 1]) < -0.9
    loud = np.ones((2, 1000), dtype=np.float32) * 2.0
    limited = equal_power_blend(loud, loud)
    assert float(np.max(np.abs(limited))) <= 0.991


def test_a_swapped_instrumental_is_detected() -> None:
    """Left-with-right is a swap. The same sides are not."""
    rate = 4000
    step = np.arange(rate, dtype=np.float32)
    left = np.sin(step / 20.0).astype(np.float32)
    right = np.sin(step / 7.0).astype(np.float32)
    mix = np.stack([left, right])
    assert instrumental_channels_swapped(np.stack([right, left]), mix) is True
    assert instrumental_channels_swapped(mix, mix) is False
