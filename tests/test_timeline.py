"""The speaker buffer keeps chunks instead of joining a whole song at once."""

from __future__ import annotations

import numpy as np

from aidj.live.timeline import Timeline


def test_reads_come_back_in_the_order_they_were_written() -> None:
    """Two chunks play as one continuous piece."""
    timeline = Timeline(10, ahead_seconds=10)
    timeline.write(np.arange(6, dtype=np.float32))
    timeline.write(np.arange(6, 10, dtype=np.float32))
    assert timeline.read(4).tolist() == [0, 1, 2, 3]
    assert timeline.read(4).tolist() == [4, 5, 6, 7]
    assert timeline.seconds_ahead() == 0.2


def test_a_short_read_does_not_drop_the_rest_of_the_chunk() -> None:
    """The playhead moves by the block, and the rest stays waiting."""
    timeline = Timeline(10)
    timeline.write(np.arange(8, dtype=np.float32))
    assert timeline.read(3).tolist() == [0, 1, 2]
    assert timeline.read(5).tolist() == [3, 4, 5, 6, 7]
    assert timeline.underruns == 0


def test_reading_past_the_end_counts_one_underrun() -> None:
    """A missing sample is silence, and the shortfall is counted once."""
    timeline = Timeline(10)
    timeline.write(np.array([1, 2], dtype=np.float32))
    heard = timeline.read(4)
    assert heard.tolist() == [1, 2, 0, 0]
    assert timeline.underruns == 1


def test_a_small_stereo_read_does_not_copy_the_rest_of_the_song(monkeypatch) -> None:
    """Reading one speaker block must not duplicate the whole remaining song."""
    copied: list[int] = []
    real = np.ascontiguousarray

    def _watch(array, *args, **kwargs):
        copied.append(int(np.asarray(array).size))
        return real(array, *args, **kwargs)

    monkeypatch.setattr(np, "ascontiguousarray", _watch)
    left = np.arange(100_000, dtype=np.float32)
    audio = np.stack((left, left + 1.0))
    timeline = Timeline(10)
    timeline.write(audio)
    copied.clear()
    heard = timeline.read(128)
    assert heard.shape == (2, 128)
    assert heard[0, 0] == 0.0
    assert heard[1, 0] == 1.0
    assert sum(copied) < 10_000


def test_replace_tail_keeps_the_start_and_swaps_the_end() -> None:
    """A join replaces the overlap and leaves the audio before it alone."""
    timeline = Timeline(10, ahead_seconds=10)
    timeline.write(np.arange(8, dtype=np.float32))
    timeline.replace_tail(np.array([20, 21, 22], dtype=np.float32), overlap=3)
    assert timeline.read(8).tolist() == [0, 1, 2, 3, 4, 20, 21, 22]
