"""Acceptance checks for phrase boundaries and song sections."""

from __future__ import annotations

import numpy as np

from aidj.analyzer.structure import (
    analyze_structure,
    find_mix_in_candidates,
    find_mix_out_candidates,
)
from aidj.schemas import SongProfile


def _three_blocks(sr: int = 22050) -> tuple[np.ndarray, SongProfile]:
    """Three 16-bar blocks at 120 BPM, each with its own pitch and loudness."""
    bar_seconds = 2.0
    beat_seconds = 0.5
    bars_per_block = 16
    blocks = 3
    total_bars = bars_per_block * blocks
    duration = total_bars * bar_seconds
    downbeats = [index * bar_seconds for index in range(total_bars)]
    beats = [index * beat_seconds for index in range(total_bars * 4)]
    frames = int(duration * sr)
    audio = np.zeros(frames, dtype=np.float32)
    block_frames = int(bars_per_block * bar_seconds * sr)
    specs = ((220.0, 0.15), (440.0, 0.45), (660.0, 0.9))
    times = np.arange(block_frames, dtype=np.float32) / sr
    for index, (frequency, amplitude) in enumerate(specs):
        start = index * block_frames
        tone = amplitude * np.sin(2.0 * np.pi * frequency * times)
        audio[start : start + block_frames] = tone.astype(np.float32)
    profile = SongProfile(
        song_id="blocks",
        file_path="blocks.wav",
        file_hash="blocks",
        duration=duration,
        bpm=120.0,
        beat_times=beats,
        downbeat_times=downbeats,
    )
    return audio, profile


def _is_downbeat(time: float, downbeats: list[float]) -> bool:
    """True when ``time`` is one of the profile downbeats."""
    return min(abs(time - downbeat) for downbeat in downbeats) <= 1e-6


def test_three_blocks_are_split_near_the_true_boundaries() -> None:
    """Section edges land within one bar of the 16-bar cuts, on downbeats."""
    audio, profile = _three_blocks()
    result = analyze_structure(audio, 22050, profile)
    bar_seconds = 2.0
    starts = [section.start for section in result.sections]
    ends = [section.end for section in result.sections]
    edges = starts + ends

    assert any(abs(edge - 32.0) <= bar_seconds for edge in edges)
    assert any(abs(edge - 64.0) <= bar_seconds for edge in edges)
    assert result.phrase_boundaries
    assert result.phrase_boundaries[0] == profile.downbeat_times[0]
    assert all(_is_downbeat(time, profile.downbeat_times) for time in result.phrase_boundaries)
    assert all(_is_downbeat(section.start, profile.downbeat_times) for section in result.sections)
    assert all(_is_downbeat(section.end, profile.downbeat_times) for section in result.sections)

    mix_in = find_mix_in_candidates(result)
    mix_out = find_mix_out_candidates(result)
    mix_times = [point.time for point in mix_in + mix_out]
    assert mix_in
    assert mix_out
    assert all(point.beatmatch_ok is False for point in mix_in + mix_out)
    assert all(_is_downbeat(time, profile.downbeat_times) for time in mix_times)
    assert all(time <= result.duration * 0.25 + 1e-6 for time in (point.time for point in mix_in))
    assert all(time >= result.duration * 0.75 - 1e-6 for time in (point.time for point in mix_out))
    assert result.sections[0].label == "intro"
    assert result.sections[-1].label == "outro"
