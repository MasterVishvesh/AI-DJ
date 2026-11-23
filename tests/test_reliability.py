"""Reliability map and cue points on a beat list with known faults."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile

from aidj.analyzer.beat_grid import refine_beat_grid
from aidj.analyzer.beat_tracker import make_result, track_file
from aidj.analyzer.structure import find_mix_in_candidates, find_mix_out_candidates
from aidj.config import Settings
from aidj.ingest.loader import ingest
from aidj.pipeline import analyze_song
from aidj.schemas import CuePoint, Section, SongProfile, TimeSpan


def _song_with_faults() -> tuple[list[float], SongProfile]:
    """120 BPM for 96 seconds, with doubles, one gap, and a late ending."""
    times = [index * 0.5 for index in range(192)]
    times.extend((1.15, 2.15))
    times = [beat for beat in times if abs(beat - 40.0) > 1e-6]
    times = sorted(beat + 0.04 if beat >= 80.0 else beat for beat in times)
    profile = SongProfile(
        song_id="faults",
        file_path="faults.wav",
        file_hash="faults",
        duration=96.0,
        bpm=120.0,
        beat_times=times,
        downbeat_times=[index * 2.0 for index in range(48)],
        phrase_boundaries=[index * 16.0 for index in range(6)],
        sections=[
            Section(label="intro", start=0.0, end=16.0),
            Section(label="outro", start=80.0, end=96.0),
        ],
        energy_curve=[0.2, 0.4, 0.8, 0.6],
    )
    return times, profile


def test_reliability_map_marks_doubles_gaps_and_the_ending() -> None:
    """A doubled intro, a missing beat, and a late ending are not reliable."""
    times, _profile = _song_with_faults()

    fit = refine_beat_grid(times, duration=96.0)

    assert fit.tempo_stable is False
    assert any("95 percent" in reason for reason in fit.failed_criteria)
    assert fit.reliable_spans
    assert any(start <= 16.0 and end >= 32.0 for start, end in fit.reliable_spans)
    assert not any(start <= 1.0 and end >= 16.0 for start, end in fit.reliable_spans)
    assert not any(start <= 80.0 and end >= 90.0 for start, end in fit.reliable_spans)
    assert all(end <= 80.0 + 1e-6 for _start, end in fit.reliable_spans)


def test_cues_stay_inside_reliable_regions_and_off_the_ending() -> None:
    """Use an early 8-bar entrance when the 16-bar one is past 35 percent."""
    times, profile = _song_with_faults()
    fit = refine_beat_grid(times, duration=96.0)
    profile = profile.model_copy(
        update={
            "grid_reliable_regions": [
                TimeSpan(start=start, end=end) for start, end in fit.reliable_spans
            ],
            "whole_song_stable": fit.tempo_stable,
        }
    )

    mix_in = find_mix_in_candidates(profile)
    mix_out = find_mix_out_candidates(profile)

    assert mix_in == [CuePoint(time=16.0, beatmatch_ok=True)]
    assert mix_out and all(point.beatmatch_ok for point in mix_out)
    assert all(48.0 - 1e-6 <= point.time <= 80.0 + 1e-6 for point in mix_out)
    assert all((96.0 - point.time) / 96.0 <= 0.35 + 1e-6 for point in mix_out)


def test_missing_reliable_phrases_fall_back_with_beatmatch_off() -> None:
    """An empty reliability map returns the old cues and refuses a beatmatch."""
    _times, profile = _song_with_faults()

    mix_in = find_mix_in_candidates(profile)
    mix_out = find_mix_out_candidates(profile)

    assert mix_in and mix_out
    assert all(point.beatmatch_ok is False for point in mix_in + mix_out)
    assert all(point.time <= 24.0 + 1e-6 for point in mix_in)
    assert all(point.time >= 72.0 - 1e-6 for point in mix_out)


def test_pipeline_and_track_file_count_the_same_beats(tmp_path: Path, monkeypatch) -> None:
    """Both callers track the normalized cache, so the beat count matches."""

    class _Fixed:
        """One beat per second of whatever audio it is given."""

        def analyze(self, audio: np.ndarray, sr: int):
            count = max(int(np.asarray(audio).shape[-1] // sr), 2)
            times = [float(index) for index in range(count)]
            return make_result(times, times[::4], 60.0)

    monkeypatch.setattr("aidj.analyzer.beat_tracker.get_backend", lambda name="auto": _Fixed())
    source = tmp_path / "tone.wav"
    _write_sine(source)
    config = _settings(tmp_path)

    tracked, audio, _sample_rate = track_file(source, config=config)
    cached = ingest(source, config)
    song = analyze_song(
        source,
        config=config,
        stems=False,
        key=False,
        energy=False,
        structure=False,
        embedding=False,
    )

    assert np.allclose(audio, cached.audio)
    assert tracked.beat_times == song.beat_times
    assert len(tracked.beat_times) == len(song.beat_times)


def _settings(tmp_path: Path) -> Settings:
    """Settings that keep this test inside tmp_path."""
    data = tmp_path / "data"
    return Settings(
        data_dir=data,
        raw_tracks_dir=data / "raw_tracks",
        cache_dir=data / "cache",
        stems_dir=data / "stems",
        database_path=data / "features.db",
    )


def _write_sine(path: Path) -> None:
    """Write five seconds of a tone, long enough for the loudness meter."""
    frames = 5 * 44100
    times = np.arange(frames, dtype=np.float32) / 44100
    tone = (0.2 * np.sin(2.0 * np.pi * 440.0 * times)).astype(np.float32)
    soundfile.write(path, tone, 44100)
