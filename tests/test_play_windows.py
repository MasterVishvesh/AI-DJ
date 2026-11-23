"""Play windows, instrumental breaks, and a beat-aligned skip."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from aidj.analyzer.windows import (
    detect_instrumental_breaks,
    find_play_window,
    fit_window_rule,
    lead_gap_near,
    lead_vocal_phrases,
    vocal_phrases,
)
from aidj.engine.offline_render import render_skip
from aidj.schemas import LocalTempo, Section, SongProfile, TimeSpan
from aidj.store.play_windows import PlayWindowRow, list_windows, save_window


def test_a_long_silence_is_a_bar_aligned_break() -> None:
    """Sixteen seconds of silence becomes one break. Four seconds does not."""
    short = _profile([1.0] * 8 + [0.0] * 8 + [1.0] * 8)
    assert detect_instrumental_breaks(short) == []
    long = _profile([1.0] * 8 + [0.0] * 32 + [1.0] * 8)
    breaks = detect_instrumental_breaks(long)
    assert len(breaks) == 1
    assert breaks[0].end - breaks[0].start >= 8.0
    assert abs(breaks[0].start - 4.0) < 1e-6
    assert abs(breaks[0].end - 20.0) < 1e-6
    phrases = vocal_phrases(long)
    assert len(phrases) == 2
    assert abs(phrases[0].end - 4.0) < 1e-6
    assert abs(phrases[1].start - 20.0) < 1e-6


def test_lead_vocal_mode_splits_a_dip_the_fixed_threshold_keeps() -> None:
    """A dip that stays above 0.2 is one phrase in absolute mode and a gap in lead mode."""
    activity = [0.9] * 16 + [0.25] * 4 + [0.9] * 16
    profile = _profile(activity, duration=20.0)
    assert len(vocal_phrases(profile)) == 1
    assert len(lead_vocal_phrases(profile)) == 2
    assert lead_gap_near(profile, 9.0)


def test_find_play_window_stays_inside_the_reliable_region() -> None:
    """The proposed start and end land on the reliable grid, about a minute apart."""
    frames = [0.0] * int(180 / 0.5)
    for index in range(int(16 / 0.5), int(100 / 0.5)):
        frames[index] = 1.0
    profile = _profile(frames, duration=180.0)
    profile = profile.model_copy(
        update={
            "sections": [Section(label="intro", start=0.0, end=16.0)],
            "phrase_boundaries": [index * 16.0 for index in range(12)],
            "has_usable_grid": True,
        }
    )
    window = find_play_window(profile)
    assert _inside(profile, window.main_start)
    assert _inside(profile, window.preferred_end)
    assert window.preferred_end - window.main_start >= 60.0
    assert window.max_end >= window.preferred_end
    assert window.max_end <= profile.duration


def test_holdout_annotations_do_not_choose_the_rule() -> None:
    """A held-out song can disagree without changing the cue the rule uses."""
    training = _cue_song("train", vocal_at=5.0)
    held = [
        _cue_song(f"held-{index}", vocal_at=5.0).model_copy(update={"holdout": True})
        for index in range(3)
    ]
    rows = [
        _annotation("train", main_start=5.0, preferred_end=80.0),
        *[_annotation(song.song_id, main_start=20.0, preferred_end=40.0) for song in held],
    ]
    rule = fit_window_rule([training, *held], rows)
    assert rule.start == "first_vocal"
    assert rule.end == "vocal_phrase"


def test_a_song_can_keep_more_than_one_window(tmp_path: Path) -> None:
    """Two windows for one song both remain. Nothing replaces the first."""
    database = tmp_path / "features.db"
    save_window("song", main_start=10.0, preferred_end=70.0, source="user", database_path=database)
    save_window(
        "song",
        main_start=40.0,
        preferred_end=100.0,
        entry_type="mid_entry",
        skips=[(50.0, 58.0), (80.0, 88.0)],
        source="user",
        database_path=database,
    )
    rows = list_windows("song", database)
    assert len(rows) == 2
    assert rows[0].main_start == 10.0
    assert rows[1].entry_type == "mid_entry"
    assert rows[1].skips == [(50.0, 58.0), (80.0, 88.0)]


def test_skip_keeps_the_beat_within_10_ms() -> None:
    """A jump of whole bars leaves the click grid within 10 ms across the cut."""
    sr = 44100
    duration = 24.0
    period = 0.5
    times = [index * period for index in range(int(duration / period))]
    audio = _clicks(times, sr, duration)
    profile = _profile([0.0, 1.0], duration=duration)
    rendered = render_skip(profile, audio, 8.0, 16.0, sr, context_seconds=6.0)
    assert abs(rendered.cut_from - 8.0) < 1e-6
    assert abs(rendered.cut_to - 16.0) < 1e-6
    assert rendered.bars_skipped == 4
    import librosa

    mono = np.asarray(rendered.audio[0], dtype=np.float32)
    onsets = librosa.onset.onset_detect(y=mono, sr=sr, units="time", hop_length=128)
    body = onsets[(onsets > 0.4) & (onsets < mono.size / sr - 0.4)]
    intervals = np.diff(body)
    assert intervals.size > 4
    assert float(np.max(np.abs(intervals - period))) < 0.010


def _profile(activity: list[float], duration: float = 30.0) -> SongProfile:
    """A 120 BPM song whose vocal frames are supplied by the test."""
    segment = LocalTempo(
        start=0.0,
        end=duration,
        local_bpm=120.0,
        local_offset=0.0,
        local_residual_ms=0.0,
    )
    region = TimeSpan(start=0.0, end=min(duration, 160.0), local_bpm=120.0, local_offset=0.0)
    return SongProfile(
        song_id="song",
        file_path="song.wav",
        file_hash="song",
        duration=duration,
        grid_bpm=120.0,
        grid_offset=0.0,
        beat_times=[index * 0.5 for index in range(int(duration / 0.5))],
        local_tempo_map=[segment],
        grid_reliable_regions=[region],
        vocal_activity=activity,
    )


def _cue_song(song_id: str, vocal_at: float) -> SongProfile:
    """A song with an intro ending at 2s, a vocal at ``vocal_at``, and a late grid."""
    frames = [0.0] * 400
    frames[int(vocal_at / 0.5)] = 1.0
    profile = _profile(frames, duration=180.0)
    return profile.model_copy(
        update={
            "song_id": song_id,
            "file_hash": song_id,
            "sections": [Section(label="intro", start=0.0, end=2.0)],
            "grid_reliable_regions": [TimeSpan(start=20.0, end=160.0, local_bpm=120.0)],
            "phrase_boundaries": [float(index * 16) for index in range(12)],
        }
    )


def _annotation(song_id: str, main_start: float, preferred_end: float) -> PlayWindowRow:
    """An in-memory annotation. It is not written to the database."""
    return PlayWindowRow(
        window_id=1,
        song_id=song_id,
        entry_point=None,
        main_start=main_start,
        preferred_end=preferred_end,
        max_end=None,
        skips=[],
        entry_type="intro_entry",
        exit_type="other",
        notes="",
        source="user",
    )


def _inside(profile: SongProfile, time: float) -> bool:
    """True when ``time`` is inside a reliable span."""
    return any(span.start <= time <= span.end for span in profile.grid_reliable_regions)


def _clicks(times: list[float], sr: int, duration: float) -> np.ndarray:
    """A short burst on each beat."""
    audio = np.zeros(int(duration * sr), dtype=np.float32)
    burst = max(int(0.003 * sr), 8)
    wave = np.hanning(burst).astype(np.float32) * np.sin(
        2.0 * np.pi * 1000.0 * np.arange(burst, dtype=np.float32) / sr
    )
    for time in times:
        start = int(round(time * sr))
        if start < 0 or start + burst >= audio.size:
            continue
        audio[start : start + burst] += np.float32(0.45) * wave
    return audio
