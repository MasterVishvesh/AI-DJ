"""Each DJ move on synthetic audio, including the beat landing."""

from __future__ import annotations

import numpy as np

from aidj.decision.moves import allowed_moves, meeting_point, plan_between
from aidj.engine.moves import (
    buildup_drop,
    echo_cut_drop,
    filter_sweep_bass_kill_drop,
    long_crossfade,
    lowcut_layer_bass_swap,
)
from aidj.engine.offline_render import render_transition
from aidj.schemas import (
    MixPlan,
    SongProfile,
    TempoStrategy,
    TimeSpan,
    TransitionType,
)


def test_meeting_point_splits_a_small_gap_and_refuses_a_large_one() -> None:
    """Both songs stretch toward the mean, and a gap past the cap is refused."""
    target, stretch_a, stretch_b, allowed = meeting_point(120.0, 132.0)
    assert allowed
    assert abs(target - 126.0) < 1e-6
    assert abs(stretch_a - 0.05) < 1e-6
    assert abs(stretch_b - (126.0 / 132.0 - 1.0)) < 1e-6
    assert abs(stretch_a) <= 0.06
    assert abs(stretch_b) <= 0.06
    _target, _left, _right, wide = meeting_point(120.0, 150.0)
    assert wide is False


def test_key_clash_and_a_wide_gap_leave_the_beatmatched_moves() -> None:
    """A clash is an echo cut. A wide tempo gap is an echo cut or a long fade."""
    clash_out = _song("out", 120.0, "8A", 0.9)
    clash_in = _song("in", 120.0, "1B", 0.9)
    assert allowed_moves(
        clash_out, clash_in, bpm_outgoing=120.0, bpm_incoming=120.0, tempo_ratio=1.0
    ) == [TransitionType.echo_cut_drop]
    wide = allowed_moves(
        _song("slow", 100.0, "8A", 0.9),
        _song("fast", 140.0, "8A", 0.9),
        bpm_outgoing=100.0,
        bpm_incoming=140.0,
        tempo_ratio=1.4,
    )
    assert TransitionType.lowcut_layer_bass_swap not in wide
    assert TransitionType.echo_cut_drop in wide
    assert TransitionType.long_crossfade in wide


def test_a_medium_gap_keeps_both_stretches_inside_six_percent() -> None:
    """Eight percent between the songs is a meeting point, not a one-sided stretch."""
    outgoing = _song("a", 120.0, "8A", 0.9)
    incoming = _song("b", 129.6, "8A", 0.9, embedding=[0.0, 1.0])
    plan = plan_between(outgoing, incoming, 40.0, 4.0)
    assert plan.transition_type in {
        TransitionType.lowcut_layer_bass_swap,
        TransitionType.filter_sweep_bass_kill_drop,
    }
    assert plan.beatmatch_ok
    assert plan.meeting_bpm is not None
    assert abs(plan.stretch_outgoing) <= 0.06
    assert abs(plan.stretch_incoming) <= 0.06
    assert abs(plan.stretch_outgoing) > 0.01
    assert abs(plan.stretch_incoming) > 0.01


def test_each_move_stays_finite_and_under_full_scale() -> None:
    """Loud tones through every move stay finite. A dip before a drop may be quiet."""
    sr = 44100
    seconds = 8.0
    left = _tone(80.0, seconds, sr, 0.7)
    right = _tone(220.0, seconds, sr, 0.7)
    moves = (
        lowcut_layer_bass_swap(left, right, sr, bpm=120.0, drums=left * 0.5, bass=left * 0.5),
        lowcut_layer_bass_swap(left, right, sr, bpm=120.0),
        filter_sweep_bass_kill_drop(left, right, sr, bpm=120.0),
        echo_cut_drop(left, right, sr, bpm=120.0),
        buildup_drop(left, right, sr, bpm=120.0),
        buildup_drop(left, right, sr, bpm=120.0, drums=right * 0.4, vocals=left * 0.4),
        long_crossfade(left, right, sr, bpm=120.0),
    )
    for rendered in moves:
        assert rendered.parameters
        assert np.all(np.isfinite(rendered.audio))
        assert float(np.max(np.abs(rendered.audio))) < 1.0


def test_lowcut_keeps_beats_within_ten_milliseconds() -> None:
    """Clicks on both songs stay on the shared grid through the layer."""
    sr = 44100
    bpm = 120.0
    seconds = 8.0
    beats = [index * 0.5 for index in range(1, 15)]
    clicks = _clicks(beats, sr, seconds)
    rendered = lowcut_layer_bass_swap(clicks, clicks, sr, bpm=bpm)
    onsets = _onsets(rendered.audio[0], sr)
    errors = [min(abs(onset - beat) for onset in onsets) for beat in beats if beat < seconds - 0.2]
    assert errors
    assert max(errors) < 0.010


def test_drop_moves_land_b_on_the_bar_line() -> None:
    """B's click stays within 10 ms of the bar line the move reports."""
    sr = 44100
    bpm = 120.0
    seconds = 4.0
    tone = _tone(90.0, seconds, sr, 0.2)
    for move in (filter_sweep_bass_kill_drop, echo_cut_drop, buildup_drop):
        preview = move(tone, tone, sr, bpm=bpm)
        bar_line = float(preview.parameters["bar_line_seconds"])
        incoming = _clicks([bar_line], sr, seconds)
        rendered = move(tone, incoming, sr, bpm=bpm)
        reported = float(rendered.parameters["bar_line_seconds"])
        onsets = _onsets(rendered.audio[0], sr)
        assert onsets.size
        assert min(abs(onset - reported) for onset in onsets) < 0.010


def test_render_transition_runs_a_library_move_without_clipping() -> None:
    """The offline path pre-renders the tail and keeps the peak under full scale."""
    sr = 8000
    seconds = 12.0
    audio = _tone(220.0, seconds, sr, 0.4)
    plan = MixPlan(
        from_song="a",
        to_song="b",
        mix_out_time=8.0,
        mix_in_time=0.0,
        duration_bars=4,
        tempo_strategy=TempoStrategy.match,
        transition_type=TransitionType.lowcut_layer_bass_swap,
        a_overlap_start=2.0,
        a_exit=8.0,
        b_entry=0.0,
        b_overlap_end=6.0,
        overlap_bars=3,
        tempo_ratio=1.0,
        beatmatch_ok=True,
        meeting_bpm=120.0,
    )
    mixed = render_transition(_profile(), _profile(), plan, audio, audio, sr, include_glide=False)
    assert np.all(np.isfinite(mixed))
    assert float(np.max(np.abs(mixed))) < 1.0
    assert mixed.shape[-1] > sr


def _song(
    song_id: str,
    bpm: float,
    code: str,
    confidence: float,
    embedding: list[float] | None = None,
) -> SongProfile:
    """A gridded song the chooser can score."""
    return SongProfile(
        song_id=song_id,
        file_path=f"{song_id}.wav",
        file_hash=song_id,
        duration=48.0,
        bpm=bpm,
        grid_bpm=bpm,
        has_usable_grid=True,
        grid_reliable_regions=[TimeSpan(start=0.0, end=48.0, local_bpm=bpm)],
        downbeat_times=[index * (240.0 / bpm) for index in range(12)],
        camelot_code=code,
        key_confidence=confidence,
        embedding=embedding if embedding is not None else [1.0, 0.0],
        energy_curve=[0.4],
        status="ready_fast",
    )


def _profile() -> SongProfile:
    """A profile the renderer can log."""
    return _song("song", 120.0, "8A", 0.8)


def _tone(frequency: float, seconds: float, sr: int, amplitude: float) -> np.ndarray:
    """A steady sine."""
    times = np.arange(int(seconds * sr), dtype=np.float32) / sr
    return (amplitude * np.sin(2.0 * np.pi * frequency * times)).astype(np.float32)


def _clicks(times: list[float], sr: int, duration: float) -> np.ndarray:
    """A short burst on each listed time."""
    audio = np.zeros(int(duration * sr), dtype=np.float32)
    burst = max(int(0.003 * sr), 8)
    wave = np.hanning(burst).astype(np.float32) * np.sin(
        2.0 * np.pi * 1000.0 * np.arange(burst, dtype=np.float32) / sr
    )
    for time in times:
        start = int(round(time * sr))
        if start < 0 or start + burst >= audio.size:
            continue
        audio[start : start + burst] += 0.5 * wave
    return audio


def _onsets(audio: np.ndarray, sr: int) -> np.ndarray:
    """Onset times in seconds."""
    import librosa

    return librosa.onset.onset_detect(y=audio, sr=sr, units="time", hop_length=128)
