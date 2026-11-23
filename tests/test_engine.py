"""Tempo-matched overlaps, headroom, and the bass handoff."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile

from aidj.analyzer.transition import build_mix_plan
from aidj.engine.mixer import apply_bass_swap, lowpass, vocal_gains
from aidj.engine.offline_render import render_context, render_full_chain, render_transition
from aidj.engine.time_stretch import glide_stretch, glide_time_map, stretch_to_tempo
from aidj.schemas import (
    LocalTempo,
    MixPlan,
    SongProfile,
    TempoStrategy,
    TimeSpan,
    TransitionType,
)


def test_stretched_clicks_land_on_the_outgoing_grid() -> None:
    """A 126 BPM click, stretched onto 120, stays within 10 ms through 16 bars."""
    sr = 44100
    outgoing_bpm = 120.0
    incoming_bpm = 126.0
    a_start = 4.0
    a_exit = a_start + 16 * 240.0 / outgoing_bpm
    b_entry = 0.0
    b_end = 16 * 240.0 / incoming_bpm
    audio_a = _clicks(_beat_times(outgoing_bpm, 48.0), sr, 48.0)
    audio_b = _clicks(_beat_times(incoming_bpm, 40.0), sr, 40.0)
    plan = MixPlan(
        from_song="a",
        to_song="b",
        mix_out_time=a_exit,
        mix_in_time=b_entry,
        duration_bars=16,
        tempo_strategy=TempoStrategy.match,
        transition_type=TransitionType.blend,
        a_overlap_start=a_start,
        a_exit=a_exit,
        b_entry=b_entry,
        b_overlap_end=b_end,
        overlap_bars=16,
        tempo_ratio=incoming_bpm / outgoing_bpm,
        beatmatch_ok=True,
    )
    mixed = render_transition(
        _profile("a", outgoing_bpm),
        _profile("b", incoming_bpm),
        plan,
        audio_a,
        audio_b,
        sr,
    )
    assert np.all(np.isfinite(mixed))
    assert float(np.max(np.abs(mixed))) < 1.0

    _stretched, map_time = stretch_to_tempo(audio_b, sr, incoming_bpm, outgoing_bpm)
    overlap = a_exit - a_start
    expected = [
        map_time(beat)
        for beat in _beat_times(incoming_bpm, b_end)
        if 0.05 < map_time(beat) < overlap - 0.05
    ]
    onsets = _onsets(mixed[0], sr)
    errors = [_nearest(onsets, beat) for beat in expected]
    assert errors
    assert max(errors) < 0.010
    assert errors[-1] < 0.010


def test_bass_swap_does_not_stack_the_lows_or_clip() -> None:
    """Two bass tones handed across stay near the level of one song."""
    sr = 44100
    seconds = 2.0
    tone = _tone(80.0, seconds, sr, amplitude=0.4)
    mixed = apply_bass_swap(tone, tone, 0.0, seconds, sr)
    assert np.all(np.isfinite(mixed))
    assert float(np.max(np.abs(mixed))) < 1.0
    alone = float(np.sqrt(np.mean(np.square(lowpass(tone, sr, 200.0)))))
    both = float(np.sqrt(np.mean(np.square(lowpass(mixed, sr, 200.0)))))
    assert both <= alone * 1.35


def _profile(song_id: str, bpm: float) -> SongProfile:
    """A profile the renderer can log. The plan already holds the geometry."""
    return SongProfile(
        song_id=song_id,
        file_path=f"{song_id}.wav",
        file_hash=song_id,
        duration=48.0,
        bpm=bpm,
        grid_bpm=bpm,
    )


def _beat_times(bpm: float, duration: float) -> list[float]:
    """Beat times from zero at a constant tempo."""
    period = 60.0 / bpm
    count = int(duration / period)
    return [index * period for index in range(count)]


def _clicks(times: list[float], sr: int, duration: float) -> np.ndarray:
    """A short burst on each beat, loud enough for an onset detector."""
    audio = np.zeros(int(duration * sr), dtype=np.float32)
    burst = max(int(0.003 * sr), 8)
    wave = np.hanning(burst).astype(np.float32) * np.sin(
        2.0 * np.pi * 1000.0 * np.arange(burst, dtype=np.float32) / sr
    )
    for time in times:
        start = int(round(time * sr))
        if start < 0 or start + burst >= audio.size:
            continue
        audio[start : start + burst] += 0.45 * wave
    return audio


def _tone(frequency: float, seconds: float, sr: int, amplitude: float) -> np.ndarray:
    """A steady sine."""
    times = np.arange(int(seconds * sr), dtype=np.float32) / sr
    return (amplitude * np.sin(2.0 * np.pi * frequency * times)).astype(np.float32)


def _onsets(audio: np.ndarray, sr: int) -> np.ndarray:
    """Onset times in seconds."""
    import librosa

    return librosa.onset.onset_detect(y=audio, sr=sr, units="time", hop_length=128)


def test_context_places_thirty_seconds_around_the_overlap() -> None:
    """The context file is lead-in, overlap, then the glide tail padded out to 30 seconds."""
    sr = 8000
    audio = np.zeros(80 * sr, dtype=np.float32)
    plan = _overlap_plan()
    profile = _profile("song", 120.0)
    context = render_context(profile, profile, plan, audio, audio, sr, ticks=True)
    assert abs(context.pre_seconds - 30.0) < 0.05
    assert abs(context.overlap_seconds - 8.0) < 0.05
    assert abs(context.post_seconds - 30.0) < 0.05
    boundary = int(context.pre_seconds * sr)
    assert float(np.max(np.abs(context.audio[:, boundary : boundary + 80]))) > 0.005
    assert float(np.max(np.abs(context.audio))) < 0.05
    full = render_full_chain(
        profile,
        profile,
        plan,
        audio,
        audio,
        sr,
        a_entry=10.0,
        b_stop=20.0,
    )
    assert abs(full.pre_seconds - 30.0) < 0.05
    assert abs(full.post_seconds - 12.0) < 0.05


def _overlap_plan() -> MixPlan:
    """An 8-second overlap at the same tempo, with no glide."""
    return MixPlan(
        from_song="a",
        to_song="b",
        mix_out_time=48.0,
        mix_in_time=0.0,
        duration_bars=4,
        tempo_strategy=TempoStrategy.match,
        transition_type=TransitionType.blend,
        a_overlap_start=40.0,
        a_exit=48.0,
        b_entry=0.0,
        b_overlap_end=8.0,
        overlap_bars=4,
        tempo_ratio=1.0,
        beatmatch_ok=True,
    )


def test_glide_curve_is_smooth_and_ends_at_the_natural_tempo() -> None:
    """The post-exit glide eases from the matched rate to 1, without a step."""
    points = glide_time_map(44100, 1.2, 1.0, steps=64)
    rates: list[float] = []
    for (src0, dst0), (src1, dst1) in zip(points, points[1:], strict=False):
        src = src1 - src0
        dst = dst1 - dst0
        if src > 0 and dst > 0:
            rates.append(src / dst)
    assert rates
    assert abs(rates[0] - 1.2) < 0.05
    assert abs(rates[-1] - 1.0) < 0.05
    jumps = [abs(later - earlier) for earlier, later in zip(rates, rates[1:], strict=False)]
    assert max(jumps) < 0.05

    sr = 22050
    source = _tone(440.0, 0.4, sr, amplitude=0.2)
    glided = glide_stretch(source.reshape(1, -1), sr, 0.8, 1.0)
    assert np.all(np.isfinite(glided))
    assert glided.shape[-1] > source.size


def test_synthetic_vocals_never_overlap(tmp_path: Path) -> None:
    """Loud synthetic vocals stay apart: B is silent until A's vocal has faded."""
    sr = 44100
    outgoing = _vocal_song(tmp_path, "singer-a", 1000.0)
    incoming = _vocal_song(tmp_path, "singer-b", 3000.0)
    plan = build_mix_plan(
        outgoing,
        incoming,
        a_exit=20.0,
        b_entry=0.0,
        beatmatch_a=True,
        beatmatch_b=True,
    )
    assert plan.fade_outgoing_vocals is True
    assert plan.incoming_vocal_fraction >= 0.5
    gain_a, gain_b = vocal_gains(1000, True, plan.incoming_vocal_fraction)
    assert float(np.max(gain_a * gain_b)) == 0.0

    silence = np.zeros(int(40.0 * sr), dtype=np.float32)
    mixed = render_transition(outgoing, incoming, plan, silence, silence, sr)
    assert np.all(np.isfinite(mixed))
    assert float(np.max(np.abs(mixed))) < 1.0
    overlap = int(8.0 * sr)
    mono = mixed[0, :overlap]
    midpoint = overlap // 2
    head_a = _band(mono[:midpoint], sr, 1000.0)
    head_b = _band(mono[:midpoint], sr, 3000.0)
    tail_a = _band(mono[midpoint:], sr, 1000.0)
    tail_b = _band(mono[midpoint:], sr, 3000.0)
    assert head_a > 0.05
    assert head_b < 0.01
    assert tail_b > 0.1
    assert tail_a < 0.01


def _vocal_song(folder: Path, song_id: str, vocal_hz: float) -> SongProfile:
    """A reliable 120 BPM song whose only energy is one vocal tone."""
    sr = 44100
    duration = 40.0
    vocal = _tone(vocal_hz, duration, sr, amplitude=0.2)
    vocal_path = folder / f"{song_id}-vocals.wav"
    instrumental_path = folder / f"{song_id}-instrumental.wav"
    soundfile.write(vocal_path, vocal, sr)
    soundfile.write(instrumental_path, np.zeros_like(vocal), sr)
    period = 0.5
    beats = [index * period for index in range(int(duration / period))]
    region = TimeSpan(start=0.0, end=duration, local_bpm=120.0, local_offset=0.0)
    segment = LocalTempo(
        start=0.0,
        end=duration,
        local_bpm=120.0,
        local_offset=0.0,
        local_residual_ms=0.0,
    )
    return SongProfile(
        song_id=song_id,
        file_path=f"{song_id}.wav",
        file_hash=song_id,
        duration=duration,
        bpm=120.0,
        grid_bpm=120.0,
        beat_times=beats,
        grid_reliable_regions=[region],
        local_tempo_map=[segment],
        vocal_activity=[1.0] * int(duration / 0.5),
        stem_paths={"vocals": str(vocal_path), "instrumental": str(instrumental_path)},
    )


def _band(audio: np.ndarray, sr: int, frequency: float) -> float:
    """Amplitude of ``audio`` at one frequency."""
    times = np.arange(audio.size, dtype=np.float64) / sr
    sine = np.sin(2.0 * np.pi * frequency * times)
    cosine = np.cos(2.0 * np.pi * frequency * times)
    return float(np.hypot(np.mean(audio * sine), np.mean(audio * cosine)) * 2.0)


def _nearest(onsets: np.ndarray, beat: float) -> float:
    """Distance from a beat to the closest onset."""
    if onsets.size == 0:
        return 1.0
    return float(np.min(np.abs(onsets - beat)))
