"""Stitch planned windows into one mix. The heavy work stays off the audio callback."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import soundfile
from numpy.typing import NDArray

from aidj.config import settings
from aidj.engine.beat_lock import align_plays
from aidj.engine.layout import (
    apply_ramps,
    as_audio,
    channels_last,
    collapse_mono,
    join_time,
    n_samples,
    take,
)
from aidj.engine.mixer import ducked_blend, fade_vocal_band, lowpass
from aidj.engine.moves import render_prepared_move
from aidj.engine.time_map import MappedWindow, curve_for_stretches, log_curve, map_window
from aidj.ingest.loader import load_audio
from aidj.schemas import Play, SongProfile, TransitionType
from aidj.timing import current, stage

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float32]


def load_song_audio(profile: SongProfile, sample_rate: int | None = None) -> FloatArray:
    """Load the cached mix, or the source file.

    A cached wav is read directly. That read lets the speakers keep running.
    The slower decoder is only for a file that is not already at the play rate.
    """
    rate = settings.sample_rate if sample_rate is None else sample_rate
    cache = settings.cache_dir / f"{profile.file_hash}.wav"
    path = cache if cache.is_file() else Path(profile.file_path)
    mono = settings.render_channels != "stereo"
    with stage("decode_or_cache"):
        decoded = _read_playback_audio(path, rate, mono=mono)
        if mono and decoded.ndim == 2:
            return decoded.mean(axis=0).astype(np.float32, copy=False)
        return decoded


def _read_playback_audio(path: Path, rate: int, *, mono: bool) -> FloatArray:
    """Read ``path`` as channel-first audio at ``rate``."""
    if path.suffix.lower() == ".wav":
        info = soundfile.info(str(path))
        if info.samplerate == rate:
            audio, _sr = soundfile.read(str(path), dtype="float32", always_2d=False)
            array = np.asarray(audio, dtype=np.float32)
            if array.ndim == 2:
                array = np.ascontiguousarray(array.T)
            return as_audio(array)
    audio, _sr = load_audio(path, sr=rate, mono=mono)
    return as_audio(audio)


def stitch_plays(
    plays: list[Play],
    library: dict[str, SongProfile],
    *,
    sample_rate: int | None = None,
    audio_for: dict[str, FloatArray] | None = None,
) -> tuple[FloatArray, list[float]]:
    """Render ``plays`` in order. The second value is each play's start, in seconds."""
    plays, _locks = align_plays(plays, library)
    rate = settings.sample_rate if sample_rate is None else sample_rate
    pieces: list[FloatArray] = []
    starts: list[float] = []
    cursor = 0
    meter = current()
    rendered: list[MappedWindow] = []
    for index, play in enumerate(plays, start=1):
        play_started = time.perf_counter()
        before = dict(meter.stages) if meter is not None else {}
        following = plays[index] if index < len(plays) else None
        window = _window_audio(play, library[play.song_id], rate, audio_for)
        mapped = _map_play(window, play, following, library[play.song_id], rate)
        rendered.append(mapped)
        log_curve(Path(library[play.song_id].file_path).name, mapped.curve)
        window = mapped.audio
        if not pieces:
            with stage("mixing"):
                window = _fade_edges(window, rate, fade_in=1.5, fade_out=0.0)
                pieces.append(window)
                starts.append(0.0)
                cursor = window.shape[-1]
            _note_play(play, library, index, play_started, before, window)
            continue
        previous = rendered[index - 2]
        overlap = min(
            previous.exit_samples,
            mapped.entry_samples,
            pieces[-1].shape[-1] // 2,
            window.shape[-1] // 2,
        )
        if overlap < rate // 10:
            with stage("mixing"):
                pieces.append(window)
                starts.append(cursor / rate)
                cursor += window.shape[-1]
            _note_play(play, library, index, play_started, before, window)
            continue
        outgoing_audio = take(pieces[-1], n_samples(pieces[-1]) - overlap)
        incoming_audio = take(window, 0, overlap)
        if play.simple:
            mixed = ducked_blend(outgoing_audio, incoming_audio, rate)
        else:
            if play.outgoing_lowpass:
                outgoing_audio = lowpass(outgoing_audio, rate, settings.move_lowcut_hz)
            if play.vocal_mode == "estimate" or play.fade_outgoing_vocals:
                outgoing_audio = fade_vocal_band(outgoing_audio, rate)
            mixed = render_prepared_move(
                _kind(play.move),
                outgoing_audio,
                incoming_audio,
                rate,
                bpm=_bpm(library[play.song_id]),
                stretch_outgoing=0.0,
                stretch_incoming=0.0,
            ).audio
        mixed = collapse_mono(mixed)
        body = take(window, overlap)
        with stage("mixing"):
            pieces[-1] = take(pieces[-1], 0, n_samples(pieces[-1]) - overlap)
            starts.append((cursor - overlap) / rate)
            pieces.append(mixed)
            pieces.append(body)
            cursor = cursor - overlap + n_samples(mixed) + n_samples(body)
        _note_play(play, library, index, play_started, before, window)
    if not pieces:
        return np.zeros(0, dtype=np.float32), []
    with stage("mixing"):
        audio = join_time(pieces)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.99:
        audio = audio * (0.99 / peak)
    return audio.astype(np.float32, copy=False), starts


def write_wav(path: Path, audio: FloatArray, sample_rate: int) -> None:
    """Write float audio. Stereo stays left then right. The folder is created."""
    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(path, channels_last(audio), sample_rate)


def _map_play(
    window: FloatArray,
    play: Play,
    following: Play | None,
    profile: SongProfile,
    sample_rate: int,
) -> MappedWindow:
    """Stretch the whole window on one curve. The overlap holds are already at tempo."""
    duration = window.shape[-1] / sample_rate
    exit_stretch = 0.0 if following is None else following.stretch_outgoing
    exit_overlap = 0.0 if following is None else following.transition_seconds
    curve = curve_for_stretches(
        duration,
        _bpm(profile),
        play.stretch_incoming,
        exit_stretch,
        play.transition_seconds,
        exit_overlap,
    )
    return map_window(window, sample_rate, curve)


def _window_audio(
    play: Play,
    profile: SongProfile,
    sample_rate: int,
    audio_for: dict[str, FloatArray] | None,
) -> FloatArray:
    """The planned window, with a short fade at the very end of the song."""
    if audio_for is not None and play.song_id in audio_for:
        audio = audio_for[play.song_id]
    else:
        audio = load_song_audio(profile, sample_rate)
    audio = as_audio(audio)
    start = max(0, int(play.window_start * sample_rate))
    end = min(n_samples(audio), int(play.window_end * sample_rate))
    if end <= start:
        end = min(n_samples(audio), start + sample_rate)
    window = np.array(take(audio, start, end), dtype=np.float32, copy=True)
    with stage("mixing"):
        return _fade_edges(window, sample_rate, fade_in=0.0, fade_out=0.05)


def _fade_edges(
    audio: FloatArray,
    sample_rate: int,
    *,
    fade_in: float,
    fade_out: float,
) -> FloatArray:
    """Fade the start and the end so a join does not click."""
    return apply_ramps(audio, sample_rate, fade_in=fade_in, fade_out=fade_out)


def _note_play(
    play: Play,
    library: dict[str, SongProfile],
    index: int,
    started: float,
    before: dict[str, float],
    window: FloatArray,
) -> None:
    """Record one play's cost when a measured run is on."""
    meter = current()
    if meter is None:
        return
    elapsed = time.perf_counter() - started
    song = library.get(play.song_id)
    title = Path(song.file_path).name if song else play.song_id
    row: dict[str, float | str] = {
        "order": index,
        "song": title,
        "music_seconds": window.shape[-1] / settings.sample_rate,
        "cpu_seconds": elapsed,
    }
    for name, total in meter.stages.items():
        row[name] = total - before.get(name, 0.0)
    meter.plays.append(row)
    meter.sample_memory()


def _kind(name: str) -> TransitionType:
    """The move named on the play. A blank name is a long fade."""
    if not name:
        return TransitionType.long_crossfade
    try:
        return TransitionType(name)
    except ValueError:
        return TransitionType.long_crossfade


def _bpm(profile: SongProfile) -> float:
    """Grid tempo, then the display tempo."""
    if profile.grid_bpm:
        return float(profile.grid_bpm)
    if profile.bpm:
        return float(profile.bpm)
    return 120.0
