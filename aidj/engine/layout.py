"""Shared audio layout. Mono stays one axis. Stereo stays channel-first.

Time is always the last axis, so a slice or a join never swaps left and right.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]


def as_audio(audio: np.ndarray) -> FloatArray:
    """One channel as 1-D, or several channels as ``(channels, samples)``."""
    array = np.asarray(audio, dtype=np.float32)
    if array.ndim == 1:
        return array
    if array.ndim != 2:
        raise ValueError("audio must be mono or stereo")
    if array.shape[0] <= 8:
        return np.ascontiguousarray(array)
    return np.ascontiguousarray(array.T)


def n_samples(audio: np.ndarray) -> int:
    """How many samples are on the time axis."""
    return int(as_audio(audio).shape[-1])


def take(audio: np.ndarray, start: int, end: int | None = None) -> FloatArray:
    """Samples from ``start`` to ``end`` on every channel."""
    array = as_audio(audio)
    if array.ndim == 1:
        return array[start:end]
    return array[:, start:end]


def join_time(parts: list[np.ndarray]) -> FloatArray:
    """Append pieces in time. A mono piece is copied onto each channel."""
    arrays = [as_audio(part) for part in parts if np.asarray(part).size]
    if not arrays:
        return np.zeros(0, dtype=np.float32)
    channels = max(1 if array.ndim == 1 else array.shape[0] for array in arrays)
    matched = [_match_channels(array, channels) for array in arrays]
    return np.concatenate(matched, axis=-1)


def silence_like(audio: np.ndarray, frames: int) -> FloatArray:
    """Silence with the same channel count as ``audio``."""
    array = as_audio(audio) if np.asarray(audio).size else np.zeros(0, dtype=np.float32)
    if array.ndim != 2:
        return np.zeros(frames, dtype=np.float32)
    return np.zeros((array.shape[0], frames), dtype=np.float32)


def apply_ramps(
    audio: np.ndarray,
    sample_rate: int,
    *,
    fade_in: float = 0.0,
    fade_out: float = 0.0,
) -> FloatArray:
    """Fade the start and the end of every channel."""
    out = np.array(as_audio(audio), dtype=np.float32, copy=True)
    if fade_in > 0:
        count = min(n_samples(out), int(fade_in * sample_rate))
        ramp = np.linspace(0.0, 1.0, count, dtype=np.float32)
        _scale_start(out, count, ramp)
    if fade_out > 0:
        count = min(n_samples(out), int(fade_out * sample_rate))
        ramp = np.linspace(1.0, 0.0, count, dtype=np.float32)
        _scale_end(out, count, ramp)
    return out


def channels_last(audio: np.ndarray) -> FloatArray:
    """``(samples, channels)`` for a file writer. Mono stays 1-D."""
    array = as_audio(audio)
    if array.ndim == 1:
        return array
    return np.ascontiguousarray(array.T)


def collapse_mono(audio: np.ndarray) -> FloatArray:
    """Drop a single-channel wrapper. Two channels stay side by side."""
    array = as_audio(audio)
    if array.ndim == 2 and array.shape[0] == 1:
        return array.reshape(-1)
    return array


def _match_channels(audio: FloatArray, count: int) -> FloatArray:
    """Repeat a mono piece so it can sit beside a stereo piece."""
    if count <= 1:
        return audio.reshape(-1) if audio.ndim == 2 and audio.shape[0] == 1 else audio
    if audio.ndim == 1:
        return np.broadcast_to(audio, (count, audio.shape[0])).astype(np.float32, copy=True)
    if audio.shape[0] == count:
        return audio
    if audio.shape[0] == 1:
        return np.broadcast_to(audio, (count, audio.shape[-1])).astype(np.float32, copy=True)
    return audio[:count]


def _scale_start(audio: FloatArray, count: int, ramp: FloatArray) -> None:
    """Multiply the opening samples by ``ramp``."""
    if audio.ndim == 1:
        audio[:count] *= ramp
        return
    audio[:, :count] *= ramp


def _scale_end(audio: FloatArray, count: int, ramp: FloatArray) -> None:
    """Multiply the closing samples by ``ramp``."""
    if audio.ndim == 1:
        audio[-count:] *= ramp
        return
    audio[:, -count:] *= ramp
