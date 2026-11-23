"""Tempo change for one deck. Rubber Band when it is installed, otherwise librosa."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from aidj.config import project_root

logger = logging.getLogger(__name__)

_RATIO_WARN = 0.12
FloatArray = NDArray[np.float32]


def stretch_to_tempo(
    audio: np.ndarray,
    sr: int,
    from_bpm: float,
    to_bpm: float,
) -> tuple[FloatArray, Callable[[float], float]]:
    """Stretch ``audio`` so a tempo of ``from_bpm`` becomes ``to_bpm``.

    The returned function maps a time in the original audio, measured from
    its start, to the same moment after the stretch. A rate above 1 speeds
    the audio up. Rates more than 12 percent away from 1 are logged.
    """
    if from_bpm <= 0 or to_bpm <= 0:
        raise ValueError("tempos must be positive")
    rate = to_bpm / from_bpm
    if abs(rate - 1.0) > _RATIO_WARN:
        logger.warning(
            "tempo change from %.3f to %.3f is %.1f percent",
            from_bpm,
            to_bpm,
            abs(rate - 1.0) * 100.0,
        )
    stretched = stretch_by_rate(audio, sr, rate)

    def map_time(original: float) -> float:
        """Map one original time in seconds onto the stretched audio."""
        return float(original) / rate

    return stretched, map_time


def glide_source_seconds(output_seconds: float, start_rate: float, end_rate: float = 1.0) -> float:
    """Source seconds a smooth glide consumes to produce ``output_seconds``."""
    return float(output_seconds * (start_rate + end_rate) / 2.0)


def glide_time_map(
    n_samples: int,
    start_rate: float,
    end_rate: float = 1.0,
    steps: int = 64,
) -> list[tuple[int, int]]:
    """Source and target frames for a cosine ease from ``start_rate`` to ``end_rate``.

    A rate above 1 shortens the audio. The last source frame is ``n_samples``.
    """
    if n_samples < 2:
        raise ValueError("glide needs at least two samples")
    if start_rate <= 0 or end_rate <= 0:
        raise ValueError("glide rates must be positive")
    steps = max(2, min(steps, n_samples))
    us = np.linspace(0.0, 1.0, steps + 1)
    rates = end_rate + (start_rate - end_rate) * 0.5 * (1.0 + np.cos(np.pi * us))
    weights = (rates[:-1] + rates[1:]) * 0.5
    cumulative = np.concatenate((np.array([0.0]), np.cumsum(weights)))
    cumulative /= cumulative[-1]
    inputs = np.rint(cumulative * n_samples).astype(int)
    mean_rate = float(np.mean(rates))
    n_out = max(int(round(n_samples / mean_rate)), 1)
    outputs = np.rint(us * n_out).astype(int)
    inputs[0] = 0
    outputs[0] = 0
    inputs[-1] = n_samples
    outputs[-1] = n_out
    for index in range(1, len(inputs)):
        if inputs[index] < inputs[index - 1]:
            inputs[index] = inputs[index - 1]
        if outputs[index] < outputs[index - 1]:
            outputs[index] = outputs[index - 1]
    inputs[-1] = n_samples
    return [(int(src), int(dst)) for src, dst in zip(inputs, outputs, strict=True)]


def glide_stretch(
    audio: np.ndarray,
    sr: int,
    start_rate: float,
    end_rate: float = 1.0,
) -> FloatArray:
    """Ease the stretch from ``start_rate`` to ``end_rate`` across the whole slice.

    The curve is a cosine. Rubber Band's time map plays it; a stepped stretch
    is only the fallback when that command is missing.
    """
    channels = _as_channels(audio)
    if abs(start_rate - end_rate) < 1e-4 or channels.shape[-1] < 2:
        return channels
    _add_bundled_rubberband()
    try:
        import pyrubberband as pyrb

        stretched = [
            _glide_channel(pyrb, channel, sr, start_rate, end_rate) for channel in channels
        ]
        return np.stack(stretched, axis=0).astype(np.float32, copy=False)
    except Exception as exc:
        logger.warning("Rubber Band glide is unavailable (%s); using stepped stretches", exc)
    return _stepped_glide(channels, sr, start_rate, end_rate)


def _glide_channel(
    pyrb: object,
    channel: NDArray[np.float32],
    sr: int,
    start_rate: float,
    end_rate: float,
) -> NDArray[np.float32]:
    """Stretch one channel with Rubber Band's time map."""
    mono = np.asarray(channel, dtype=np.float32)
    time_map = glide_time_map(int(mono.shape[0]), start_rate, end_rate)
    stretch = pyrb.timemap_stretch  # type: ignore[attr-defined]
    stretched = stretch(mono, sr, time_map, rbargs={"--fine": ""})
    return np.asarray(stretched, dtype=np.float32)


def _stepped_glide(
    channels: FloatArray,
    sr: int,
    start_rate: float,
    end_rate: float,
) -> FloatArray:
    """Sixteen short constant-rate stretches that follow the same ease."""
    steps = 16
    us = np.linspace(0.0, 1.0, steps)
    rates = end_rate + (start_rate - end_rate) * 0.5 * (1.0 + np.cos(np.pi * us))
    edges = np.linspace(0, channels.shape[-1], steps + 1).astype(int)
    pieces: list[NDArray[np.float32]] = []
    for channel in channels:
        parts: list[NDArray[np.float32]] = []
        for index, rate in enumerate(rates):
            piece = channel[int(edges[index]) : int(edges[index + 1])]
            if piece.size == 0:
                continue
            parts.append(_stretch_channel(piece, sr, float(rate)))
        pieces.append(np.concatenate(parts) if parts else channel)
    return np.stack(pieces, axis=0).astype(np.float32, copy=False)


def stretch_by_rate(audio: np.ndarray, sr: int, rate: float) -> FloatArray:
    """Time-stretch channel-first audio. ``rate`` above 1 shortens it."""
    if rate <= 0:
        raise ValueError("stretch rate must be positive")
    channels = _as_channels(audio)
    if abs(rate - 1.0) < 1e-4:
        return channels
    stretched = [_stretch_channel(channel, sr, rate) for channel in channels]
    return np.stack(stretched, axis=0).astype(np.float32, copy=False)


def _stretch_channel(channel: NDArray[np.float32], sr: int, rate: float) -> NDArray[np.float32]:
    """Stretch one mono channel, preferring Rubber Band."""
    _add_bundled_rubberband()
    try:
        import pyrubberband as pyrb

        stretched = pyrb.time_stretch(
            np.asarray(channel, dtype=np.float32),
            sr,
            rate,
            rbargs={"--fine": ""},
        )
        return np.asarray(stretched, dtype=np.float32)
    except Exception as exc:
        logger.warning("Rubber Band is unavailable (%s); using librosa time stretch", exc)
    import librosa

    stretched = librosa.effects.time_stretch(np.asarray(channel, dtype=np.float32), rate=rate)
    return np.asarray(stretched, dtype=np.float32)


def _add_bundled_rubberband() -> None:
    """Put a downloaded Rubber Band CLI on PATH when it sits in tools/."""
    root = project_root() / "tools" / "rubberband"
    if not root.is_dir():
        return
    for path in root.rglob("rubberband.exe"):
        folder = str(path.parent)
        current = os.environ.get("PATH", "")
        if folder not in current.split(os.pathsep):
            os.environ["PATH"] = folder + os.pathsep + current
        return


def _as_channels(audio: np.ndarray) -> FloatArray:
    """Return audio as ``(channels, samples)``."""
    array = np.asarray(audio, dtype=np.float32)
    if array.ndim == 1:
        return array.reshape(1, -1)
    if array.shape[0] <= 8:
        return np.ascontiguousarray(array)
    return np.ascontiguousarray(array.T)
