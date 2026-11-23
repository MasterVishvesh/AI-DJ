"""Fades, EQ, and the transition effects. Filters are SciPy only."""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray
from scipy import signal

logger = logging.getLogger(__name__)

_LOW_HZ = 200.0
FloatArray = NDArray[np.float32]


def equal_power_fades(length: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fade-out and fade-in curves whose squares sum to 1."""
    if length <= 1:
        return np.ones(length), np.zeros(length)
    position = np.linspace(0.0, np.pi / 2.0, length, endpoint=True)
    fade_out = np.cos(position)
    fade_in = np.sin(position)
    return fade_out, fade_in


def linear_fades(length: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Straight fade-out and fade-in."""
    if length <= 1:
        return np.ones(length), np.zeros(length)
    fade_in = np.linspace(0.0, 1.0, length, endpoint=True)
    return 1.0 - fade_in, fade_in


def low_high_split(
    audio: np.ndarray,
    sr: int,
    cutoff: float = _LOW_HZ,
) -> tuple[FloatArray, FloatArray]:
    """Split audio into a band below ``cutoff`` and everything above it."""
    channels = _as_channels(audio)
    if channels.shape[-1] < 32 or cutoff <= 0 or cutoff >= sr / 2:
        return channels, np.zeros_like(channels)
    sos = signal.butter(4, cutoff, btype="lowpass", fs=sr, output="sos")
    low = signal.sosfiltfilt(sos, channels, axis=-1).astype(np.float32, copy=False)
    high = (channels - low).astype(np.float32, copy=False)
    return low, high


def highpass(audio: np.ndarray, sr: int, cutoff: float) -> FloatArray:
    """Return audio with frequencies below ``cutoff`` removed."""
    _low, high = low_high_split(audio, sr, cutoff)
    return high


def lowpass(audio: np.ndarray, sr: int, cutoff: float) -> FloatArray:
    """Return audio with frequencies above ``cutoff`` removed."""
    low, _high = low_high_split(audio, sr, cutoff)
    return low


def fade_vocal_band(audio: np.ndarray, sr: int, cutoff: float = _LOW_HZ) -> np.ndarray:
    """Fade the band above ``cutoff`` out across the clip. The low band stays."""
    low, high = low_high_split(audio, sr, cutoff)
    ramp = np.linspace(1.0, 0.0, high.shape[-1], dtype=np.float32)
    mixed = (low + high * ramp).astype(np.float32, copy=False)
    if np.asarray(audio).ndim == 1:
        return mixed.reshape(-1)
    return mixed


def vocal_gains(
    length: int,
    fade_outgoing: bool,
    incoming_fraction: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Gains that keep the outgoing and incoming vocals from sounding together.

    When the outgoing vocal is faded, it reaches zero at the midpoint and the
    incoming vocal stays silent until then. ``incoming_fraction`` holds the
    incoming vocal at zero until that point in the overlap.
    """
    gain_a = np.ones(length, dtype=np.float32)
    if fade_outgoing and length > 0:
        cut = max(length // 2, 1)
        gain_a[:cut] = np.linspace(1.0, 0.0, cut, endpoint=True, dtype=np.float32)
        gain_a[cut:] = 0.0
    gain_b = np.ones(length, dtype=np.float32)
    start = int(round(float(incoming_fraction) * length))
    start = min(max(start, 0), length)
    gain_b[:start] = 0.0
    if fade_outgoing:
        gain_b = np.where(gain_a > 1e-3, np.float32(0.0), gain_b).astype(np.float32)
    return gain_a, gain_b


def mix_scheduled_vocals(
    outgoing_body: np.ndarray,
    incoming_body: np.ndarray,
    outgoing_vocals: np.ndarray | None,
    incoming_vocals: np.ndarray | None,
    sr: int,
    fade_outgoing: bool,
    incoming_fraction: float,
) -> FloatArray:
    """Bass-swap the instrumentals, then add each vocal on its own schedule."""
    left, right = _pair(outgoing_body, incoming_body)
    body = apply_bass_swap(left, right, 0.0, left.shape[-1] / sr, sr)
    gain_a, gain_b = vocal_gains(body.shape[-1], fade_outgoing, incoming_fraction)
    mixed = body.copy()
    if outgoing_vocals is not None:
        mixed = _add_vocal(mixed, outgoing_vocals, gain_a)
    if incoming_vocals is not None:
        mixed = _add_vocal(mixed, incoming_vocals, gain_b)
    return _limit(mixed)


def _add_vocal(body: FloatArray, vocals: np.ndarray, gain: NDArray[np.float32]) -> FloatArray:
    """Add one vocal stem, shaped by ``gain``, matching the body's channels."""
    vocal = _match_channels(_as_channels(vocals), body.shape[0])
    width = min(body.shape[-1], vocal.shape[-1], int(gain.shape[0]))
    mixed = body.copy()
    mixed[:, :width] += vocal[:, :width] * gain[:width]
    return mixed


def apply_bass_swap(
    outgoing: np.ndarray,
    incoming: np.ndarray,
    overlap_start: float,
    overlap_end: float,
    sr: int,
) -> FloatArray:
    """Bring the incoming song in without its bass, then hand the bass over.

    ``overlap_start`` and ``overlap_end`` are seconds into both arrays, which
    already share the overlap timeline. The lows of the two songs are never
    played together at full level.
    """
    start, end = _sample_span(outgoing, sr, overlap_start, overlap_end)
    window_a = _as_channels(outgoing)[:, start:end]
    window_b = _match_channels(_as_channels(incoming)[:, start:end], window_a.shape[0])
    return _bass_swap_windows(window_a, window_b, sr)


def equal_power_blend(outgoing: np.ndarray, incoming: np.ndarray) -> FloatArray:
    """Crossfade two overlap slices with equal-power curves."""
    left, right = _pair(outgoing, incoming)
    fade_out, fade_in = equal_power_fades(left.shape[-1])
    mixed = left * fade_out + right * fade_in
    return _limit(mixed.astype(np.float32, copy=False))


def ducked_blend(outgoing: np.ndarray, incoming: np.ndarray, sr: int) -> FloatArray:
    """Overlap both songs with a plain fade.

    No filter is applied. A forward-and-back filter puts a scratch in front
    of each drum hit, so this fade leaves both songs untouched.
    """
    del sr
    return equal_power_blend(outgoing, incoming)


def echo_out(outgoing: np.ndarray, incoming: np.ndarray, sr: int) -> FloatArray:
    """Fade the outgoing song through a short echo while the next song enters."""
    left, right = _pair(outgoing, incoming)
    length = left.shape[-1]
    fade_out, fade_in = equal_power_fades(length)
    delay = max(int(0.25 * sr), 1)
    wet = np.zeros_like(left)
    feedback = 0.45
    for repeat in range(1, 6):
        shift = repeat * delay
        if shift >= length:
            break
        wet[:, shift:] += left[:, : length - shift] * (feedback**repeat)
    mixed = left * fade_out + wet * fade_out + right * fade_in
    return _limit(mixed.astype(np.float32, copy=False))


def filter_sweep(outgoing: np.ndarray, incoming: np.ndarray, sr: int) -> FloatArray:
    """Sweep a low-pass down across the outgoing song while the next song fades in."""
    left, right = _pair(outgoing, incoming)
    swept = _sweep_lowpass(left, sr)
    fade_out, fade_in = equal_power_fades(left.shape[-1])
    mixed = swept * fade_out + right * fade_in
    return _limit(mixed.astype(np.float32, copy=False))


def cut(outgoing: np.ndarray, incoming: np.ndarray, sr: int) -> FloatArray:
    """Switch from the outgoing song to the incoming song at the midpoint."""
    left, right = _pair(outgoing, incoming)
    length = left.shape[-1]
    midpoint = length // 2
    ramp = max(int(0.005 * sr), 1)
    mixed = left.copy()
    mixed[:, midpoint:] = right[:, midpoint:]
    fade_end = min(length, midpoint + ramp)
    if fade_end > midpoint:
        fade = np.linspace(0.0, 1.0, fade_end - midpoint, endpoint=True)
        mixed[:, midpoint:fade_end] = (
            left[:, midpoint:fade_end] * (1.0 - fade) + right[:, midpoint:fade_end] * fade
        )
    return _limit(mixed.astype(np.float32, copy=False))


def apply_stem_gains(
    stems: dict[str, np.ndarray],
    gains: dict[str, float],
) -> FloatArray | None:
    """Sum stems after applying a gain to each named stem. Empty when nothing loaded."""
    pieces = [stem * gains.get(name, 1.0) for name, stem in stems.items() if stem.size]
    if not pieces:
        return None
    width = max(piece.shape[-1] for piece in (_as_channels(piece) for piece in pieces))
    total = np.zeros((1, width), dtype=np.float32)
    for piece in pieces:
        channels = _as_channels(piece)
        total = _match_channels(total, channels.shape[0])
        length = min(width, channels.shape[-1])
        total[:, :length] += channels[:, :length]
    return _limit(total)


def _bass_swap_windows(outgoing: FloatArray, incoming: FloatArray, sr: int) -> FloatArray:
    """Equal-power the highs and hand the lows across at the midpoint."""
    outgoing, incoming = _pair(outgoing, incoming)
    low_a, high_a = low_high_split(outgoing, sr)
    low_b, high_b = low_high_split(incoming, sr)
    fade_out, fade_in = equal_power_fades(outgoing.shape[-1])
    highs = high_a * fade_out + high_b * fade_in
    low_fade = _midpoint_swap(outgoing.shape[-1], sr)
    lows = low_a * (1.0 - low_fade) + low_b * low_fade
    return _limit((highs + lows).astype(np.float32, copy=False))


def _midpoint_swap(length: int, sr: int) -> NDArray[np.float64]:
    """A curve that is 0, then rises through the midpoint, then stays at 1."""
    curve = np.zeros(length, dtype=np.float64)
    if length <= 1:
        return curve
    midpoint = length // 2
    ramp = max(int(0.02 * sr), 2)
    rise_start = max(0, midpoint - ramp // 2)
    rise_end = min(length, rise_start + ramp)
    curve[rise_end:] = 1.0
    if rise_end > rise_start:
        fade_out, fade_in = equal_power_fades(rise_end - rise_start)
        curve[rise_start:rise_end] = fade_in
        # Keep the outgoing low until the rise, so the two lows share one slot.
        curve[:rise_start] = 0.0
    return curve


def _sweep_lowpass(audio: FloatArray, sr: int) -> FloatArray:
    """Low-pass the audio in blocks, moving the cutoff from high to 200 Hz."""
    length = audio.shape[-1]
    blocks = 8
    edges = np.linspace(0, length, blocks + 1, dtype=int)
    output = np.zeros_like(audio)
    start_cutoff = min(8000.0, sr / 2 - 50.0)
    for index in range(blocks):
        begin, finish = int(edges[index]), int(edges[index + 1])
        if finish <= begin:
            continue
        fraction = index / max(blocks - 1, 1)
        cutoff = start_cutoff + (_LOW_HZ - start_cutoff) * fraction
        output[:, begin:finish] = lowpass(audio[:, begin:finish], sr, cutoff)
    return output


def _pair(outgoing: np.ndarray, incoming: np.ndarray) -> tuple[FloatArray, FloatArray]:
    """Two overlap slices with the same channel count and length."""
    left = _as_channels(outgoing)
    right = _match_channels(_as_channels(incoming), left.shape[0])
    length = min(left.shape[-1], right.shape[-1])
    return left[:, :length], right[:, :length]


def _sample_span(audio: np.ndarray, sr: int, start: float, end: float) -> tuple[int, int]:
    """Sample indexes for a time span, clamped to the audio."""
    length = _as_channels(audio).shape[-1]
    begin = int(np.clip(round(start * sr), 0, length))
    finish = int(np.clip(round(end * sr), begin, length))
    return begin, max(finish, begin + 1)


def _match_channels(audio: FloatArray, count: int) -> FloatArray:
    """Duplicate or drop channels so ``audio`` has ``count`` of them."""
    if audio.shape[0] == count:
        return audio
    if audio.shape[0] == 1:
        return np.repeat(audio, count, axis=0)
    if count == 1:
        return np.mean(audio, axis=0, keepdims=True).astype(np.float32)
    return audio[:count]


def _limit(audio: FloatArray) -> FloatArray:
    """Replace non-finite samples and pull the peak down below full scale."""
    clean = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(clean))) if clean.size else 0.0
    if peak > 0.99:
        logger.info("transition peak %.3f scaled to 0.99", peak)
        clean = clean * (0.99 / peak)
    return clean.astype(np.float32, copy=False)


def _as_channels(audio: np.ndarray) -> FloatArray:
    """Return audio as ``(channels, samples)``."""
    array = np.asarray(audio, dtype=np.float32)
    if array.ndim == 1:
        return array.reshape(1, -1)
    if array.shape[0] <= 8:
        return np.ascontiguousarray(array)
    return np.ascontiguousarray(array.T)
