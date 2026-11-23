"""DJ moves. Each one returns the overlap audio and the parameters it used.

Stems are optional. A missing drum, bass, or vocal stem falls back to the full mix.
The tempo numbers are only good to a few percent, so the durations live in config.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy import signal

from aidj.config import settings
from aidj.engine.mixer import equal_power_blend, equal_power_fades, low_high_split
from aidj.engine.time_stretch import stretch_by_rate
from aidj.schemas import TransitionType
from aidj.timing import stage

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float32]
MoveLog = dict[str, float | str]
LIBRARY_MOVES = frozenset(
    {
        TransitionType.lowcut_layer_bass_swap,
        TransitionType.filter_sweep_bass_kill_drop,
        TransitionType.echo_cut_drop,
        TransitionType.buildup_drop,
        TransitionType.long_crossfade,
    }
)
BEATMATCHED_MOVES = frozenset(
    {
        TransitionType.lowcut_layer_bass_swap,
        TransitionType.filter_sweep_bass_kill_drop,
        TransitionType.buildup_drop,
    }
)
DROP_MOVES = frozenset(
    {
        TransitionType.filter_sweep_bass_kill_drop,
        TransitionType.echo_cut_drop,
        TransitionType.buildup_drop,
    }
)


class MoveResult(NamedTuple):
    """Rendered overlap audio and the parameters that produced it."""

    audio: FloatArray
    parameters: MoveLog


def render_prepared_move(
    kind: TransitionType,
    outgoing: np.ndarray,
    incoming: np.ndarray,
    sr: int,
    *,
    bpm: float,
    stretch_outgoing: float = 0.0,
    stretch_incoming: float = 0.0,
    stems_out: dict[str, np.ndarray] | None = None,
    stems_in: dict[str, np.ndarray] | None = None,
) -> MoveResult:
    """Stretch both tails toward the meeting tempo, then run one move.

    The outgoing tail is stretched before it is mixed. That is the pre-render.
    """
    rate_a = 1.0 + stretch_outgoing
    rate_b = 1.0 + stretch_incoming
    with stage("time_stretch"):
        left = stretch_by_rate(outgoing, sr, rate_a)
        right = stretch_by_rate(incoming, sr, rate_b)
        left, right = _fit_pair(left, right)
        out_stems = _stretch_stems(stems_out or {}, sr, rate_a, left.shape[-1])
        in_stems = _stretch_stems(stems_in or {}, sr, rate_b, right.shape[-1])
    with stage("filters_and_effects"):
        rendered = _dispatch(kind, left, right, sr, bpm, out_stems, in_stems)
    if "ramp" in rendered.parameters:
        cap = settings.move_max_stretch
        rendered.parameters["ramp"] = float(min(max(stretch_outgoing, -cap), cap))
    rendered.parameters["stretch_outgoing"] = float(stretch_outgoing)
    rendered.parameters["stretch_incoming"] = float(stretch_incoming)
    rendered.parameters["pre_rendered_tail"] = 1.0
    _log(kind, rendered.parameters)
    return rendered


def lowcut_layer_bass_swap(
    outgoing: np.ndarray,
    incoming: np.ndarray,
    sr: int,
    *,
    bpm: float,
    drums: np.ndarray | None = None,
    bass: np.ndarray | None = None,
) -> MoveResult:
    """Lay B's highs over A's drums and bass, swap the bass, then fade A out."""
    left, right = _fit_pair(outgoing, incoming)
    bed = _drum_bass_bed(left, drums, bass)
    high_b = _butter_highpass(right, sr, settings.move_lowcut_hz, settings.move_lowcut_order)
    swap = _swap_sample(left.shape[-1], sr, bpm)
    rise = np.linspace(0.15, 1.0, max(swap, 1), dtype=np.float64)
    mixed = left.copy()
    mixed[:, :swap] = bed[:, :swap] + high_b[:, :swap] * rise
    fade_len = left.shape[-1] - swap
    if fade_len > 0:
        fade_out, fade_in = equal_power_fades(fade_len)
        lows_a, highs_a = low_high_split(left[:, swap:], sr)
        lows_b, _highs_b = low_high_split(right[:, swap:], sr)
        ramp = _swap_ramp(fade_len, sr)
        lows = lows_a * (1.0 - ramp) + lows_b * ramp
        tail = highs_a * fade_out + right[:, swap:] * fade_in
        mixed[:, swap:] = (tail + lows).astype(np.float32, copy=False)
    swap_seconds = swap / sr
    return MoveResult(
        _limit(mixed),
        {
            "move": TransitionType.lowcut_layer_bass_swap.value,
            "highpass_hz": float(settings.move_lowcut_hz),
            "highpass_order": float(settings.move_lowcut_order),
            "swap_seconds": float(swap_seconds),
            "duration_seconds": left.shape[-1] / sr,
            "used_drum_bass_stems": 1.0 if drums is not None and bass is not None else 0.0,
        },
    )


def filter_sweep_bass_kill_drop(
    outgoing: np.ndarray,
    incoming: np.ndarray,
    sr: int,
    *,
    bpm: float,
) -> MoveResult:
    """Sweep A's highs open, kill the lows, and drop B on the bar line."""
    left, right = _fit_pair(outgoing, incoming)
    drop = _drop_sample(left.shape[-1], sr, settings.move_drop_seconds)
    swept = _low_sweep(left, sr, drop)
    killed = _kill_lows(swept, sr, drop, settings.move_bass_kill_seconds)
    dipped = _dip(killed, sr, drop, _dip_seconds())
    mixed = dipped
    mixed[:, drop:] = right[:, drop:]
    return MoveResult(
        _limit(mixed),
        {
            "move": TransitionType.filter_sweep_bass_kill_drop.value,
            "sweep_seconds": float(settings.move_drop_seconds),
            "bass_kill_seconds": float(settings.move_bass_kill_seconds),
            "dip_seconds": float(_dip_seconds()),
            "bar_line_seconds": drop / sr,
            "duration_seconds": left.shape[-1] / sr,
        },
    )


def echo_cut_drop(
    outgoing: np.ndarray,
    incoming: np.ndarray,
    sr: int,
    *,
    bpm: float,
) -> MoveResult:
    """Echo and high-pass A, cut it, let the tail ring, and drop B on the downbeat."""
    left, right = _fit_pair(outgoing, incoming)
    drop = _drop_sample(left.shape[-1], sr, settings.move_echo_seconds)
    beat = 60.0 / bpm if bpm > 0 else 0.5
    colored = _butter_highpass(left, sr, settings.move_lowcut_hz, 2)
    dry = _hard_cut(colored, sr, drop, settings.move_echo_cut_seconds)
    wet = _delay_reverb(colored, sr, 0.5 * beat)
    tail = _tail_only(wet, sr, drop, settings.move_echo_tail_seconds)
    mixed = dry + tail
    mixed[:, drop:] += right[:, drop:]
    return MoveResult(
        _limit(mixed),
        {
            "move": TransitionType.echo_cut_drop.value,
            "echo_seconds": float(settings.move_echo_seconds),
            "delay_seconds": float(0.5 * beat),
            "cut_seconds": float(settings.move_echo_cut_seconds),
            "tail_seconds": float(settings.move_echo_tail_seconds),
            "bar_line_seconds": drop / sr,
            "duration_seconds": left.shape[-1] / sr,
        },
    )


def buildup_drop(
    outgoing: np.ndarray,
    incoming: np.ndarray,
    sr: int,
    *,
    bpm: float,
    drums: np.ndarray | None = None,
    vocals: np.ndarray | None = None,
    ramp: float = 0.0,
) -> MoveResult:
    """Build over A's echo, roll B's percussion in, and drop B's hook on beat 1."""
    left, right = _fit_pair(outgoing, incoming)
    bar = 240.0 / bpm if bpm > 0 else 2.0
    drop = _build_drop_sample(left.shape[-1], sr, bar)
    swept = _low_sweep(left, sr, drop)
    echoed = swept + 0.45 * _delay_reverb(swept, sr, 0.5 * bar / 4.0)
    if vocals is not None:
        vocal = _fit_length(_as_channels(vocals), left.shape[-1])
        body = left - vocal
        voice = _delay_reverb(vocal, sr, 0.25 * bar)
        echoed = _low_sweep(body, sr, drop) + voice
    perc_source = drums if drums is not None else right
    perc = _butter_highpass(_fit_length(_as_channels(perc_source), right.shape[-1]), sr, 200.0, 2)
    roll = np.linspace(0.0, 0.35, max(drop, 1), dtype=np.float32)
    mixed = echoed
    mixed[:, :drop] += perc[:, :drop] * roll
    mixed[:, drop:] = right[:, drop:]
    return MoveResult(
        _limit(mixed),
        {
            "move": TransitionType.buildup_drop.value,
            "build_bars": float(settings.move_build_bars),
            "bar_line_seconds": drop / sr,
            "ramp": float(max(min(ramp, settings.move_max_stretch), -settings.move_max_stretch)),
            "used_drums": 1.0 if drums is not None else 0.0,
            "used_vocals": 1.0 if vocals is not None else 0.0,
            "duration_seconds": left.shape[-1] / sr,
        },
    )


def long_crossfade(
    outgoing: np.ndarray,
    incoming: np.ndarray,
    sr: int,
    *,
    bpm: float,
) -> MoveResult:
    """Equal-power fade with the tempos left where they are."""
    del bpm
    blended = equal_power_blend(outgoing, incoming)
    return MoveResult(
        blended,
        {
            "move": TransitionType.long_crossfade.value,
            "duration_seconds": blended.shape[-1] / sr,
            "tempo_lock": 0.0,
        },
    )


def _dispatch(
    kind: TransitionType,
    outgoing: FloatArray,
    incoming: FloatArray,
    sr: int,
    bpm: float,
    stems_out: dict[str, FloatArray],
    stems_in: dict[str, FloatArray],
) -> MoveResult:
    """Run the named move. Unknown names become a long crossfade."""
    if kind == TransitionType.lowcut_layer_bass_swap:
        return lowcut_layer_bass_swap(
            outgoing,
            incoming,
            sr,
            bpm=bpm,
            drums=stems_out.get("drums"),
            bass=stems_out.get("bass"),
        )
    if kind == TransitionType.filter_sweep_bass_kill_drop:
        return filter_sweep_bass_kill_drop(outgoing, incoming, sr, bpm=bpm)
    if kind == TransitionType.echo_cut_drop:
        return echo_cut_drop(outgoing, incoming, sr, bpm=bpm)
    if kind == TransitionType.buildup_drop:
        ramp = 0.0
        return buildup_drop(
            outgoing,
            incoming,
            sr,
            bpm=bpm,
            drums=stems_in.get("drums"),
            vocals=stems_out.get("vocals"),
            ramp=ramp,
        )
    return long_crossfade(outgoing, incoming, sr, bpm=bpm)


def _swap_sample(length: int, sr: int, bpm: float) -> int:
    """A bar line at least one bar before the end, where the bass changes over."""
    bar = int(round((240.0 / bpm if bpm > 0 else 2.0) * sr))
    bar = max(bar, 1)
    if length <= bar:
        return max(length // 2, 1)
    last = (length // bar) * bar
    swap = last - bar
    if swap < bar:
        swap = bar
    return min(swap, length - 1)


def _drop_sample(length: int, sr: int, approach: float) -> int:
    """Sample where B's first beat lands. It stays inside the buffer."""
    drop = int(round(approach * sr))
    return min(max(drop, 1), max(length - 1, 1))


def _build_drop_sample(length: int, sr: int, bar: float) -> int:
    """The last bar line in the build, where B's hook enters."""
    bar_samples = max(int(round(bar * sr)), 1)
    if length <= bar_samples:
        return max(length // 2, 1)
    return length - bar_samples


def _drum_bass_bed(
    outgoing: FloatArray,
    drums: np.ndarray | None,
    bass: np.ndarray | None,
) -> FloatArray:
    """A's drums plus bass when both stems exist, otherwise the full mix."""
    if drums is None or bass is None:
        return outgoing
    left = _fit_length(_as_channels(drums), outgoing.shape[-1])
    right = _fit_length(_as_channels(bass), outgoing.shape[-1])
    if left.shape[0] != outgoing.shape[0]:
        left = _match_channels(left, outgoing.shape[0])
    if right.shape[0] != outgoing.shape[0]:
        right = _match_channels(right, outgoing.shape[0])
    return (left + right).astype(np.float32, copy=False)


def _butter_highpass(audio: FloatArray, sr: int, cutoff: float, order: int) -> FloatArray:
    """Zero-phase Butterworth high-pass. Short slices keep the high band instead."""
    channels = _as_channels(audio)
    if channels.shape[-1] < max(sr // 20, 32) or cutoff <= 0 or cutoff >= sr / 2 - 50:
        _low, high = low_high_split(channels, sr, min(cutoff, sr / 2 - 50))
        return high
    sos = signal.butter(max(order, 1), cutoff, btype="highpass", fs=sr, output="sos")
    filtered = signal.sosfiltfilt(sos, channels, axis=-1)
    return filtered.astype(np.float32, copy=False)


def _low_sweep(audio: FloatArray, sr: int, until: int) -> FloatArray:
    """Turn the lows down across the approach. The highs stay on the same samples."""
    low, high = low_high_split(audio, sr)
    gain = np.ones(audio.shape[-1], dtype=np.float64)
    if until > 1:
        gain[:until] = np.linspace(1.0, 0.0, until, endpoint=True)
    gain[until:] = 0.0
    swept = high + low * gain
    return swept.astype(np.float32, copy=False)


def _kill_lows(audio: FloatArray, sr: int, drop: int, seconds: float) -> FloatArray:
    """Remove A's lows for a short stretch ending on the bar line."""
    low, high = low_high_split(audio, sr)
    start = max(0, drop - int(round(seconds * sr)))
    killed = low.copy()
    killed[:, start:drop] = 0.0
    return (high + killed).astype(np.float32, copy=False)


def _dip(audio: FloatArray, sr: int, drop: int, seconds: float) -> FloatArray:
    """A short level dip just before the drop. The bar line itself stays full."""
    dipped = audio.copy()
    width = int(round(seconds * sr))
    start = max(0, drop - width)
    if drop <= start:
        return dipped
    gain = np.linspace(1.0, 0.15, drop - start, endpoint=True, dtype=np.float32)
    dipped[:, start:drop] *= gain
    return dipped


def _dip_seconds() -> float:
    """The configured dip, held inside the 100 to 200 ms range."""
    low = settings.move_drop_dip_min_seconds
    high = settings.move_drop_dip_max_seconds
    return float(np.clip(settings.move_drop_dip_seconds, low, high))


def _hard_cut(audio: FloatArray, sr: int, drop: int, seconds: float) -> FloatArray:
    """Fade the dry signal to silence across the last few dozen milliseconds."""
    cut = audio.copy()
    width = max(int(round(seconds * sr)), 1)
    start = max(0, drop - width)
    if drop <= start:
        cut[:, drop:] = 0.0
        return cut
    gain = np.linspace(1.0, 0.0, drop - start, endpoint=True, dtype=np.float32)
    cut[:, start:drop] *= gain
    cut[:, drop:] = 0.0
    return cut


def _tail_only(audio: FloatArray, sr: int, drop: int, seconds: float) -> FloatArray:
    """Keep only the reflections that ring after the cut, and fade them out."""
    tail = np.zeros_like(audio)
    width = int(round(seconds * sr))
    end = min(audio.shape[-1], drop + max(width, 1))
    if end <= drop:
        return tail
    gain = np.linspace(1.0, 0.0, end - drop, endpoint=True, dtype=np.float32)
    tail[:, drop:end] = audio[:, drop:end] * gain
    return tail


def _delay_reverb(audio: FloatArray, sr: int, delay_seconds: float) -> FloatArray:
    """A half-beat delay plus a few short reflections."""
    channels = _as_channels(audio)
    wet = np.zeros_like(channels)
    delays = [delay_seconds, 0.037, 0.053, 0.071]
    levels = [0.55, 0.28, 0.2, 0.14]
    length = channels.shape[-1]
    for delay, level in zip(delays, levels, strict=False):
        shift = int(round(delay * sr))
        if shift <= 0 or shift >= length:
            continue
        wet[:, shift:] += channels[:, : length - shift] * level
    return wet.astype(np.float32, copy=False)


def _swap_ramp(length: int, sr: int) -> NDArray[np.float64]:
    """A short rise that hands the lows across at the start of this slice."""
    ramp = np.ones(length, dtype=np.float64)
    width = min(length, max(int(0.03 * sr), 2))
    _fade_out, fade_in = equal_power_fades(width)
    ramp[:width] = fade_in
    return ramp


def _stretch_stems(
    stems: dict[str, np.ndarray],
    sr: int,
    rate: float,
    length: int,
) -> dict[str, FloatArray]:
    """Stretch each stem with the same rate as its song and match the overlap."""
    fitted: dict[str, FloatArray] = {}
    for name, audio in stems.items():
        stretched = stretch_by_rate(audio, sr, rate)
        fitted[name] = _fit_length(_as_channels(stretched), length)
    return fitted


def _fit_pair(outgoing: np.ndarray, incoming: np.ndarray) -> tuple[FloatArray, FloatArray]:
    """Two buffers with the same channel count and length."""
    left = _as_channels(outgoing)
    right = _match_channels(_as_channels(incoming), left.shape[0])
    length = min(left.shape[-1], right.shape[-1])
    return left[:, :length], right[:, :length]


def _fit_length(audio: FloatArray, length: int) -> FloatArray:
    """Trim or pad the end so a stem matches the overlap."""
    if audio.shape[-1] == length:
        return audio
    if audio.shape[-1] > length:
        return audio[:, :length]
    pad = np.zeros((audio.shape[0], length - audio.shape[-1]), dtype=np.float32)
    return np.concatenate((audio, pad), axis=-1)


def _match_channels(audio: FloatArray, count: int) -> FloatArray:
    """Duplicate or mix channels so both songs share a layout."""
    if audio.shape[0] == count:
        return audio
    if audio.shape[0] == 1:
        return np.repeat(audio, count, axis=0)
    if count == 1:
        return np.mean(audio, axis=0, keepdims=True).astype(np.float32)
    return audio[:count]


def _as_channels(audio: np.ndarray) -> FloatArray:
    """Return audio as ``(channels, samples)``."""
    array = np.asarray(audio, dtype=np.float32)
    if array.ndim == 1:
        return array.reshape(1, -1)
    if array.shape[0] <= 8:
        return np.ascontiguousarray(array)
    return np.ascontiguousarray(array.T)


def _limit(audio: FloatArray) -> FloatArray:
    """Drop non-finite samples and keep the peak under full scale."""
    clean = np.nan_to_num(_as_channels(audio), nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(clean))) if clean.size else 0.0
    if peak > 0.99:
        clean = clean * np.float32(0.99 / peak)
    return clean.astype(np.float32, copy=False)


def _log(kind: TransitionType, parameters: MoveLog) -> None:
    """Write the move and its numbers. Both stretch percentages are included."""
    details = " ".join(f"{name}={value}" for name, value in parameters.items())
    logger.info("move %s %s", kind.value, details)
