"""Diagnostics and a refined beat grid on top of the tracker's beat times.

Display BPM stays the tracker's median tempo. The grid is a robust line
``t = offset + k / grid_bpm * 60`` through the regular stretches. Step 7
should follow this grid, not the rounded BPM.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.stats import theilslopes

from aidj.schemas import PhraseTempo

_OUTLIER_RATIO = 0.08
_DOUBLE_RATIO = 0.65
_MISSING_RATIO = 1.35
_STABLE_RESIDUAL_MS = 15.0
_STABLE_SPREAD_MS = 20.0
_BARS_PER_PHRASE = 8
_BEATS_PER_BAR = 4


@dataclass(frozen=True)
class BeatDiagnostics:
    """How even the detected beat intervals are."""

    first_beat_time: float
    last_beat_time: float
    median_interval: float
    mean_interval: float
    interval_std: float
    outlier_fraction: float
    longest_gap: float
    beat_count: int
    expected_beat_count: int


@dataclass(frozen=True)
class BeatFault:
    """One place the tracker doubled a beat or skipped one."""

    kind: str
    time: float
    gap: float
    missing_count: int = 0


@dataclass
class BeatGridFit:
    """A refined tempo line plus the diagnostics that explain it."""

    grid_bpm: float | None
    grid_offset: float | None
    grid_residual_ms: float | None
    tempo_stable: bool
    diagnostics: BeatDiagnostics | None
    faults: list[BeatFault] = field(default_factory=list)
    phrases: list[PhraseTempo] = field(default_factory=list)
    period: float | None = None
    failed_criteria: list[str] = field(default_factory=list)
    region_flags: list[tuple[float, float, bool]] = field(default_factory=list)
    reliable_spans: list[tuple[float, float]] = field(default_factory=list)

    def grid_times(self, start: float, end: float) -> list[float]:
        """Return fitted beat times from ``start`` through ``end``."""
        if self.grid_offset is None or self.period is None or self.period <= 0:
            return []
        first = int(np.ceil((start - self.grid_offset) / self.period - 1e-9))
        last = int(np.floor((end - self.grid_offset) / self.period + 1e-9))
        return [float(self.grid_offset + index * self.period) for index in range(first, last + 1)]


def diagnose_beats(beat_times: list[float], duration: float = 0.0) -> BeatDiagnostics | None:
    """Summarize beat spacing. ``expected_beat_count`` uses the median gap over the span."""
    times = _times(beat_times)
    if times.size < 2:
        return None
    gaps = np.diff(times)
    median = float(np.median(gaps))
    if median <= 0:
        return None
    span = float(times[-1] - times[0])
    length = duration if duration > span else span
    expected = int(round(length / median))
    if duration <= 0:
        expected = int(round(span / median)) + 1
    far = np.abs(gaps - median) > (_OUTLIER_RATIO * median)
    return BeatDiagnostics(
        first_beat_time=float(times[0]),
        last_beat_time=float(times[-1]),
        median_interval=median,
        mean_interval=float(np.mean(gaps)),
        interval_std=float(np.std(gaps)),
        outlier_fraction=float(np.mean(far)),
        longest_gap=float(np.max(gaps)),
        beat_count=int(times.size),
        expected_beat_count=expected,
    )


def find_beat_faults(beat_times: list[float]) -> list[BeatFault]:
    """Return doubled beats and gaps that skip one or more beats."""
    times = _times(beat_times)
    if times.size < 2:
        return []
    gaps = np.diff(times)
    median = float(np.median(gaps))
    if median <= 0:
        return []
    faults: list[BeatFault] = []
    for index, gap in enumerate(gaps):
        gap_value = float(gap)
        if gap_value < _DOUBLE_RATIO * median:
            faults.append(BeatFault("doubled", float(times[index + 1]), gap_value))
            continue
        if gap_value > _MISSING_RATIO * median:
            missing = max(1, int(round(gap_value / median)) - 1)
            faults.append(BeatFault("missing", float(times[index]), gap_value, missing))
    return faults


def refine_beat_grid(beat_times: list[float], duration: float = 0.0) -> BeatGridFit:
    """Fit ``t = offset + k * period`` through the regular beats.

    Doubled and missing beats are left out of the fit. ``tempo_stable`` is true
    when the typical error is under 15 ms, 95 percent of the beats land within
    20 ms, and every beat before the final 8 bars is within 20 ms. Doubled hits
    are reported on their own and do not flip the flag. A fade in the last
    phrase can drift without marking the whole song unstable.
    """
    diagnostics = diagnose_beats(beat_times, duration)
    faults = find_beat_faults(beat_times)
    times = _times(beat_times)
    empty = BeatGridFit(
        None,
        None,
        None,
        False,
        diagnostics,
        faults,
        failed_criteria=["not enough beats to fit a grid"],
    )
    if diagnostics is None or times.size < 4:
        end = duration if duration > 0 else (float(times[-1]) if times.size else 0.0)
        if times.size >= 2 and end > 0:
            empty.region_flags = _eight_second_flags(times, end)
            empty.reliable_spans = _merge_reliable(empty.region_flags)
        return empty
    indices, kept = _inlier_index(times, diagnostics.median_interval)
    if kept.size < 4:
        return empty
    slope, intercept, _, _ = theilslopes(kept, indices)
    period = float(slope)
    if not np.isfinite(period) or period <= 0:
        return empty
    grid_bpm = round(60.0 / period, 3)
    period = 60.0 / grid_bpm
    offset = float(np.median(kept - indices * period))
    residuals = _residuals(times, offset, period)
    residual_ms = float(np.median(residuals) * 1000.0)
    spread_ms = float(np.percentile(residuals, 95) * 1000.0)
    body = _body_residuals(times, residuals, faults, period)
    body_ms = float(np.max(body) * 1000.0) if body.size else residual_ms
    failed = _failed_criteria(residual_ms, spread_ms, body_ms)
    stable = not failed
    end = duration if duration > float(times[-1]) else float(times[-1])
    phrases = [] if stable else _phrase_tempos(times, offset, period, end)
    flags = _region_flags(times, residuals, faults, offset, period, end)
    return BeatGridFit(
        grid_bpm=grid_bpm,
        grid_offset=offset,
        grid_residual_ms=residual_ms,
        tempo_stable=stable,
        diagnostics=diagnostics,
        faults=faults,
        phrases=phrases,
        period=period,
        failed_criteria=failed,
        region_flags=flags,
        reliable_spans=_merge_reliable(flags),
    )


def snap_beats_to_onsets(
    audio: np.ndarray,
    sample_rate: int,
    beat_times: list[float],
    window_ms: float = 20.0,
) -> tuple[list[float], list[float]]:
    """Move each beat to the nearest onset peak inside ``window_ms``.

    Returns the snapped times and how far each beat moved, in milliseconds.
    Beats with no onset in the window stay put.
    """
    import librosa

    from aidj.analyzer.beat_tracker import to_mono

    times = _times(beat_times)
    if times.size == 0:
        return [], []
    mono = to_mono(audio)
    hop = 128
    envelope = librosa.onset.onset_strength(y=mono, sr=sample_rate, hop_length=hop)
    onset_times = librosa.times_like(envelope, sr=sample_rate, hop_length=hop)
    window = window_ms / 1000.0
    snapped: list[float] = []
    moved_ms: list[float] = []
    for beat in times:
        choice = onset_times[np.abs(onset_times - beat) <= window]
        strength = envelope[np.abs(onset_times - beat) <= window]
        if choice.size == 0 or float(np.max(strength)) <= 0:
            snapped.append(float(beat))
            moved_ms.append(0.0)
            continue
        peak = float(choice[int(np.argmax(strength))])
        snapped.append(peak)
        moved_ms.append((peak - float(beat)) * 1000.0)
    return snapped, moved_ms


def format_faults(name: str, fit: BeatGridFit) -> list[str]:
    """Lines describing doubled and missing beats for one song."""
    if fit.diagnostics is None:
        return [f"{name}: not enough beats"]
    diagnostics = fit.diagnostics
    lines = [
        (
            f"{name}: {diagnostics.beat_count} beats, "
            f"expected {diagnostics.expected_beat_count} from the median interval "
            f"{diagnostics.median_interval:.3f}s"
        )
    ]
    doubled = [fault for fault in fit.faults if fault.kind == "doubled"]
    missing = [fault for fault in fit.faults if fault.kind == "missing"]
    lines.append(f"  doubled beats: {len(doubled)}")
    for fault in doubled[:12]:
        lines.append(f"    at {fault.time:.2f}s  gap {fault.gap:.3f}s")
    if len(doubled) > 12:
        lines.append(f"    ... {len(doubled) - 12} more")
    missing_beats = sum(fault.missing_count for fault in missing)
    lines.append(f"  missing beats: {missing_beats} in {len(missing)} gaps")
    for fault in missing[:12]:
        lines.append(
            f"    after {fault.time:.2f}s  gap {fault.gap:.3f}s  missing {fault.missing_count}"
        )
    if len(missing) > 12:
        lines.append(f"    ... {len(missing) - 12} more")
    return lines


def _inlier_index(
    times: NDArray[np.float64],
    median: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Give each regular beat an integer pulse index, skipping doubled beats."""
    indices = [0.0]
    kept = [float(times[0])]
    position = 0
    for index, gap in enumerate(np.diff(times)):
        gap_value = float(gap)
        if gap_value < _DOUBLE_RATIO * median:
            continue
        steps = max(1, int(round(gap_value / median)))
        position += steps
        if abs(gap_value - steps * median) / median <= _OUTLIER_RATIO:
            indices.append(float(position))
            kept.append(float(times[index + 1]))
    return np.asarray(indices, dtype=float), np.asarray(kept, dtype=float)


def _body_residuals(
    times: NDArray[np.float64],
    residuals: NDArray[np.float64],
    faults: list[BeatFault],
    period: float,
) -> NDArray[np.float64]:
    """Residuals of beats before the last phrase, with doubled hits removed.

    The last 8 bars are allowed to drift. An extra hit between pulses is
    already listed as a doubled beat, so it does not decide the stable flag.
    """
    phrase = period * _BEATS_PER_BAR * _BARS_PER_PHRASE
    keep = times <= float(times[-1]) - phrase + 1e-9
    for fault in faults:
        if fault.kind == "doubled":
            keep &= np.abs(times - fault.time) > 1e-3
    return residuals[keep]


def _phrase_tempos(
    times: NDArray[np.float64],
    offset: float,
    period: float,
    end: float,
) -> list[PhraseTempo]:
    """Estimate tempo on each 8-bar phrase, and mark phrases with no regular pulse."""
    phrase_length = period * _BEATS_PER_BAR * _BARS_PER_PHRASE
    phrases: list[PhraseTempo] = []
    start = offset
    first = float(times[0]) if times.size else offset
    while start > first:
        start -= phrase_length
    while start < end - period:
        stop = min(end, start + phrase_length)
        local = times[(times >= start) & (times < stop)]
        if local.size == 0:
            start = stop
            continue
        label_start = max(float(start), float(times[0]))
        phrases.append(_one_phrase(label_start, float(stop), local))
        start = stop
    return phrases


def _one_phrase(start: float, end: float, times: NDArray[np.float64]) -> PhraseTempo:
    """Tempo for one phrase. Too few regular gaps means the phrase has no pulse."""
    if times.size < 8:
        return PhraseTempo(start=start, end=end, bpm=None, regular=False)
    gaps = np.diff(times)
    median = float(np.median(gaps))
    if median <= 0:
        return PhraseTempo(start=start, end=end, bpm=None, regular=False)
    close = np.abs(gaps - median) <= _OUTLIER_RATIO * median
    if int(np.sum(close)) < max(4, int(0.7 * gaps.size)):
        return PhraseTempo(start=start, end=end, bpm=None, regular=False)
    indices = np.arange(times.size, dtype=float)
    slope, _, _, _ = theilslopes(times, indices)
    period = float(slope) if np.isfinite(slope) and slope > 0 else median
    bpm = round(60.0 / period, 3)
    return PhraseTempo(start=start, end=end, bpm=bpm, regular=True)


def _residuals(times: NDArray[np.float64], offset: float, period: float) -> NDArray[np.float64]:
    """Absolute distance from each time to the nearest grid line."""
    nearest = np.round((times - offset) / period)
    return np.abs(times - (offset + nearest * period))


def _times(beat_times: list[float]) -> NDArray[np.float64]:
    """Sort finite beat times."""
    values = [float(value) for value in beat_times if np.isfinite(value)]
    return np.asarray(sorted(values), dtype=float)


def format_stability(name: str, fit: BeatGridFit) -> list[str]:
    """Lines naming why the whole song is or is not one stable tempo, plus each phrase."""
    lines = [f"{name}: whole_song_stable={str(fit.tempo_stable).lower()}"]
    if fit.failed_criteria:
        lines.extend(f"  failed: {reason}" for reason in fit.failed_criteria)
    else:
        lines.append("  failed: none")
    if not fit.region_flags:
        lines.append("  regions: none")
    for start, end, reliable in fit.region_flags:
        state = "reliable" if reliable else "unreliable"
        lines.append(f"  {start:.1f}-{end:.1f}s  {state}")
    return lines


def _failed_criteria(residual_ms: float, spread_ms: float, body_ms: float) -> list[str]:
    """Name each whole-song check that the fitted grid does not pass."""
    failed: list[str] = []
    if residual_ms > _STABLE_RESIDUAL_MS:
        failed.append(f"typical error {residual_ms:.1f} ms is over 15 ms")
    if spread_ms > _STABLE_SPREAD_MS:
        failed.append(f"95 percent of beats are {spread_ms:.1f} ms off the grid, over 20 ms")
    if body_ms > _STABLE_SPREAD_MS + 0.5:
        failed.append(f"a beat before the last phrase is {body_ms:.1f} ms off the grid")
    return failed


def _region_flags(
    times: NDArray[np.float64],
    residuals: NDArray[np.float64],
    faults: list[BeatFault],
    offset: float,
    period: float,
    end: float,
) -> list[tuple[float, float, bool]]:
    """Mark each 8-bar phrase against the fitted grid."""
    phrase_length = period * _BEATS_PER_BAR * _BARS_PER_PHRASE
    start = offset
    first = float(times[0])
    while start > first:
        start -= phrase_length
    flags: list[tuple[float, float, bool]] = []
    while start < end - period:
        stop = min(end, start + phrase_length)
        chosen = (times >= start) & (times < stop)
        label_start = max(float(start), first)
        if float(stop) - label_start < period:
            start = stop
            continue
        reliable = _span_is_reliable(times[chosen], residuals[chosen], faults, float(start), stop)
        flags.append((label_start, float(stop), reliable))
        start = stop
    return flags


def _eight_second_flags(
    times: NDArray[np.float64],
    end: float,
) -> list[tuple[float, float, bool]]:
    """Mark 8-second windows when no song-length grid could be fitted."""
    start = float(times[0])
    flags: list[tuple[float, float, bool]] = []
    while start < end - 0.5:
        stop = min(end, start + 8.0)
        local = times[(times >= start) & (times < stop)]
        flags.append((start, float(stop), _local_window_reliable(local)))
        start = stop
    return flags


def _span_is_reliable(
    times: NDArray[np.float64],
    residuals: NDArray[np.float64],
    faults: list[BeatFault],
    start: float,
    stop: float,
) -> bool:
    """True when this phrase has a clean pulse within 20 ms of the fitted grid."""
    if times.size < 8 or residuals.size == 0:
        return False
    if float(np.max(residuals)) * 1000.0 > _STABLE_SPREAD_MS + 0.05:
        return False
    return not any(start - 1e-6 <= fault.time < stop for fault in faults)


def _local_window_reliable(times: NDArray[np.float64]) -> bool:
    """True when an 8-second window has its own even pulse and no beat faults."""
    if times.size < 8:
        return False
    if find_beat_faults(times.tolist()):
        return False
    indices = np.arange(times.size, dtype=float)
    slope, intercept, _, _ = theilslopes(times, indices)
    if not np.isfinite(slope) or slope <= 0:
        return False
    residuals = np.abs(times - (intercept + indices * slope))
    return float(np.max(residuals)) * 1000.0 <= _STABLE_SPREAD_MS + 0.05


def _merge_reliable(flags: list[tuple[float, float, bool]]) -> list[tuple[float, float]]:
    """Join neighboring reliable phrases into one span."""
    spans: list[tuple[float, float]] = []
    for start, end, reliable in flags:
        if not reliable:
            continue
        if spans and abs(spans[-1][1] - start) <= 1e-3:
            spans[-1] = (spans[-1][0], end)
            continue
        spans.append((start, end))
    return spans
