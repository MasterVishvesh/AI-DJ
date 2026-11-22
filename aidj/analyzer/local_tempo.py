"""Local tempo, fitted in short windows so a tempo change does not spoil the rest.

The song-length grid stays in ``grid_bpm``. Mix points should use the segment
that actually contains them. A segment is reliable when its own beats sit on
its own grid.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.stats import theilslopes

from aidj.analyzer.beat_grid import find_beat_faults
from aidj.schemas import LocalTempo, SongProfile, TimeSpan

_BEATS_PER_BAR = 4
_BARS_PER_WINDOW = 4
_WINDOW_BEATS = _BEATS_PER_BAR * _BARS_PER_WINDOW
_STEP_BEATS = _BEATS_PER_BAR
_MERGE_RATIO = 0.005
_RELIABLE_MS = 25.0
_RELIABLE_FRACTION = 0.90
_MAX_FAULTS = 1
_STEADY_RESIDUAL_MS = 25.0
_MIN_BEATS = 8

Direction = Literal["in", "out"]


def build_local_tempo_map(beat_times: list[float]) -> list[LocalTempo]:
    """Fit a 4-bar grid every bar, then merge windows within 0.5 percent BPM.

    A window whose beats do not sit on one line is left out, so a tempo change
    becomes the gap between two steady segments.
    """
    times = _times(beat_times)
    windows = _windows(times)
    if not windows:
        return []
    return _grow_segments(times, windows)


def reliable_regions(beat_times: list[float], segments: list[LocalTempo]) -> list[TimeSpan]:
    """Return steady spans whose own grid agrees with the detected beats.

    At least 90 percent of the beats must land within 25 ms, and the span may
    contain at most one doubled or missing beat. A long segment that fails is
    split back into the 4-bar windows that pass.
    """
    times = _times(beat_times)
    regions: list[TimeSpan] = []
    for segment in segments:
        if _segment_is_reliable(times, segment):
            regions.append(_span_from(segment))
            continue
        regions.extend(_reliable_windows(times, segment))
    return _merge_spans(regions, times)


def get_local_tempo(profile: SongProfile, time: float) -> float | None:
    """Return the local BPM at ``time``, in beats per minute."""
    segment = _segment_at(profile.local_tempo_map, time)
    if segment is None:
        return None
    return float(segment.local_bpm)


def get_local_grid(profile: SongProfile, time: float) -> LocalTempo | None:
    """Return the local tempo line at ``time``.

    Beat number ``k`` in that segment falls at
    ``local_offset + k * 60 / local_bpm``.
    """
    return _segment_at(profile.local_tempo_map, time)


def transition_tempo_ratio(
    outgoing: SongProfile,
    mix_out_time: float,
    incoming: SongProfile,
    mix_in_time: float,
) -> float | None:
    """Incoming local BPM divided by the outgoing local BPM."""
    out_bpm = get_local_tempo(outgoing, mix_out_time)
    in_bpm = get_local_tempo(incoming, mix_in_time)
    if out_bpm is None or in_bpm is None or out_bpm <= 0:
        return None
    return in_bpm / out_bpm


def max_overlap_bars(profile: SongProfile, mix_point: float, direction: Direction) -> float:
    """Bars of one reliable tempo available from ``mix_point``.

    ``out`` looks backward. ``in`` looks forward. Zero when the point is not
    inside a reliable segment.
    """
    fallback = profile.bpm or profile.grid_bpm
    best = 0.0
    for region in profile.grid_reliable_regions:
        best = max(best, _bars_from(region, mix_point, direction, fallback))
    return best


def _windows(times: NDArray[np.float64]) -> list[tuple[int, int, float]]:
    """Each 4-bar window as start index, end index, and fitted BPM."""
    found: list[tuple[int, int, float]] = []
    if times.size < _WINDOW_BEATS:
        fitted = _fit_indices(times, 0, int(times.size))
        if fitted is not None:
            found.append((0, int(times.size), fitted.local_bpm))
        return found
    start = 0
    while start + _WINDOW_BEATS <= times.size:
        fitted = _fit_indices(times, start, start + _WINDOW_BEATS)
        chunk = times[start : start + _WINDOW_BEATS]
        on_grid = fitted is not None and _fraction_on_grid(
            chunk, fitted.local_offset, fitted.local_bpm
        )
        if on_grid and fitted is not None:
            found.append((start, start + _WINDOW_BEATS, fitted.local_bpm))
        start += _STEP_BEATS
    return found


def _grow_segments(
    times: NDArray[np.float64],
    windows: list[tuple[int, int, float]],
) -> list[LocalTempo]:
    """Merge neighbouring windows while the combined line stays within 25 ms.

    A slow drift can keep every step inside 0.5 percent and still walk off one
    straight line. The merge stops there. A window that still overlaps the
    segment is skipped, and the next segment starts at the next free window.
    """
    segments: list[LocalTempo] = []
    run_start, run_end, previous_bpm = windows[0]
    current = _fit_slice(times, run_start, run_end)
    for start, end, bpm in windows[1:]:
        trial = None
        if current is not None and start <= run_end and _bpm_close(previous_bpm, bpm):
            trial = _fit_slice(times, run_start, end)
        if _accepts_extension(current, trial):
            run_end = end
            current = trial
            previous_bpm = bpm
            continue
        if start < run_end:
            continue
        if current is not None:
            segments.append(current)
        run_start, run_end, previous_bpm = start, end, bpm
        current = _fit_slice(times, start, end)
    if current is not None:
        segments.append(current)
    return segments


def _accepts_extension(current: LocalTempo | None, trial: LocalTempo | None) -> bool:
    """True when adding the next window still leaves one steady line."""
    if current is None or trial is None:
        return False
    if trial.local_residual_ms > _STEADY_RESIDUAL_MS:
        return False
    return _bpm_close(current.local_bpm, trial.local_bpm)


def _fit_slice(
    times: NDArray[np.float64],
    start_index: int,
    end_index: int,
) -> LocalTempo | None:
    """Fit one steady segment from a slice of the beat list."""
    return _fit_indices(times, start_index, end_index)


def _fit_indices(
    times: NDArray[np.float64],
    start_index: int,
    end_index: int,
) -> LocalTempo | None:
    """Robust line through beats ``start_index`` up to ``end_index``."""
    if end_index - start_index < _MIN_BEATS:
        return None
    chunk = times[start_index:end_index]
    indices = np.arange(chunk.size, dtype=float)
    slope, intercept, _, _ = theilslopes(chunk, indices)
    period = float(slope)
    if not np.isfinite(period) or period <= 0:
        return None
    bpm = round(60.0 / period, 3)
    period = 60.0 / bpm
    offset = float(np.median(chunk - indices * period))
    residual_ms = float(np.median(_nearest_error(chunk, offset, period)) * 1000.0)
    return LocalTempo(
        start=float(chunk[0]),
        end=float(chunk[-1]),
        local_bpm=bpm,
        local_offset=offset,
        local_residual_ms=round(residual_ms, 2),
    )


def _segment_is_reliable(times: NDArray[np.float64], segment: LocalTempo) -> bool:
    """True when this segment's beats agree with the segment's own grid."""
    local = times[(times >= segment.start - 1e-6) & (times <= segment.end + 1e-6)]
    return _beats_are_reliable(local, segment.local_offset, segment.local_bpm)


def _reliable_windows(times: NDArray[np.float64], segment: LocalTempo) -> list[TimeSpan]:
    """4-bar windows inside a segment that failed as a whole."""
    local_index = np.flatnonzero(
        (times >= segment.start - 1e-6) & (times <= segment.end + 1e-6)
    )
    spans: list[TimeSpan] = []
    start = 0
    while start + _WINDOW_BEATS <= local_index.size:
        chosen = local_index[start : start + _WINDOW_BEATS]
        fitted = _fit_indices(times, int(chosen[0]), int(chosen[-1]) + 1)
        if fitted is not None and _beats_are_reliable(
            times[chosen], fitted.local_offset, fitted.local_bpm
        ):
            spans.append(_span_from(fitted))
        start += _STEP_BEATS
    return _merge_spans(spans, times)


def _fraction_on_grid(times: NDArray[np.float64], offset: float, bpm: float) -> bool:
    """True when at least 90 percent of these beats are within 25 ms of the grid."""
    if times.size < _MIN_BEATS or bpm <= 0:
        return False
    period = 60.0 / bpm
    within = _nearest_error(times, offset, period) * 1000.0 <= _RELIABLE_MS
    return float(np.mean(within)) >= _RELIABLE_FRACTION


def _beats_are_reliable(times: NDArray[np.float64], offset: float, bpm: float) -> bool:
    """90 percent within 25 ms, and no more than one doubled or missing beat."""
    if not _fraction_on_grid(times, offset, bpm):
        return False
    faults = find_beat_faults(times.tolist())
    return len(faults) <= _MAX_FAULTS


def _merge_spans(spans: list[TimeSpan], times: NDArray[np.float64]) -> list[TimeSpan]:
    """Join neighbours that share a tempo, touch, and still pass the beat test.

    A joined span is kept only when it still has at most one doubled or missing
    beat. Otherwise the two spans stay separate.
    """
    merged: list[TimeSpan] = []
    for span in spans:
        if not merged:
            merged.append(span)
            continue
        previous = merged[-1]
        if _can_join(previous, span, times):
            merged[-1] = TimeSpan(
                start=previous.start,
                end=max(previous.end, span.end),
                local_bpm=previous.local_bpm,
                local_offset=previous.local_offset,
            )
            continue
        if span.start < previous.end - 1e-3:
            trimmed = _trimmed_span(span, previous.end, times)
            if trimmed is not None:
                merged.append(trimmed)
            continue
        merged.append(span)
    return merged


def _trimmed_span(
    span: TimeSpan,
    start: float,
    times: NDArray[np.float64],
) -> TimeSpan | None:
    """The part of ``span`` after ``start``, when that part is still reliable."""
    bpm = span.local_bpm
    offset = span.local_offset
    if bpm is None or offset is None or start >= span.end:
        return None
    local = times[(times >= start - 1e-6) & (times <= span.end + 1e-6)]
    if not _beats_are_reliable(local, offset, bpm):
        return None
    return TimeSpan(start=float(local[0]), end=float(local[-1]), local_bpm=bpm, local_offset=offset)


def _can_join(previous: TimeSpan, span: TimeSpan, times: NDArray[np.float64]) -> bool:
    """True when two spans can become one reliable segment."""
    bpm = previous.local_bpm
    offset = previous.local_offset
    if bpm is None or offset is None or not _bpm_close(bpm, span.local_bpm or 0.0):
        return False
    if span.start > previous.end + 1e-3:
        return False
    local = times[(times >= previous.start - 1e-6) & (times <= max(previous.end, span.end) + 1e-6)]
    return _beats_are_reliable(local, offset, bpm)


def _span_from(segment: LocalTempo) -> TimeSpan:
    """Copy a fitted segment into the reliable-region shape."""
    return TimeSpan(
        start=segment.start,
        end=segment.end,
        local_bpm=segment.local_bpm,
        local_offset=segment.local_offset,
    )


def _segment_at(segments: list[LocalTempo], time: float) -> LocalTempo | None:
    """The segment that contains ``time``. A shared edge belongs to the later one."""
    for segment in segments:
        if segment.start - 1e-6 <= time < segment.end - 1e-6:
            return segment
    if segments and abs(time - segments[-1].end) <= 1e-3:
        return segments[-1]
    return None


def _bars_from(
    region: TimeSpan,
    mix_point: float,
    direction: Direction,
    fallback_bpm: float | None = None,
) -> float:
    """Bars from ``mix_point`` to the edge of ``region`` in ``direction``.

    The last detected beat closes its bar, so a run of 64 beats counts as 16 bars.
    """
    bpm = region.local_bpm or fallback_bpm
    if bpm is None or bpm <= 0:
        return 0.0
    period = 60.0 / bpm
    if mix_point < region.start - 1e-3 or mix_point > region.end + period + 1e-3:
        return 0.0
    bar = 4.0 * period
    if direction == "out":
        span = min(mix_point, region.end) - region.start
        if mix_point >= region.end - 1e-3:
            span += period
        return max(0.0, span / bar)
    span = region.end - max(mix_point, region.start) + period
    return max(0.0, span / bar)


def _bpm_close(left: float, right: float) -> bool:
    """True when two tempos differ by less than 0.5 percent."""
    if left <= 0 or right <= 0:
        return False
    return abs(left - right) / min(left, right) < _MERGE_RATIO


def _nearest_error(
    times: NDArray[np.float64],
    offset: float,
    period: float,
) -> NDArray[np.float64]:
    """Absolute distance from each beat to the nearest grid line."""
    nearest = np.round((times - offset) / period)
    return np.abs(times - (offset + nearest * period))


def _times(beat_times: list[float]) -> NDArray[np.float64]:
    """Sort finite beat times and drop duplicates closer than one millisecond."""
    values = sorted(float(value) for value in beat_times if np.isfinite(value))
    unique: list[float] = []
    for value in values:
        if not unique or value - unique[-1] > 1e-3:
            unique.append(value)
    return np.asarray(unique, dtype=float)
