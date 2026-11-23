"""One tempo curve for a play: hold, cosine glide, steady, glide, hold.

The entry ratio is the stretch used while this song is mixed in. It holds
through that overlap, eases to 1.0, and eases to the exit ratio before the
next overlap. A ratio within 1.5 percent of 1.0 is left at 1.0, so that end
has no glide. Short windows get shorter glides, still a cosine, sized so the
tempo does not step by more than 0.5 percent in one beat.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from aidj.config import settings
from aidj.engine.layout import as_audio
from aidj.engine.time_stretch import glide_source_seconds, glide_stretch, stretch_by_rate
from aidj.timing import stage

logger = logging.getLogger(__name__)

_STEP_LIMIT = 0.005


@dataclass(frozen=True)
class Segment:
    """One piece of the curve, in source seconds and output seconds."""

    source_start: float
    source_end: float
    output_start: float
    output_end: float
    start_rate: float
    end_rate: float


@dataclass(frozen=True)
class TempoMap:
    """The curve for one window, and the numbers to report."""

    entry_ratio: float
    exit_ratio: float
    glide_bars: float
    max_change_per_beat: float
    duration: float
    bpm: float
    entry_overlap: float
    exit_overlap: float
    segments: tuple[Segment, ...]

    def rate_at_output(self, output_time: float) -> float:
        """Instantaneous stretch at one output time. Above 1 plays faster."""
        if not self.segments:
            return 1.0
        if output_time <= 0.0:
            return self.segments[0].start_rate
        for segment in self.segments:
            if output_time <= segment.output_end + 1e-9:
                return _rate_on(segment, output_time)
        return self.segments[-1].end_rate

    def source_at_output(self, output_time: float) -> float:
        """Source time, measured from the window start, at an output time."""
        if not self.segments:
            return max(0.0, output_time)
        if output_time <= 0.0:
            return self.segments[0].source_start
        for segment in self.segments:
            if output_time <= segment.output_end + 1e-9:
                return _source_on(segment, output_time)
        return self.segments[-1].source_end

    def output_at_source(self, source_time: float) -> float:
        """Output time, measured from the window start, at a source time."""
        if not self.segments:
            return max(0.0, source_time)
        if source_time <= self.segments[0].source_start:
            return self.segments[0].output_start
        for segment in self.segments:
            if source_time <= segment.source_end + 1e-9:
                return _output_on(segment, source_time)
        return self.segments[-1].output_end


class MappedWindow(NamedTuple):
    """A window rendered through its curve, with the two overlap holds measured."""

    audio: np.ndarray
    entry_samples: int
    exit_samples: int
    curve: TempoMap


def snap_ratio(ratio: float) -> float:
    """1.0 when ``ratio`` is already within 1.5 percent. Otherwise ``ratio``."""
    if abs(ratio - 1.0) <= settings.glide_skip_ratio:
        return 1.0
    return float(ratio)


def glide_seconds(bpm: float, start_ratio: float, end_ratio: float) -> float:
    """Output seconds of the cosine from ``start_ratio`` to ``end_ratio``.

    Eight bars when the window has room. Never shorter than the cosine needs
    in order to stay under 0.5 percent per beat. Zero when the glide is skipped.
    """
    minimum = _minimum_glide(bpm, start_ratio, end_ratio)
    if minimum <= 0.0 or bpm <= 0:
        return 0.0
    wanted = settings.glide_bars * (240.0 / bpm)
    return float(max(wanted, minimum))


def build_curve(
    duration: float,
    bpm: float,
    entry_ratio: float,
    exit_ratio: float,
    entry_overlap: float,
    exit_overlap: float,
) -> TempoMap:
    """The continuous curve for a window of ``duration`` source seconds."""
    bpm = 120.0 if bpm <= 0 else float(bpm)
    duration = max(0.0, float(duration))
    entry = snap_ratio(entry_ratio)
    exit_ratio = snap_ratio(exit_ratio)
    entry_overlap = min(max(0.0, entry_overlap), duration)
    exit_overlap = min(max(0.0, exit_overlap), max(0.0, duration - entry_overlap))
    entry_glide, exit_glide, entry_overlap, exit_overlap = _fit_glides(
        duration,
        bpm,
        entry,
        exit_ratio,
        entry_overlap,
        exit_overlap,
    )
    segments = _segments(
        duration,
        entry,
        exit_ratio,
        entry_overlap,
        exit_overlap,
        entry_glide,
        exit_glide,
    )
    bar = 240.0 / bpm
    glide_bars = max(entry_glide, exit_glide) / bar
    curve = TempoMap(
        entry_ratio=entry,
        exit_ratio=exit_ratio,
        glide_bars=float(glide_bars),
        max_change_per_beat=0.0,
        duration=duration,
        bpm=bpm,
        entry_overlap=entry_overlap,
        exit_overlap=exit_overlap,
        segments=segments,
    )
    step = _max_step(curve)
    return TempoMap(
        entry_ratio=curve.entry_ratio,
        exit_ratio=curve.exit_ratio,
        glide_bars=curve.glide_bars,
        max_change_per_beat=step,
        duration=duration,
        bpm=bpm,
        entry_overlap=entry_overlap,
        exit_overlap=exit_overlap,
        segments=segments,
    )


def curve_for_stretches(
    duration: float,
    bpm: float,
    entry_stretch: float,
    exit_stretch: float,
    entry_overlap: float,
    exit_overlap: float,
) -> TempoMap:
    """The curve for one play. Stretches are the fractions already stored on a play."""
    return build_curve(
        duration,
        bpm,
        1.0 + entry_stretch,
        1.0 + exit_stretch,
        entry_overlap,
        exit_overlap,
    )


def map_window(audio: np.ndarray, sample_rate: int, curve: TempoMap) -> MappedWindow:
    """Render ``audio`` through ``curve``. The middle, at rate 1, is copied.

    ``entry_samples`` and ``exit_samples`` are the output lengths of the two
    constant-ratio holds. A later mix uses those slices and does not stretch
    them again.
    """
    source = as_audio(audio)
    if source.ndim == 2 and source.shape[0] > 1:
        mapped = [map_window(channel, sample_rate, curve) for channel in source]
        stacked = np.stack([item.audio for item in mapped], axis=0)
        return MappedWindow(stacked, mapped[0].entry_samples, mapped[0].exit_samples, curve)
    source = source.reshape(-1)
    if source.size == 0 or not curve.segments:
        return MappedWindow(source, 0, 0, curve)
    if _all_unity(curve):
        entry_n = min(source.size, int(round(curve.entry_overlap * sample_rate)))
        exit_n = min(max(0, source.size - entry_n), int(round(curve.exit_overlap * sample_rate)))
        return MappedWindow(source, entry_n, exit_n, curve)
    pieces: list[np.ndarray] = []
    entry_n = 0
    exit_n = 0
    last = len(curve.segments) - 1
    for index, segment in enumerate(curve.segments):
        begin = int(round(segment.source_start * sample_rate))
        end = int(round(segment.source_end * sample_rate))
        begin = min(max(begin, 0), source.size)
        end = min(max(end, begin), source.size)
        piece = source[begin:end]
        if piece.size == 0:
            continue
        rendered = _render_segment(piece, sample_rate, segment)
        pieces.append(rendered)
        if index == 0 and curve.entry_overlap > 1e-6 and _constant(segment):
            entry_n = rendered.size
        if index == last and curve.exit_overlap > 1e-6 and _constant(segment):
            exit_n = rendered.size
    if not pieces:
        return MappedWindow(source, 0, 0, curve)
    merged = np.concatenate(pieces).astype(np.float32, copy=False)
    return MappedWindow(merged, entry_n, exit_n, curve)


def log_curve(title: str, curve: TempoMap) -> None:
    """One line per play: the ratios, the glide, and the largest beat step."""
    logger.info(
        "tempo %s entry %.4f exit %.4f glide %.2f bars max %.3f%% per beat",
        title,
        curve.entry_ratio,
        curve.exit_ratio,
        curve.glide_bars,
        curve.max_change_per_beat * 100.0,
    )


def _fit_glides(
    duration: float,
    bpm: float,
    entry: float,
    exit_ratio: float,
    entry_overlap: float,
    exit_overlap: float,
) -> tuple[float, float, float, float]:
    """Output seconds for each glide. Overlaps stay put; short windows shorten the cosines."""
    entry_glide = glide_seconds(bpm, entry, 1.0)
    exit_glide = glide_seconds(bpm, 1.0, exit_ratio)
    minimum_in = _minimum_glide(bpm, entry, 1.0)
    minimum_out = _minimum_glide(bpm, 1.0, exit_ratio)
    if entry_overlap + exit_overlap > duration:
        scale = duration / (entry_overlap + exit_overlap) if duration > 0 else 0.0
        entry_overlap *= scale
        exit_overlap *= scale
    full = _source_used(entry_glide, exit_glide, entry, exit_ratio, entry_overlap, exit_overlap)
    if full <= duration + 1e-4:
        return entry_glide, exit_glide, entry_overlap, exit_overlap
    floor = _source_used(minimum_in, minimum_out, entry, exit_ratio, entry_overlap, exit_overlap)
    if floor <= duration + 1e-4:
        fitted = _scale_glides(
            duration, entry, exit_ratio, entry_overlap, exit_overlap,
            entry_glide, exit_glide, minimum_in, minimum_out,
        )
        return fitted[0], fitted[1], entry_overlap, exit_overlap
    leftover = max(0.0, duration - entry_overlap - exit_overlap)
    if leftover <= 1e-3 and abs(entry - exit_ratio) > 1e-4:
        produced = _output_seconds(duration, entry, exit_ratio)
        return produced, 0.0, 0.0, 0.0
    return (
        *_split_leftover(leftover, entry, exit_ratio),
        entry_overlap,
        exit_overlap,
    )


def _scale_glides(
    duration: float,
    entry: float,
    exit_ratio: float,
    entry_overlap: float,
    exit_overlap: float,
    entry_glide: float,
    exit_glide: float,
    minimum_in: float,
    minimum_out: float,
) -> tuple[float, float]:
    """The longest glides between the slope floor and eight bars that fit."""
    low = 0.0
    high = 1.0
    best = 0.0
    for _ in range(18):
        mid = (low + high) / 2.0
        trial_in = minimum_in + (entry_glide - minimum_in) * mid
        trial_out = minimum_out + (exit_glide - minimum_out) * mid
        used = _source_used(trial_in, trial_out, entry, exit_ratio, entry_overlap, exit_overlap)
        if used <= duration + 1e-4:
            best = mid
            low = mid
        else:
            high = mid
    return (
        minimum_in + (entry_glide - minimum_in) * best,
        minimum_out + (exit_glide - minimum_out) * best,
    )


def _split_leftover(leftover: float, entry: float, exit_ratio: float) -> tuple[float, float]:
    """Give the time outside the overlaps to whichever side still has to move."""
    need_in = abs(entry - 1.0) > 1e-4
    need_out = abs(exit_ratio - 1.0) > 1e-4
    if leftover <= 1e-6 or not need_in and not need_out:
        return 0.0, 0.0
    if need_in and need_out:
        weight = abs(entry - 1.0) + abs(exit_ratio - 1.0)
        source_in = leftover * abs(entry - 1.0) / weight
        source_out = leftover - source_in
        return (
            _output_seconds(source_in, entry, 1.0),
            _output_seconds(source_out, 1.0, exit_ratio),
        )
    if need_in:
        return _output_seconds(leftover, entry, 1.0), 0.0
    return 0.0, _output_seconds(leftover, 1.0, exit_ratio)


def _source_used(
    entry_glide: float,
    exit_glide: float,
    entry: float,
    exit_ratio: float,
    entry_overlap: float,
    exit_overlap: float,
) -> float:
    """Source seconds the holds and the two glides consume."""
    return (
        entry_overlap
        + exit_overlap
        + glide_source_seconds(entry_glide, entry, 1.0)
        + glide_source_seconds(exit_glide, 1.0, exit_ratio)
    )


def _minimum_glide(bpm: float, start: float, end: float) -> float:
    """The shortest cosine that stays under half a percent per beat."""
    delta = snap_ratio(end) - snap_ratio(start)
    if abs(delta) <= 1e-4 or bpm <= 0:
        return 0.0
    beat = 60.0 / bpm
    n_beats = abs(delta) * math.pi / 2.0 / _STEP_LIMIT * 1.02
    return n_beats * beat


def _segments(
    duration: float,
    entry: float,
    exit_ratio: float,
    entry_overlap: float,
    exit_overlap: float,
    entry_glide: float,
    exit_glide: float,
) -> tuple[Segment, ...]:
    """Source and output ranges. A single full-window cosine has no exit glide."""
    covers_window = glide_source_seconds(entry_glide, entry, exit_ratio) >= duration - 1e-3
    one_glide = entry_overlap <= 1e-6 and exit_overlap <= 1e-6 and exit_glide <= 1e-6
    if one_glide and entry_glide > 0 and covers_window:
        produced = _output_seconds(duration, entry, exit_ratio)
        return (Segment(0.0, duration, 0.0, produced, entry, exit_ratio),)
    parts: list[tuple[float, float, float, float]] = []
    cursor = 0.0
    if entry_overlap > 1e-6:
        parts.append((cursor, cursor + entry_overlap, entry, entry))
        cursor += entry_overlap
    entry_source = glide_source_seconds(entry_glide, entry, 1.0)
    entry_source = min(entry_source, max(0.0, duration - exit_overlap - cursor))
    if entry_source > 1e-6:
        parts.append((cursor, cursor + entry_source, entry, 1.0))
        cursor += entry_source
    exit_source = glide_source_seconds(exit_glide, 1.0, exit_ratio)
    middle_end = max(cursor, duration - exit_overlap - exit_source)
    if middle_end > cursor + 1e-6:
        parts.append((cursor, middle_end, 1.0, 1.0))
        cursor = middle_end
    if exit_source > 1e-6 and cursor < duration - exit_overlap - 1e-6:
        glide_end = min(duration - exit_overlap, cursor + exit_source)
        parts.append((cursor, glide_end, 1.0, exit_ratio))
        cursor = glide_end
    if duration > cursor + 1e-6:
        parts.append((cursor, duration, exit_ratio, exit_ratio))
    segments: list[Segment] = []
    output = 0.0
    for start, end, start_rate, end_rate in parts:
        source = max(0.0, end - start)
        produced = _output_seconds(source, start_rate, end_rate)
        segments.append(Segment(start, end, output, output + produced, start_rate, end_rate))
        output += produced
    return tuple(segments)


def _output_seconds(source: float, start_rate: float, end_rate: float) -> float:
    """Output seconds produced by ``source`` seconds at this rate pair."""
    average = (start_rate + end_rate) / 2.0
    if average <= 1e-6:
        return source
    return source / average


def _rate_on(segment: Segment, output_time: float) -> float:
    """Rate at one output time inside ``segment``."""
    span = segment.output_end - segment.output_start
    if span <= 1e-9 or abs(segment.end_rate - segment.start_rate) <= 1e-6:
        return segment.start_rate
    unit = min(1.0, max(0.0, (output_time - segment.output_start) / span))
    return segment.end_rate + (segment.start_rate - segment.end_rate) * 0.5 * (
        1.0 + math.cos(math.pi * unit)
    )


def _source_on(segment: Segment, output_time: float) -> float:
    """Source time at one output time inside ``segment``."""
    span = segment.output_end - segment.output_start
    source = segment.source_end - segment.source_start
    if span <= 1e-9:
        return segment.source_start
    unit = min(1.0, max(0.0, (output_time - segment.output_start) / span))
    if abs(segment.end_rate - segment.start_rate) <= 1e-6:
        return segment.source_start + source * unit
    return segment.source_start + source * _source_fraction(segment, unit)


def _output_on(segment: Segment, source_time: float) -> float:
    """Output time at one source time inside ``segment``."""
    source = segment.source_end - segment.source_start
    span = segment.output_end - segment.output_start
    if source <= 1e-9:
        return segment.output_start
    frac = min(1.0, max(0.0, (source_time - segment.source_start) / source))
    if abs(segment.end_rate - segment.start_rate) <= 1e-6:
        return segment.output_start + frac * span
    lo = 0.0
    hi = 1.0
    for _ in range(48):
        mid = (lo + hi) / 2.0
        if _source_fraction(segment, mid) < frac:
            lo = mid
        else:
            hi = mid
    return segment.output_start + lo * span


def _source_fraction(segment: Segment, unit: float) -> float:
    """How far through the source a cosine glide is at ``unit`` of its output."""
    integral = segment.end_rate * unit + (segment.start_rate - segment.end_rate) * 0.5 * (
        unit + math.sin(math.pi * unit) / math.pi
    )
    full = (segment.start_rate + segment.end_rate) / 2.0
    if full <= 1e-6:
        return unit
    return integral / full


def _max_step(curve: TempoMap) -> float:
    """Largest absolute rate change from one beat to the next."""
    if curve.duration <= 0 or not curve.segments:
        return 0.0
    beat = 60.0 / curve.bpm
    end = curve.segments[-1].output_end
    if end <= beat:
        return abs(curve.rate_at_output(end) - curve.rate_at_output(0.0))
    steps = int(end / beat)
    largest = 0.0
    previous = curve.rate_at_output(0.0)
    for index in range(1, steps + 1):
        rate = curve.rate_at_output(min(end, index * beat))
        largest = max(largest, abs(rate - previous))
        previous = rate
    return float(largest)


def _all_unity(curve: TempoMap) -> bool:
    """True when every segment plays at the song's own tempo."""
    return all(
        _constant(segment) and abs(segment.start_rate - 1.0) <= 1e-4 for segment in curve.segments
    )


def _constant(segment: Segment) -> bool:
    """True when the segment does not glide."""
    return abs(segment.start_rate - segment.end_rate) <= 1e-4


def _render_segment(piece: np.ndarray, sample_rate: int, segment: Segment) -> np.ndarray:
    """Copy, constant-stretch, or cosine-stretch one source slice."""
    unchanged = _constant(segment) and abs(segment.start_rate - 1.0) <= 1e-4
    if piece.size < 2 or unchanged:
        return piece
    with stage("time_stretch"):
        if _constant(segment):
            rendered = stretch_by_rate(piece, sample_rate, segment.start_rate)
        else:
            rendered = glide_stretch(piece, sample_rate, segment.start_rate, segment.end_rate)
    flat = np.asarray(rendered, dtype=np.float32).reshape(-1)
    return flat if flat.size else piece
