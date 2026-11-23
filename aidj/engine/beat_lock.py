"""How far two beat grids land apart during a join, read from the time maps.

The number is the gap between beats in the overlap, in milliseconds. It uses
the stored grids and each play's tempo map. It does not look at the audio.
A gap above 20 ms moves the incoming start onto the nearest beat, once. If
the grids still miss, the join stops trying to beat-match.
"""

from __future__ import annotations

import logging
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, replace

from aidj.engine.moves import BEATMATCHED_MOVES
from aidj.engine.time_map import Segment, TempoMap, curve_for_stretches
from aidj.schemas import Play, SongProfile, TransitionType

logger = logging.getLogger(__name__)

LOCK_LIMIT_MS = 20.0
_BEATMATCHED = frozenset(move.value for move in BEATMATCHED_MOVES)
_FALLBACK = TransitionType.echo_cut_drop.value


@dataclass(frozen=True)
class Join:
    """One overlap, with both grids and the maps that place them in the mix."""

    outgoing_beats: tuple[float, ...]
    incoming_beats: tuple[float, ...]
    outgoing_map: TempoMap
    incoming_map: TempoMap
    outgoing_window_start: float
    incoming_window_start: float
    outgoing_overlap: tuple[float, float]
    incoming_overlap: tuple[float, float]
    move: str = ""

    def shift_incoming(self, source_seconds: float) -> Join:
        """Move the incoming window by ``source_seconds`` of song time."""
        return replace(
            self,
            incoming_window_start=self.incoming_window_start + source_seconds,
            incoming_overlap=(
                self.incoming_overlap[0] + source_seconds,
                self.incoming_overlap[1] + source_seconds,
            ),
        )


@dataclass(frozen=True)
class BeatLock:
    """The overlap's beat gap. ``count`` is 0 when there is nothing to compare."""

    maximum_ms: float
    median_ms: float
    count: int
    shift_source_seconds: float = 0.0


@dataclass(frozen=True)
class Guard:
    """The join after at most one shift, and the move that should render it."""

    join: Join
    lock: BeatLock
    move: str
    downgraded: bool
    shift_source_seconds: float


def song_beats(song: SongProfile | None) -> tuple[float, ...]:
    """The beat grid, or the downbeats when the beat grid was not stored."""
    if song is None:
        return ()
    if song.beat_times:
        return tuple(float(beat) for beat in song.beat_times)
    return tuple(float(beat) for beat in song.downbeat_times)


def beat_lock_error(join: Join) -> BeatLock:
    """Maximum and median beat gap in the overlap, in milliseconds.

    The slower grid is the reference, so a half-time or double-time pair is
    locked when each slow beat lands on a fast one. The shift is how far the
    incoming song's start would have to move, in source seconds, to remove
    the median gap. It is not applied here.
    """
    outgoing, out_span = _mapped_beats(
        join.outgoing_beats,
        join.outgoing_window_start,
        join.outgoing_overlap,
        join.outgoing_map,
    )
    incoming, in_span = _mapped_beats(
        join.incoming_beats,
        join.incoming_window_start,
        join.incoming_overlap,
        join.incoming_map,
    )
    shared = min(out_span, in_span)
    if shared <= 1e-3:
        return BeatLock(0.0, 0.0, 0, 0.0)
    outgoing = [beat for beat in outgoing if beat <= shared + 1e-3]
    incoming = [beat for beat in incoming if beat <= shared + 1e-3]
    if not outgoing or not incoming:
        if not join.outgoing_beats or not join.incoming_beats:
            return BeatLock(0.0, 0.0, 0, 0.0)
        return BeatLock(1_000_000.0, 1_000_000.0, 0, 0.0)
    gaps, output_shift = _gaps(outgoing, incoming)
    rate = _rate_at(join.incoming_map, join.incoming_overlap[0] - join.incoming_window_start)
    return BeatLock(
        maximum_ms=max(gaps) * 1000.0,
        median_ms=float(statistics.median(gaps)) * 1000.0,
        count=len(gaps),
        shift_source_seconds=-output_shift * rate,
    )


def guard_join(join: Join, *, announce: bool = True, fallback: str | None = None) -> Guard:
    """Shift the incoming start once when the gap is above 20 ms.

    A second miss switches a beat-matched move to ``fallback``. The default
    is an echo cut. Simple mode passes a 2-bar fade instead. The shift is
    the nearest-beat correction from ``beat_lock_error`` and is not repeated.
    """
    first = beat_lock_error(join)
    if first.maximum_ms <= LOCK_LIMIT_MS:
        _report(first, announce, downgraded=False)
        return Guard(join, first, join.move, False, 0.0)
    shift = first.shift_source_seconds if first.count else 0.0
    moved = join.shift_incoming(shift) if abs(shift) > 1e-6 else join
    second = beat_lock_error(moved) if moved is not join else first
    move = join.move
    downgraded = False
    if second.maximum_ms > LOCK_LIMIT_MS and move in _BEATMATCHED:
        move = _FALLBACK if fallback is None else fallback
        downgraded = True
    _report(second, announce, downgraded=downgraded, fallback=move)
    return Guard(moved, second, move, downgraded, shift)


def planned_join(
    outgoing: Play,
    incoming: Play,
    outgoing_song: SongProfile,
    incoming_song: SongProfile,
) -> Join:
    """The overlap at the end of ``outgoing`` and the start of ``incoming``."""
    overlap = max(0.0, incoming.transition_seconds)
    out_duration = max(0.0, outgoing.window_end - outgoing.window_start)
    in_duration = max(0.0, incoming.window_end - incoming.window_start)
    out_map = curve_for_stretches(
        out_duration,
        _bpm(outgoing_song),
        outgoing.stretch_incoming,
        incoming.stretch_outgoing,
        outgoing.transition_seconds,
        overlap,
    )
    in_map = curve_for_stretches(
        in_duration,
        _bpm(incoming_song),
        incoming.stretch_incoming,
        0.0,
        overlap,
        0.0,
    )
    out_start = outgoing.window_end - overlap
    return Join(
        outgoing_beats=song_beats(outgoing_song),
        incoming_beats=song_beats(incoming_song),
        outgoing_map=out_map,
        incoming_map=in_map,
        outgoing_window_start=outgoing.window_start,
        incoming_window_start=incoming.window_start,
        outgoing_overlap=(out_start, outgoing.window_end),
        incoming_overlap=(incoming.window_start, incoming.window_start + overlap),
        move=incoming.move,
    )


def immediate_join(
    *,
    outgoing_beats: Sequence[float],
    incoming_beats: Sequence[float],
    downbeat: float,
    entry: float,
    seconds: float,
    exit_rate: float,
    entry_rate: float,
    outgoing_bpm: float,
    incoming_bpm: float,
    move: str,
    incoming_duration: float,
    exit_stretch: float = 0.0,
    exit_overlap: float = 0.0,
) -> Join:
    """Play next and skip: the mix starts at ``downbeat``, not at a window end.

    The outgoing overlap is the slice the move stretches at ``exit_rate``.
    The incoming overlap is the entry hold of the clip that starts at ``entry``.
    """
    seconds = max(0.0, seconds)
    incoming_duration = max(seconds, incoming_duration)
    return Join(
        outgoing_beats=tuple(float(beat) for beat in outgoing_beats),
        incoming_beats=tuple(float(beat) for beat in incoming_beats),
        outgoing_map=_constant_map(seconds, exit_rate, outgoing_bpm),
        incoming_map=curve_for_stretches(
            incoming_duration,
            incoming_bpm,
            entry_rate - 1.0,
            exit_stretch,
            seconds,
            exit_overlap,
        ),
        outgoing_window_start=downbeat,
        incoming_window_start=entry,
        outgoing_overlap=(downbeat, downbeat + seconds),
        incoming_overlap=(entry, entry + seconds),
        move=move,
    )


def correct_planned(
    outgoing: Play,
    incoming: Play,
    outgoing_song: SongProfile,
    incoming_song: SongProfile,
    *,
    announce: bool = True,
) -> tuple[Play, BeatLock]:
    """The incoming play to render, and the gap of that rendered join."""
    fallback = TransitionType.long_crossfade.value if incoming.simple else _FALLBACK
    guard = guard_join(
        planned_join(outgoing, incoming, outgoing_song, incoming_song),
        announce=announce,
        fallback=fallback,
    )
    updates: dict[str, object] = {}
    skip_shift = incoming.simple and incoming.move == TransitionType.long_crossfade.value
    if not skip_shift and abs(guard.shift_source_seconds) > 1e-4:
        start = _clamp_start(
            incoming.window_start + guard.shift_source_seconds,
            incoming.window_end,
        )
        if abs(start - incoming.window_start) > 1e-4:
            updates["window_start"] = start
    corrected = incoming.model_copy(update=updates) if updates else incoming
    final = guard.lock
    if updates:
        final = beat_lock_error(
            planned_join(outgoing, corrected, outgoing_song, incoming_song)
        )
    move = guard.move
    if final.maximum_ms > LOCK_LIMIT_MS and move in _BEATMATCHED:
        move = fallback
        if announce and not guard.downgraded:
            logger.warning(
                "beat lock %.1f ms after one shift, using %s",
                final.maximum_ms,
                move,
            )
    if move != corrected.move:
        extra: dict[str, object] = {"move": move}
        if incoming.simple and move == TransitionType.long_crossfade.value:
            extra["outgoing_lowpass"] = False
            extra["stretch_incoming"] = 0.0
            extra["stretch_outgoing"] = 0.0
        updates.update(extra)
        corrected = corrected.model_copy(update=updates)
    elif updates:
        corrected = corrected.model_copy(update=updates)
    return corrected, final


def align_plays(
    plays: list[Play],
    library: dict[str, SongProfile],
    *,
    announce: bool = True,
) -> tuple[list[Play], list[BeatLock]]:
    """Correct every join in a planned set before it is rendered."""
    if not plays:
        return [], []
    aligned = [plays[0]]
    locks = [BeatLock(0.0, 0.0, 0, 0.0)]
    for incoming in plays[1:]:
        outgoing = aligned[-1]
        out_song = library.get(outgoing.song_id)
        in_song = library.get(incoming.song_id)
        if out_song is None or in_song is None or incoming.transition_seconds <= 0.05:
            aligned.append(incoming)
            locks.append(BeatLock(0.0, 0.0, 0, 0.0))
            continue
        corrected, lock = correct_planned(
            outgoing,
            incoming,
            out_song,
            in_song,
            announce=announce,
        )
        aligned.append(corrected)
        locks.append(lock)
    return aligned, locks


def _report(
    lock: BeatLock,
    announce: bool,
    *,
    downgraded: bool,
    fallback: str = _FALLBACK,
) -> None:
    """Log a downgrade, and the measured gap when a join actually had beats."""
    if not announce:
        return
    if downgraded:
        logger.warning(
            "beat lock %.1f ms after one shift, using %s",
            lock.maximum_ms,
            fallback,
        )
        return
    if lock.count:
        logger.info("beat lock max %.1f ms median %.1f ms", lock.maximum_ms, lock.median_ms)


def _mapped_beats(
    beats: Sequence[float],
    window_start: float,
    overlap: tuple[float, float],
    tempo_map: TempoMap,
) -> tuple[list[float], float]:
    """Beat times in the mix, and the overlap's output length."""
    origin = tempo_map.output_at_source(overlap[0] - window_start)
    end = tempo_map.output_at_source(overlap[1] - window_start)
    span = max(0.0, end - origin)
    times: list[float] = []
    for beat in beats:
        if beat < overlap[0] - 1e-4 or beat >= overlap[1] - 1e-6:
            continue
        placed = tempo_map.output_at_source(beat - window_start) - origin
        if -1e-4 <= placed <= span + 1e-4:
            times.append(max(0.0, placed))
    return times, span


def _gaps(outgoing: list[float], incoming: list[float]) -> tuple[list[float], float]:
    """Gaps from the slower grid, and the mix-time shift to add to the incoming beats.

    A beat whose nearest partner is more than half a beat away has that partner
    outside the overlap. It is not a second grid stacked on the first.
    """
    if _period(incoming) + 1e-6 >= _period(outgoing):
        signed = [_nearest(outgoing, beat) - beat for beat in incoming]
    else:
        signed = [beat - _nearest(incoming, beat) for beat in outgoing]
    periods = [gap for gap in (_period(outgoing), _period(incoming)) if gap > 0.0]
    limit = 0.5 * min(periods) if periods else 1.0
    kept = [gap for gap in signed if abs(gap) <= limit + 1e-4]
    if not kept:
        kept = signed
    return [abs(gap) for gap in kept], float(statistics.median(kept))


def _period(times: list[float]) -> float:
    """Median spacing of a grid. Zero when the grid has one beat."""
    gaps = [right - left for left, right in zip(times, times[1:]) if right > left]
    if not gaps:
        return 0.0
    return float(statistics.median(gaps))


def _nearest(times: list[float], beat: float) -> float:
    """The time in ``times`` closest to ``beat``."""
    return min(times, key=lambda item: abs(item - beat))


def _rate_at(tempo_map: TempoMap, source_time: float) -> float:
    """Stretch at one source time. Above 1 plays that source faster."""
    rate = tempo_map.rate_at_output(tempo_map.output_at_source(source_time))
    return rate if rate > 1e-6 else 1.0


def _constant_map(duration: float, rate: float, bpm: float) -> TempoMap:
    """One hold at ``rate``, for a slice the move stretches by a constant."""
    duration = max(0.0, duration)
    rate = 1.0 if rate <= 1e-6 else float(rate)
    produced = duration / rate
    segment = Segment(0.0, duration, 0.0, produced, rate, rate)
    return TempoMap(
        entry_ratio=rate,
        exit_ratio=rate,
        glide_bars=0.0,
        max_change_per_beat=0.0,
        duration=duration,
        bpm=bpm if bpm > 0 else 120.0,
        entry_overlap=duration,
        exit_overlap=0.0,
        segments=(segment,),
    )


def _clamp_start(start: float, window_end: float) -> float:
    """Keep a shifted window start inside the song and short of its end."""
    latest = max(0.0, window_end - 0.5)
    return min(max(0.0, start), latest)


def _bpm(song: SongProfile) -> float:
    """Grid tempo, then the display tempo."""
    if song.grid_bpm:
        return float(song.grid_bpm)
    if song.bpm:
        return float(song.bpm)
    return 120.0
