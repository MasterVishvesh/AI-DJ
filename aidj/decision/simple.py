"""Simple blends. A new song starts at the beginning and the old one finishes its line.

Other moves stay in the engine. This module only decides the entry, the exit,
and which of the two simple joins to use. It does not render audio.
"""

from __future__ import annotations

import csv
import logging
import math
from dataclasses import dataclass
from pathlib import Path

from aidj.analyzer.stems import vocals_active_between
from aidj.analyzer.vocal_estimate import vocal_mode
from aidj.config import settings
from aidj.schemas import SongProfile, TransitionType

logger = logging.getLogger(__name__)

BLEND = TransitionType.lowcut_layer_bass_swap.value
FALLBACK = TransitionType.long_crossfade.value


@dataclass(frozen=True)
class SimpleJoin:
    """One simple join, already snapped to the beat grid."""

    entry: float
    exit_time: float
    exit_reason: str
    move: str
    seconds: float
    bars: int
    stretch_outgoing: float
    stretch_incoming: float
    lowpass: bool
    fade_vocals: bool
    blend: str
    ratio: float
    reason: str


def offsets_path() -> Path:
    """The CSV of songs that should skip talk at the start."""
    return settings.data_dir / "start_offsets.csv"


def load_offsets(path: Path | None = None) -> list[tuple[str, float]]:
    """Rows of ``title_contains, start_seconds``. A missing file is an empty list."""
    source = offsets_path() if path is None else path
    if not source.is_file():
        return []
    rows: list[tuple[str, float]] = []
    with source.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            needle = (row.get("title_contains") or "").strip()
            raw = (row.get("start_seconds") or "").strip()
            if not needle or not raw:
                continue
            try:
                seconds = float(raw)
            except ValueError:
                continue
            rows.append((needle, max(0.0, seconds)))
    return rows


def save_offsets(rows: list[tuple[str, float]], path: Path | None = None) -> Path:
    """Write the offset table. The first matching title is the one that applies."""
    source = offsets_path() if path is None else path
    source.parent.mkdir(parents=True, exist_ok=True)
    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["title_contains", "start_seconds"])
        writer.writeheader()
        for needle, seconds in rows:
            writer.writerow({"title_contains": needle, "start_seconds": f"{seconds:.3f}"})
    return source


def upsert_offset(needle: str, seconds: float, path: Path | None = None) -> Path:
    """Add or replace the row whose title text is ``needle``."""
    rows = load_offsets(path)
    kept = [(name, value) for name, value in rows if name.lower() != needle.lower()]
    kept.append((needle, max(0.0, seconds)))
    return save_offsets(kept, path)


def offset_seconds(song: SongProfile, rows: list[tuple[str, float]] | None = None) -> float:
    """The first matching start offset, in seconds. Songs with no row start at 0."""
    title = Path(song.file_path).name.lower()
    for needle, seconds in load_offsets() if rows is None else rows:
        if needle.lower() in title:
            return seconds
    return 0.0


def clock(seconds: float) -> str:
    """``seconds`` as m:ss."""
    whole = max(0, int(round(seconds)))
    return f"{whole // 60}:{whole % 60:02d}"


def snapped_start(song: SongProfile, offset: float) -> float:
    """The first downbeat at or after ``offset``. The offset itself when the grid is empty."""
    beats = song.downbeat_times or song.beat_times
    for beat in beats:
        if float(beat) + 1e-3 >= offset:
            return float(beat)
    return max(0.0, offset)


def choose_exit(song: SongProfile, jitter: float) -> tuple[float, str, bool]:
    """Where the blend may start, why, and whether the vocal still has to be faded.

    The search begins at the end of the first hook or chorus, and not before
    about two minutes. With stem vocals it waits for a bar of silence. Without
    them it uses a section end, a drum-and-bass drop, or an 8-bar phrase.
    """
    bpm = _bpm(song)
    bar = _bar(bpm)
    search = max(0.0, settings.simple_search_start + jitter)
    for section in song.sections:
        if section.label in {"hook", "chorus"}:
            search = max(search, float(section.end))
            break
    duration = float(song.duration or 0.0)
    hard = float(settings.max_play_seconds)
    file_ends_first = duration > 12.0 and duration < hard
    limit = hard
    if file_ends_first:
        limit = max(search, duration - settings.simple_end_margin)
    limit = min(limit, duration - 0.05) if duration > 1.0 else limit
    stems = vocal_mode(song) == "stems" and bool(song.vocal_activity)
    if stems:
        found = _quiet_bar(song, search, limit, bar)
        if found is not None:
            line, on_phrase = found
            why = "vocal gap on a phrase" if on_phrase else "vocal gap"
            searched = max(0.0, line - search)
            return line, f"{why} after {search:.1f}s, searched {searched:.1f}s", False
    else:
        structural = _structural_exit(song, search, limit)
        if structural is not None:
            when, why = structural
            searched = max(0.0, when - search)
            return when, f"{why} after {search:.1f}s, searched {searched:.1f}s", False
    if file_ends_first:
        phrase = _phrase_at_or_before(song, max(0.0, duration - settings.simple_end_margin))
        return phrase, "file ends first, last phrase with 12s left", stems
    phrase = min(hard, _phrase_at_or_after(song, min(search, hard)))
    if duration > 1.0:
        phrase = min(phrase, max(search, duration - settings.simple_end_margin))
    why = (
        "no complete point by max play, fade the vocal"
        if stems
        else "no complete point by max play, low-pass fade"
    )
    return float(phrase), f"{why} after {search:.1f}s", True


def plan_join(
    outgoing: SongProfile,
    incoming: SongProfile,
    exit_time: float,
    *,
    fade_vocals: bool,
    exit_reason: str,
    rows: list[tuple[str, float]] | None = None,
) -> SimpleJoin:
    """A beat-matched overlap when the tempos are close, otherwise a kick-ducked overlap.

    Neither join stops the music. The beats are lined up when the speeds are
    within 8 percent. When they are not, the old kick is removed and the two
    songs still play together.
    """
    entry = snapped_start(incoming, offset_seconds(incoming, rows))
    ratio = _ratio(_bpm(outgoing), _bpm(incoming))
    gap = abs(ratio - 1.0)
    out_bpm = _bpm(outgoing)
    close = gap <= settings.simple_tempo_gap + 1e-9
    bars = settings.simple_blend_bars if close else settings.simple_fallback_bars
    seconds = _bars_to_seconds(bars, out_bpm)
    if close:
        stretch = 0.0 if gap <= settings.glide_skip_ratio else (1.0 / ratio - 1.0)
        return SimpleJoin(
            entry=entry,
            exit_time=exit_time,
            exit_reason=exit_reason,
            move=BLEND,
            seconds=seconds,
            bars=bars,
            stretch_outgoing=0.0,
            stretch_incoming=stretch,
            lowpass=False,
            fade_vocals=fade_vocals,
            blend="blend",
            ratio=ratio,
            reason="beat-matched blend, songs overlap and the beats line up",
        )
    return SimpleJoin(
        entry=entry,
        exit_time=exit_time,
        exit_reason=exit_reason,
        move=FALLBACK,
        seconds=seconds,
        bars=bars,
        stretch_outgoing=0.0,
        stretch_incoming=0.0,
        lowpass=False,
        fade_vocals=False,
        blend="fallback",
        ratio=ratio,
        reason="tempos are far apart, old kick drops out and the songs still overlap",
    )


def _quiet_bar(
    song: SongProfile,
    search: float,
    limit: float,
    bar: float,
) -> tuple[float, bool] | None:
    """The first quiet bar line after ``search``, preferring an 8-bar phrase."""
    quiet: float | None = None
    step = max(bar, 0.5)
    cursor = search
    for _ in range(800):
        if cursor > limit + 1e-6:
            break
        line = _downbeat_at_or_after(song, cursor)
        if line > limit + bar:
            break
        if not vocals_active_between(song, line - bar, line):
            if _on_phrase(song, line, bar):
                return line, True
            if quiet is None:
                quiet = line
        cursor = line + step
    if quiet is None:
        return None
    return quiet, False


def _structural_exit(song: SongProfile, search: float, limit: float) -> tuple[float, str] | None:
    """The nearest section end, drum-and-bass drop, or 8-bar phrase in range."""
    found: list[tuple[float, str]] = []
    for section in song.sections:
        end = float(section.end)
        if search - 1e-6 <= end <= limit + 1e-6:
            found.append((end, f"{section.label} end"))
    try:
        from aidj.analyzer.windows import stem_drop_times

        for drop in stem_drop_times(song):
            if search - 1e-6 <= float(drop) <= limit + 1e-6:
                found.append((float(drop), "drum and bass drop"))
    except OSError:
        pass
    phrase = _phrase_at_or_after(song, search)
    if search - 1e-6 <= phrase <= limit + 1e-6:
        found.append((phrase, "8-bar phrase"))
    if not found:
        return None
    when, why = min(found, key=lambda item: item[0])
    return _downbeat_at_or_after(song, when), why


def _phrase_at_or_after(song: SongProfile, time: float) -> float:
    """The next 8-bar line from the song's own first downbeat."""
    origin, phrase = _phrase_grid(song)
    if time <= origin:
        return origin
    steps = math.ceil((time - origin) / phrase - 1e-9)
    return origin + steps * phrase


def _phrase_at_or_before(song: SongProfile, time: float) -> float:
    """The latest 8-bar line that is still at or before ``time``."""
    origin, phrase = _phrase_grid(song)
    if time <= origin:
        return origin
    steps = math.floor((time - origin) / phrase + 1e-9)
    return origin + max(0, steps) * phrase


def _phrase_grid(song: SongProfile) -> tuple[float, float]:
    """Origin and 8-bar length, from the song's own downbeat."""
    origin = float(song.downbeat_times[0]) if song.downbeat_times else 0.0
    phrase = 8.0 * _bar(_bpm(song))
    return origin, max(phrase, 0.5)


def _on_phrase(song: SongProfile, time: float, bar: float) -> bool:
    """True when ``time`` lands on an 8-bar line."""
    line = _phrase_at_or_before(song, time)
    return abs(line - time) <= max(0.15, 0.25 * bar)


def _downbeat_at_or_after(song: SongProfile, time: float) -> float:
    """The first downbeat at or after ``time``, or ``time`` when there is no grid."""
    for beat in song.downbeat_times:
        if float(beat) + 1e-3 >= time:
            return float(beat)
    return float(time)


def _bars_to_seconds(bars: int, bpm: float) -> float:
    """Whole bars at ``bpm``."""
    return max(0.5, bars * _bar(bpm))


def _bar(bpm: float) -> float:
    """One bar in seconds. 4/4 at 120 BPM is 2 seconds."""
    if bpm <= 0:
        return 2.0
    return 240.0 / bpm


def _bpm(song: SongProfile) -> float:
    """Grid tempo, then the display tempo, then 120."""
    if song.grid_bpm:
        return float(song.grid_bpm)
    if song.bpm:
        return float(song.bpm)
    return 120.0


def _ratio(outgoing_bpm: float, incoming_bpm: float) -> float:
    """Incoming tempo over outgoing tempo, folded into half-time or double-time."""
    if outgoing_bpm <= 0 or incoming_bpm <= 0:
        return 1.0
    ratio = incoming_bpm / outgoing_bpm
    while ratio > 1.5:
        ratio /= 2.0
    while ratio < 0.67:
        ratio *= 2.0
    return ratio
