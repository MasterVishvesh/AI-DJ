"""Play windows and instrumental breaks. Timestamps from listening are not copied.

A window starts after the intro, runs for about a minute, and ends on a vocal
phrase. Which of the measured cues to trust is chosen from annotated songs
that are not held out. Held-out songs are only compared afterwards.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from aidj.analyzer.stems import VOCAL_HOP_SECONDS, VOCAL_THRESHOLD
from aidj.config import settings
from aidj.schemas import SongProfile, TimeSpan
from aidj.store.play_windows import PlayWindowRow

logger = logging.getLogger(__name__)

_START_RULES = ("intro_end", "first_vocal", "reliable_start")
_END_RULES = ("vocal_phrase", "break_start")


@dataclass(frozen=True)
class VocalPhrase:
    """One stretch of singing, split where the voice stays away for a gap."""

    start: float
    end: float


@dataclass(frozen=True)
class WindowRule:
    """Which measured cue supplies the start, and how many bars the window runs."""

    start: str = "intro_end"
    end: str = "vocal_phrase"
    preferred_bars: int = 36
    max_bars: int = 52


@dataclass(frozen=True)
class PlayWindow:
    """A proposed stretch of one song, plus any break to jump inside it."""

    entry_point: float
    main_start: float
    preferred_end: float
    max_end: float
    skips: list[tuple[float, float]]
    entry_type: str
    exit_type: str


@dataclass(frozen=True)
class TimeReport:
    """Where one annotated time sits on the grid, the vocal, and the form."""

    name: str
    time: float
    clock: str
    percent: float
    downbeat_offset_ms: float | None
    downbeat_offset_bars: float | None
    phrase_offset_ms: float | None
    section: str
    vocal: str
    vocal_events: str
    energy: float | None
    energy_slope: float | None
    local_bpm: float | None
    reliable: bool
    in_break: bool


_LEAD_WINDOW_SECONDS = 8.0
_LEAD_HIGH_FRACTION = 0.65


def vocal_phrases(
    profile: SongProfile,
    *,
    gap_seconds: float | None = None,
    threshold: float = VOCAL_THRESHOLD,
) -> list[VocalPhrase]:
    """Return vocal phrases. A gap of at least 0.4 seconds starts a new phrase."""
    return _phrases(profile.vocal_activity, threshold, gap_seconds)


def lead_vocal_phrases(
    profile: SongProfile,
    *,
    gap_seconds: float | None = None,
) -> list[VocalPhrase]:
    """Phrases of the lead voice. The bar is the local level, not a fixed 0.2.

    Backing vocals and stem bleed stay under this bar. The absolute vocal
    phrases are unchanged.
    """
    activity = profile.vocal_activity
    if not activity:
        return []
    limits = _lead_limits(activity)
    gap = settings.vocal_phrase_gap_seconds if gap_seconds is None else gap_seconds
    needed = max(1, int(np.ceil(gap / VOCAL_HOP_SECONDS - 1e-9)))
    phrases: list[VocalPhrase] = []
    start_index: int | None = None
    silent = 0
    for index, level in enumerate(activity):
        if level >= limits[index]:
            if start_index is None:
                start_index = index
            silent = 0
            continue
        if start_index is None:
            continue
        silent += 1
        if silent >= needed:
            phrases.append(_phrase(start_index, index - silent + 1))
            start_index = None
            silent = 0
    if start_index is not None:
        phrases.append(_phrase(start_index, len(activity)))
    return phrases


def groove_onset_time(profile: SongProfile) -> float | None:
    """First sustained rise in the drum-plus-bass stem. None when those stems are missing."""
    curve = _drum_bass_curve(profile)
    if not curve:
        return None
    return _sustained_rise(curve)


def first_vocal_onset(profile: SongProfile) -> float | None:
    """The first vocal frame at or above the absolute threshold."""
    return _first_vocal_any(profile)


def last_vocal_offset_before(profile: SongProfile, time: float) -> float | None:
    """The latest vocal-phrase end that is still at or before ``time``."""
    ends = [phrase.end for phrase in vocal_phrases(profile) if phrase.end <= time + 1e-6]
    if not ends:
        return None
    return max(ends)


def first_reliable_start(profile: SongProfile) -> float | None:
    """Start of the earliest reliable grid span."""
    return _reliable_start(profile)


def nearest_eight_bar(profile: SongProfile, time: float) -> float | None:
    """Nearest 8-bar boundary counted from the first downbeat."""
    return _nearest_eight_bar(profile, time)


def first_energy_rise(profile: SongProfile) -> float | None:
    """The first section boundary where the new section is louder than the one before it."""
    return _first_energy_rise(profile)


def bars_after(profile: SongProfile, start: float, bars: int) -> float:
    """``start`` plus ``bars`` of the local bar length."""
    bar = _bar_seconds(profile, start) or 2.0
    return start + bars * bar


def nearest_section_boundary(profile: SongProfile, time: float) -> float | None:
    """Nearest section start or end."""
    bounds = [section.start for section in profile.sections]
    bounds.extend(section.end for section in profile.sections)
    return _nearest(bounds, time)


def stem_drop_times(profile: SongProfile) -> list[float]:
    """Sustained drum-plus-bass drops, in seconds. Empty when the stems are missing."""
    curve = _drum_bass_curve(profile)
    if not curve:
        return []
    return _energy_drops(curve)


def nearest_stem_drop(profile: SongProfile, time: float) -> float | None:
    """Nearest drop in the drum-plus-bass energy."""
    curve = _drum_bass_curve(profile)
    if not curve:
        return None
    return _nearest(_energy_drops(curve), time)


def nearest_break_start(profile: SongProfile, time: float) -> float | None:
    """Start of the instrumental break nearest to ``time``."""
    return _nearest([item.start for item in profile.instrumental_breaks], time)


def nearest_vocal_gap(profile: SongProfile, time: float) -> float | None:
    """Start of the nearest vocal gap of at least 0.4 seconds."""
    ends = [phrase.end for phrase in vocal_phrases(profile)]
    return _nearest(ends, time)


def nearest_energy_drop(profile: SongProfile, time: float) -> float | None:
    """Nearest drop in the full-band energy curve."""
    return _nearest(_energy_drops(profile.energy_curve), time)


def within_one_bar(profile: SongProfile, target: float, cue: float | None) -> bool:
    """True when ``cue`` is within one bar of ``target``."""
    if cue is None:
        return False
    bar = _bar_seconds(profile, target)
    if bar <= 0:
        return False
    return abs(cue - target) <= bar + 1e-6


def format_cue_offset(profile: SongProfile, label: str, target: float, cue: float | None) -> str:
    """Offset of one cue from an annotated time, in seconds and bars."""
    return _signed(profile, label, target, cue)


def lead_gap_near(profile: SongProfile, time: float, within: float = 2.0) -> bool:
    """True when lead-vocal mode has a gap within ``within`` seconds of ``time``."""
    phrases = lead_vocal_phrases(profile)
    if not phrases:
        return bool(profile.vocal_activity)
    for earlier, later in zip(phrases, phrases[1:], strict=False):
        gap = later.start - earlier.end
        if earlier.end - within <= time <= later.start + within and gap >= 0.4:
            return True
    if time < phrases[0].start - 0.4 and abs(phrases[0].start - time) <= within:
        return True
    last = phrases[-1].end
    return time > last + 0.4 and abs(time - last) <= within


def detect_instrumental_breaks(
    profile: SongProfile,
    *,
    min_seconds: float | None = None,
    threshold: float = VOCAL_THRESHOLD,
) -> list[TimeSpan]:
    """Return vocal-free stretches of at least 8 seconds, snapped to bars.

    An empty vocal track is unknown, not one long break. A song with no
    measured singing is left without breaks.
    """
    activity = profile.vocal_activity
    if not activity or max(activity) < threshold:
        return []
    minimum = settings.instrumental_break_seconds if min_seconds is None else min_seconds
    breaks: list[TimeSpan] = []
    start_index: int | None = None
    for index, level in enumerate(activity):
        if level < threshold:
            if start_index is None:
                start_index = index
            continue
        if start_index is not None:
            _collect_break(profile, breaks, start_index, index, minimum)
            start_index = None
    if start_index is not None:
        _collect_break(profile, breaks, start_index, len(activity), minimum)
    return breaks


def store_instrumental_breaks(profile: SongProfile) -> SongProfile:
    """Copy ``profile`` with detected breaks stored on it."""
    breaks = detect_instrumental_breaks(profile)
    return profile.model_copy(update={"instrumental_breaks": breaks})


def find_play_window(profile: SongProfile, rule: WindowRule | None = None) -> PlayWindow:
    """Propose one window. The cue comes from ``rule``, never from a saved time.

    The start is snapped to a phrase boundary and kept inside a reliable
    region when that region has a phrase to land on. The end is a vocal
    phrase about 60 to 100 seconds later, and ``max_end`` is the later
    boundary still inside that range.
    """
    chosen = rule or WindowRule()
    raw_start = _start_cue(profile, chosen.start)
    if chosen.end == "bars":
        main_start = _snap_bar(profile, 0.0 if raw_start is None else raw_start)
        preferred, maximum, exit_type = _bar_ends(profile, main_start, chosen)
    else:
        main_start = _snap_start(profile, raw_start)
        preferred, maximum, exit_type = _ends(profile, main_start, chosen.end)
    skips = _skips_inside(profile, main_start, maximum)
    entry = _entry_point(profile)
    entry_type = "intro_entry" if main_start <= entry + 30.0 else "mid_entry"
    logger.info(
        "window %s main %.2f preferred %.2f max %.2f via %s/%s",
        profile.song_id[:8],
        main_start,
        preferred,
        maximum,
        chosen.start,
        chosen.end,
    )
    return PlayWindow(
        entry_point=entry,
        main_start=main_start,
        preferred_end=preferred,
        max_end=maximum,
        skips=skips,
        entry_type=entry_type,
        exit_type=exit_type,
    )


def fit_window_rule(
    profiles: list[SongProfile],
    annotations: list[PlayWindowRow],
) -> WindowRule:
    """Pick the start and end cues from songs that are not held out.

    Held-out annotations are ignored here. With no training annotation the
    rule stays the intro end and a vocal-phrase end.
    """
    training = {profile.song_id for profile in profiles if not profile.holdout}
    by_id = {profile.song_id: profile for profile in profiles if profile.song_id in training}
    rows = [row for row in annotations if row.song_id in training and row.main_start is not None]
    start = _best_start(by_id, rows)
    end = _best_end(by_id, rows, start)
    logger.info("window rule start=%s end=%s from %s songs", start, end, len(rows))
    return WindowRule(start=start, end=end)


def describe_time(profile: SongProfile, name: str, time: float) -> TimeReport:
    """Describe one time against the grid, the vocal, and the sections."""
    duration = profile.duration if profile.duration > 0 else time
    bar = _bar_seconds(profile, time)
    downbeat = _nearest(profile.downbeat_times, time)
    phrase = _nearest(profile.phrase_boundaries, time)
    energy, slope = _energy_at(profile, time)
    bpm, _offset = _grid(profile, time)
    return TimeReport(
        name=name,
        time=time,
        clock=clock(time),
        percent=100.0 * time / duration if duration > 0 else 0.0,
        downbeat_offset_ms=None if downbeat is None else (downbeat - time) * 1000.0,
        downbeat_offset_bars=None if downbeat is None or bar <= 0 else (downbeat - time) / bar,
        phrase_offset_ms=None if phrase is None else (phrase - time) * 1000.0,
        section=_section_at(profile, time),
        vocal="on" if _vocal_on(profile, time) else "off",
        vocal_events=_vocal_events(profile, time),
        energy=energy,
        energy_slope=slope,
        local_bpm=bpm,
        reliable=_inside(profile.grid_reliable_regions, time),
        in_break=_inside(profile.instrumental_breaks, time),
    )


def format_time_report(report: TimeReport) -> str:
    """One block of text for an annotated time."""
    downbeat = _offset_text(report.downbeat_offset_ms, report.downbeat_offset_bars)
    phrase = "none" if report.phrase_offset_ms is None else f"{report.phrase_offset_ms:+.0f} ms"
    energy = "none" if report.energy is None else f"{report.energy:.3f}"
    slope = "none" if report.energy_slope is None else f"{report.energy_slope:+.3f}/s"
    tempo = "none" if report.local_bpm is None else f"{report.local_bpm:.2f}"
    return "\n".join(
        (
            f"{report.name} {report.clock} ({report.percent:.1f}%)",
            f"  nearest downbeat: {downbeat}",
            f"  nearest phrase boundary: {phrase}",
            f"  section: {report.section or 'none'}",
            f"  vocal: {report.vocal}; events within 2s: {report.vocal_events}",
            f"  energy: {energy}  slope: {slope}",
            f"  local tempo: {tempo}",
            f"  reliable region: {'yes' if report.reliable else 'no'}",
            f"  instrumental break: {'yes' if report.in_break else 'no'}",
        )
    )


def hypothesis_offsets(profile: SongProfile, row: PlayWindowRow) -> list[str]:
    """Offsets from each hypothesis to this annotation. This does not pick a rule."""
    lines: list[str] = []
    if row.main_start is not None:
        lines.extend(
            _hypothesis_line(profile, row.main_start, label, cue)
            for label, cue in (
                ("(a) first vocal onset after the intro", _first_vocal(profile)),
                ("(b) start of the first reliable grid", _reliable_start(profile)),
                ("(c) end of the detected intro", _intro_end(profile)),
            )
        )
    if row.preferred_end is not None:
        lines.append(
            _signed(
                profile,
                "(d) end of a vocal phrase",
                row.preferred_end,
                _nearest([phrase.end for phrase in vocal_phrases(profile)], row.preferred_end),
            )
        )
        lines.append(
            _signed(
                profile,
                "(e) start of a break",
                row.preferred_end,
                _nearest(_break_starts(profile), row.preferred_end),
            )
        )
    return lines


def takeover_reading(profile: SongProfile, main_start: float | None) -> str:
    """Whether an annotated start sits on the intro end or the first vocal."""
    if main_start is None:
        return "no main_start was set."
    bar = _bar_seconds(profile, main_start) or 2.0
    intro = _intro_end(profile)
    vocal = _first_vocal(profile)
    near = max(bar, 2.0)
    checks: list[str] = []
    if intro is not None and abs(intro - main_start) <= near:
        checks.append(f"intro end {clock(intro)}")
    if vocal is not None and abs(vocal - main_start) <= near:
        checks.append(f"first vocal {clock(vocal)}")
    if checks:
        return "it fits " + " and ".join(checks) + "."
    intro_text = "none" if intro is None else clock(intro)
    vocal_text = "none" if vocal is None else clock(vocal)
    return f"it does not sit on the intro end ({intro_text}) or the first vocal ({vocal_text})."


def format_delta(profile: SongProfile, name: str, proposed: float, annotated: float) -> str:
    """Error of one proposed edge, in seconds and in bars."""
    delta = proposed - annotated
    bar = _bar_seconds(profile, annotated)
    bars = "" if bar <= 0 else f" ({delta / bar:+.2f} bars)"
    return f"{name} {delta:+.2f}s{bars}"


def clock(seconds: float) -> str:
    """Format seconds as m:ss."""
    whole = int(round(seconds))
    return f"{whole // 60}:{whole % 60:02d}"


_DRUM_BASS_CACHE: dict[str, list[float] | None] = {}


def _drum_bass_curve(profile: SongProfile) -> list[float] | None:
    """One energy value per second for the drum stem plus the bass stem."""
    if profile.song_id in _DRUM_BASS_CACHE:
        return _DRUM_BASS_CACHE[profile.song_id]
    drums = profile.stem_paths.get("drums")
    bass = profile.stem_paths.get("bass")
    if not drums or not bass:
        _DRUM_BASS_CACHE[profile.song_id] = None
        return None
    import soundfile

    from aidj.analyzer.beat_tracker import to_mono
    from aidj.analyzer.energy import measure_energy

    drum_audio, drum_sr = soundfile.read(drums, always_2d=True)
    bass_audio, bass_sr = soundfile.read(bass, always_2d=True)
    if int(drum_sr) != int(bass_sr):
        _DRUM_BASS_CACHE[profile.song_id] = None
        return None
    left = to_mono(np.asarray(drum_audio, dtype=np.float32).T)
    right = to_mono(np.asarray(bass_audio, dtype=np.float32).T)
    width = min(left.size, right.size)
    if width < int(drum_sr):
        _DRUM_BASS_CACHE[profile.song_id] = None
        return None
    mixed = (left[:width] + right[:width]).astype(np.float32, copy=False)
    curve = measure_energy(mixed, int(drum_sr)).energy_curve
    _DRUM_BASS_CACHE[profile.song_id] = curve
    return curve


def _sustained_rise(curve: list[float]) -> float | None:
    """First second where the energy rises and stays up for a few seconds."""
    if len(curve) < 6:
        return None
    values = np.asarray(curve, dtype=np.float64)
    baseline = float(np.median(values[: min(8, len(values))]))
    height = float(np.percentile(values, 75))
    if height <= baseline + 0.05:
        return None
    line = baseline + 0.4 * (height - baseline)
    hold = 3
    for index in range(1, len(values) - hold):
        if values[index] <= values[index - 1]:
            continue
        if float(np.min(values[index : index + hold])) < line:
            continue
        return float(index)
    return None


def _energy_drops(curve: list[float]) -> list[float]:
    """Seconds where the energy falls and stays down for a few seconds.

    A one-second wiggle is not a drop. The next three seconds have to sit
    clearly below the three seconds before the fall.
    """
    if len(curve) < 8:
        return []
    values = np.asarray(curve, dtype=np.float64)
    drops: list[float] = []
    hold = 3
    for index in range(hold, len(values) - hold):
        before = float(np.mean(values[index - hold : index]))
        after = float(np.mean(values[index : index + hold]))
        if before - after < 0.12 or after > before * 0.85:
            continue
        if drops and index - drops[-1] < hold:
            continue
        drops.append(float(index))
    return drops


def _first_vocal_any(profile: SongProfile) -> float | None:
    """First vocal onset in the song, including anything inside the intro."""
    for index, level in enumerate(profile.vocal_activity):
        if level >= VOCAL_THRESHOLD:
            return index * VOCAL_HOP_SECONDS
    return None


def _nearest_eight_bar(profile: SongProfile, time: float) -> float | None:
    """Nearest downbeat that is a multiple of 8 from the first downbeat."""
    if profile.phrase_boundaries:
        return _nearest(profile.phrase_boundaries, time)
    if len(profile.downbeat_times) < 2:
        return None
    boundaries = [
        float(profile.downbeat_times[index])
        for index in range(0, len(profile.downbeat_times), 8)
    ]
    return _nearest(boundaries, time)


def _first_energy_rise(profile: SongProfile) -> float | None:
    """First section start that is louder than the section before it."""
    if len(profile.sections) < 2 or not profile.energy_curve:
        return None
    for earlier, later in zip(profile.sections, profile.sections[1:], strict=False):
        before = _span_energy(profile, earlier.start, earlier.end)
        after = _span_energy(profile, later.start, later.end)
        if after > before + 0.02:
            return float(later.start)
    return None


def _span_energy(profile: SongProfile, start: float, end: float) -> float:
    """Mean stored energy between two times."""
    curve = profile.energy_curve
    if not curve:
        return 0.0
    first = min(max(int(start), 0), len(curve) - 1)
    last = min(max(int(end), first + 1), len(curve))
    return float(np.mean(curve[first:last]))


def _phrases(
    activity: list[float],
    threshold: float,
    gap_seconds: float | None,
) -> list[VocalPhrase]:
    """Split ``activity`` wherever it stays under ``threshold`` for the gap."""
    if not activity:
        return []
    gap = settings.vocal_phrase_gap_seconds if gap_seconds is None else gap_seconds
    needed = max(1, int(np.ceil(gap / VOCAL_HOP_SECONDS - 1e-9)))
    phrases: list[VocalPhrase] = []
    start_index: int | None = None
    silent = 0
    for index, level in enumerate(activity):
        if level >= threshold:
            if start_index is None:
                start_index = index
            silent = 0
            continue
        if start_index is None:
            continue
        silent += 1
        if silent >= needed:
            phrases.append(_phrase(start_index, index - silent + 1))
            start_index = None
            silent = 0
    if start_index is not None:
        phrases.append(_phrase(start_index, len(activity)))
    return phrases


def _lead_limits(activity: list[float]) -> list[float]:
    """A local bar for each frame. A dip under the surrounding loud level is not lead."""
    half = max(1, int(round(_LEAD_WINDOW_SECONDS / 2.0 / VOCAL_HOP_SECONDS)))
    limits: list[float] = []
    for index in range(len(activity)):
        window = activity[max(0, index - half) : index + half + 1]
        loud = float(np.percentile(window, 80))
        limits.append(max(VOCAL_THRESHOLD, _LEAD_HIGH_FRACTION * loud))
    return limits


def _bar_ends(
    profile: SongProfile,
    main_start: float,
    rule: WindowRule,
) -> tuple[float, float, str]:
    """Preferred and max ends a fixed number of bars after ``main_start``."""
    bar = _bar_seconds(profile, main_start) or 2.0
    preferred = main_start + rule.preferred_bars * bar
    maximum = main_start + rule.max_bars * bar
    if profile.duration > 0:
        maximum = min(maximum, profile.duration)
        preferred = min(preferred, maximum)
    return preferred, maximum, "other"


def _phrase(start_index: int, end_index: int) -> VocalPhrase:
    """Convert vocal frames to a phrase."""
    return VocalPhrase(
        start=start_index * VOCAL_HOP_SECONDS,
        end=end_index * VOCAL_HOP_SECONDS,
    )


def _collect_break(
    profile: SongProfile,
    found: list[TimeSpan],
    start_index: int,
    end_index: int,
    minimum: float,
) -> None:
    """Snap one silent run to bars when it is long enough to skip."""
    start = start_index * VOCAL_HOP_SECONDS
    end = end_index * VOCAL_HOP_SECONDS
    if end - start < minimum:
        return
    snapped_start = _snap_bar(profile, start)
    snapped_end = _snap_bar(profile, end)
    if snapped_end <= snapped_start:
        snapped_start, snapped_end = start, end
    bpm, offset = _grid(profile, snapped_start)
    found.append(
        TimeSpan(
            start=snapped_start,
            end=snapped_end,
            local_bpm=bpm,
            local_offset=offset,
        )
    )


def _best_start(by_id: dict[str, SongProfile], rows: list[PlayWindowRow]) -> str:
    """The start cue with the smallest median error on the training songs."""
    errors = {name: [] for name in _START_RULES}
    for row in rows:
        profile = by_id.get(row.song_id)
        if profile is None or row.main_start is None:
            continue
        for name in _START_RULES:
            cue = _start_cue(profile, name)
            if cue is None:
                continue
            errors[name].append(abs(cue - row.main_start))
    return _lowest(errors, "intro_end")


def _best_end(by_id: dict[str, SongProfile], rows: list[PlayWindowRow], start: str) -> str:
    """The end cue with the smallest median error on the training songs."""
    errors = {name: [] for name in _END_RULES}
    for row in rows:
        profile = by_id.get(row.song_id)
        if profile is None or row.preferred_end is None:
            continue
        raw = _start_cue(profile, start)
        main = _snap_start(profile, raw)
        for name in _END_RULES:
            end, _maximum, _kind = _ends(profile, main, name)
            errors[name].append(abs(end - row.preferred_end))
    return _lowest(errors, "vocal_phrase")


def _lowest(errors: dict[str, list[float]], default: str) -> str:
    """Pick a cue only when its median error is within about one bar.

    A tie, or a cue that misses the annotations, keeps ``default``. The
    default is the intro end and a vocal-phrase end.
    """
    ranked = [(float(np.median(values)), name) for name, values in errors.items() if values]
    if not ranked:
        return default
    best = min(value for value, _name in ranked)
    if best > 2.0:
        return default
    winners = [name for value, name in ranked if abs(value - best) < 1e-9]
    if default in winners:
        return default
    return winners[0]


def _start_cue(profile: SongProfile, name: str) -> float | None:
    """One measured place a window might take over."""
    if name == "groove":
        return groove_onset_time(profile)
    if name == "first_vocal_any":
        return _first_vocal_any(profile)
    if name == "last_offset":
        anchor = groove_onset_time(profile) or _first_vocal_any(profile) or 0.0
        return last_vocal_offset_before(profile, anchor)
    if name == "eight_bar":
        anchor = groove_onset_time(profile)
        return _nearest_eight_bar(profile, 12.0 if anchor is None else anchor)
    if name == "energy_rise":
        return _first_energy_rise(profile)
    if name == "first_vocal":
        return _first_vocal(profile)
    if name == "reliable_start":
        return _reliable_start(profile)
    return _intro_end(profile)


def _ends(profile: SongProfile, main_start: float, kind: str) -> tuple[float, float, str]:
    """Preferred end, max end, and why the preferred end was chosen."""
    low = main_start + settings.play_window_min_seconds
    high = main_start + settings.play_window_max_seconds
    if profile.duration > 0:
        high = min(high, profile.duration)
        low = min(low, high)
    if kind == "break_start":
        times = [item.start for item in profile.instrumental_breaks if low <= item.start <= high]
        label = "break_start"
    else:
        times = [phrase.end for phrase in vocal_phrases(profile) if low <= phrase.end <= high]
        label = "vocal_phrase_end"
    if not times:
        times = [time for time in profile.phrase_boundaries if low <= time <= high]
        label = "other"
    if not times:
        fallback = min(high, profile.duration if profile.duration > 0 else high)
        return fallback, fallback, "other"
    snapped: list[float] = []
    for time in times:
        boundary = _snap_boundary(profile, time)
        if boundary < low - max(_bar_seconds(profile, time), 0.0):
            continue
        snapped.append(boundary)
    if not snapped:
        snapped = [_snap_boundary(profile, time) for time in times]
    inside = [time for time in snapped if _inside(profile.grid_reliable_regions, time)]
    pool = inside or snapped
    preferred = min(pool)
    maximum = max(pool)
    return preferred, max(maximum, preferred), label


def _skips_inside(profile: SongProfile, start: float, end: float) -> list[tuple[float, float]]:
    """Breaks that sit inside the window, after the song has taken over."""
    skips: list[tuple[float, float]] = []
    for item in profile.instrumental_breaks:
        if item.start <= start + 1.0 or item.end > end + 1.0:
            continue
        if item.end <= item.start:
            continue
        skips.append((item.start, item.end))
    return skips


def _snap_start(profile: SongProfile, raw: float | None) -> float:
    """Move the takeover to a phrase boundary, inside the reliable grid when possible."""
    if raw is None:
        raw = _reliable_start(profile) or 0.0
    snapped = _snap_boundary(profile, raw)
    if _inside(profile.grid_reliable_regions, snapped):
        return snapped
    reliable = [
        time
        for time in profile.phrase_boundaries
        if _inside(profile.grid_reliable_regions, time)
    ]
    if not reliable:
        return snapped
    return min(reliable, key=lambda time: abs(time - raw))


def _snap_boundary(profile: SongProfile, time: float) -> float:
    """Nearest phrase boundary, or the nearest bar when the song has no phrases."""
    if profile.phrase_boundaries:
        return min(
            profile.phrase_boundaries,
            key=lambda boundary: (abs(boundary - time), -boundary),
        )
    return _snap_bar(profile, time)


def _snap_bar(profile: SongProfile, time: float) -> float:
    """Nearest bar line of the local grid."""
    bpm, offset = _grid(profile, time)
    if bpm is None or bpm <= 0 or offset is None:
        return time
    bar = 240.0 / bpm
    index = int(round((time - offset) / bar))
    return offset + index * bar


def _intro_end(profile: SongProfile) -> float | None:
    """End of the first section marked as an intro."""
    ends = [section.end for section in profile.sections if section.label == "intro"]
    if not ends:
        return None
    return float(min(ends))


def _first_vocal(profile: SongProfile) -> float | None:
    """First vocal onset after the intro. The intro end is zero when it is missing."""
    if not profile.vocal_activity:
        return None
    after = _intro_end(profile) or 0.0
    for index, level in enumerate(profile.vocal_activity):
        time = index * VOCAL_HOP_SECONDS
        if time + 1e-6 >= after and level >= VOCAL_THRESHOLD:
            return time
    return None


def _break_starts(profile: SongProfile) -> list[float]:
    """Starts of stored instrumental breaks and of long gaps in the beat grid."""
    starts = [item.start for item in profile.instrumental_breaks]
    beats = sorted(profile.beat_times)
    if len(beats) < 2:
        return starts
    gaps = [later - earlier for earlier, later in zip(beats, beats[1:], strict=False)]
    typical = float(np.median(gaps))
    if typical <= 0:
        return starts
    for earlier, gap in zip(beats, gaps, strict=False):
        if gap > typical * 2.0:
            starts.append(float(earlier))
    return starts


def _reliable_start(profile: SongProfile) -> float | None:
    """Start of the earliest reliable grid span."""
    if not profile.grid_reliable_regions:
        return None
    return float(min(region.start for region in profile.grid_reliable_regions))


def _entry_point(profile: SongProfile) -> float:
    """Where the song can first be heard. That is the intro, or the start."""
    starts = [section.start for section in profile.sections if section.label == "intro"]
    if starts:
        return float(min(starts))
    if profile.phrase_boundaries:
        return float(profile.phrase_boundaries[0])
    return 0.0


def _grid(profile: SongProfile, time: float) -> tuple[float | None, float | None]:
    """Local tempo line at ``time``, then the song grid."""
    for segment in profile.local_tempo_map:
        if segment.start - 1e-3 <= time <= segment.end + 1e-3:
            return float(segment.local_bpm), float(segment.local_offset)
    if profile.grid_bpm:
        offset = 0.0 if profile.grid_offset is None else float(profile.grid_offset)
        return float(profile.grid_bpm), offset
    return None, None


def _bar_seconds(profile: SongProfile, time: float) -> float:
    """Length of one bar at ``time``."""
    bpm, _offset = _grid(profile, time)
    if bpm is None or bpm <= 0:
        return 0.0
    return 240.0 / bpm


def _section_at(profile: SongProfile, time: float) -> str:
    """Section label covering ``time``."""
    for section in profile.sections:
        if section.start - 1e-6 <= time <= section.end + 1e-6:
            return section.label
    return ""


def _vocal_on(profile: SongProfile, time: float) -> bool:
    """True when the vocal frame at ``time`` is at or above the threshold."""
    if not profile.vocal_activity:
        return False
    index = int(time / VOCAL_HOP_SECONDS)
    if index < 0 or index >= len(profile.vocal_activity):
        return False
    return profile.vocal_activity[index] >= VOCAL_THRESHOLD


def _vocal_events(profile: SongProfile, time: float) -> str:
    """Vocal onsets and offsets within two seconds of ``time``."""
    events: list[str] = []
    for phrase in vocal_phrases(profile):
        if abs(phrase.start - time) <= 2.0:
            events.append(f"onset {clock(phrase.start)}")
        if abs(phrase.end - time) <= 2.0:
            events.append(f"offset {clock(phrase.end)}")
    return ", ".join(events) if events else "none"


def _energy_at(profile: SongProfile, time: float) -> tuple[float | None, float | None]:
    """Energy at this second, and the change per second around it."""
    curve = profile.energy_curve
    if not curve:
        return None, None
    index = min(max(int(time), 0), len(curve) - 1)
    earlier = curve[max(0, index - 1)]
    later = curve[min(len(curve) - 1, index + 1)]
    span = min(len(curve) - 1, index + 1) - max(0, index - 1)
    slope = None if span <= 0 else (later - earlier) / span
    return float(curve[index]), slope


def _inside(spans: list[TimeSpan], time: float) -> bool:
    """True when ``time`` falls inside one span."""
    return any(span.start - 1e-6 <= time <= span.end + 1e-6 for span in spans)


def _nearest(times: list[float], time: float) -> float | None:
    """The closest time in ``times``."""
    if not times:
        return None
    return min(times, key=lambda candidate: abs(candidate - time))


def _offset_text(milliseconds: float | None, bars: float | None) -> str:
    """Downbeat offset in milliseconds and bars."""
    if milliseconds is None:
        return "none"
    bar_text = "none" if bars is None else f"{bars:+.2f} bars"
    return f"{milliseconds:+.0f} ms ({bar_text})"


def _hypothesis_line(
    profile: SongProfile,
    target: float,
    label: str,
    cue: float | None,
) -> str:
    """One hypothesis compared with an annotated time."""
    return _signed(profile, label, target, cue)


def _signed(profile: SongProfile, label: str, target: float, cue: float | None) -> str:
    """Print how far a cue sits from the annotated time."""
    if cue is None:
        return f"  {label}: not available"
    delta = cue - target
    bar = _bar_seconds(profile, target)
    bars = "" if bar <= 0 else f", {delta / bar:+.2f} bars"
    return f"  {label}: {delta:+.2f} s{bars} (cue {clock(cue)})"
