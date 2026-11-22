"""Play windows from the fitted grid and the drum-plus-bass drops.

``entry_point`` is where the song can first be heard. ``main_start`` is the
takeover, a downbeat, not an 8-bar phrase line. Ends land on a sustained
drop between 28 and 52 bars after the takeover, or on a 40-bar fallback.
"""

from __future__ import annotations

from aidj.analyzer.dataset import beatmatch_regions
from aidj.analyzer.windows import groove_onset_time, stem_drop_times, vocal_phrases
from aidj.config import settings
from aidj.schemas import SongProfile, WindowOption

START_RULES = ("stretch", "vocal_phrase", "drum_bass", "reliable")

_MIN_BARS = 24.0
_DROP_MIN_BARS = 28.0
_DROP_MAX_BARS = 52.0
_FALLBACK_BARS = 40.0


def window_options(profile: SongProfile) -> list[WindowOption]:
    """Return the intro window, and a hook window when the song breaks down."""
    bpm = _bpm(profile)
    if bpm <= 0 or _bars_between(0.0, profile.duration, bpm) + 1e-6 < _MIN_BARS:
        return []
    windows: list[WindowOption] = []
    intro = _intro_window(profile, bpm)
    if intro is not None:
        windows.append(intro)
    hook = _hook_window(profile, bpm)
    if hook is not None:
        windows.append(hook)
    return windows


def _intro_window(profile: SongProfile, bpm: float) -> WindowOption | None:
    """Take over on the configured downbeat, after a beatless opening."""
    start = main_start_time(profile)
    if start is None:
        return None
    ends = _ends(profile, start, bpm)
    if not ends:
        return None
    return _option(profile, start, ends, "intro", settings.main_start_rule)


def _hook_window(profile: SongProfile, bpm: float) -> WindowOption | None:
    """Start on the downbeat where the drums return after the first breakdown."""
    if not profile.instrumental_breaks:
        return None
    breakdown = profile.instrumental_breaks[0]
    start = _return_downbeat(profile, breakdown.end, bpm)
    if start is None:
        return None
    ends = _ends(profile, start, bpm)
    if not ends:
        return None
    return _option(
        profile,
        start,
        ends,
        "hook",
        f"return after break {breakdown.start:.2f}-{breakdown.end:.2f}",
    )


def _ends(profile: SongProfile, start: float, bpm: float) -> list[float]:
    """Drops from 28 to 52 bars after ``start``, or one 40-bar fallback.

    The end stays inside the reliable stretch when that stretch is long
    enough. A short stretch still gets a window, running on toward 40 bars.
    """
    bar = 240.0 / bpm
    hard = start + _DROP_MAX_BARS * bar
    if profile.duration > 0:
        hard = min(hard, profile.duration)
    region_end = _region_end_after(profile, start)
    soft = hard
    if region_end is not None and _bars_between(start, region_end, bpm) >= _MIN_BARS:
        soft = min(hard, region_end)
    found = [
        drop
        for drop in stem_drop_times(profile)
        if start + _DROP_MIN_BARS * bar - 1e-6 <= drop <= soft + 1e-6
    ]
    if not found:
        fallback = min(start + _FALLBACK_BARS * bar, soft)
        if _bars_between(start, fallback, bpm) + 1e-6 >= _MIN_BARS:
            found = [fallback]
    return sorted(
        end for end in found if _bars_between(start, end, bpm) + 1e-6 >= _MIN_BARS
    )


def _clear_time(profile: SongProfile) -> float:
    """When the beatless opening, and a break that covers that opening, are over.

    A breakdown later in the song belongs to the hook window. It does not
    push the intro entry back.
    """
    regions = beatmatch_regions(profile)
    clear = min(region.start for region in regions) if regions else 0.0
    for span in profile.instrumental_breaks:
        covers_opening = span.start <= 20.0 and span.start <= clear + 1.0 and span.end > clear
        if covers_opening:
            clear = span.end
    return clear


def main_start_time(
    profile: SongProfile,
    rule: str | None = None,
    *,
    fallback: bool = True,
) -> float | None:
    """The takeover downbeat for ``rule``.

    A missing cue uses the stretch rule when ``fallback`` is set. The
    comparison table turns that off so a rule that does not apply stays missing.
    """
    name = settings.main_start_rule if rule is None else rule
    found = _START_CUES.get(name, _main_stretch)(profile)
    if found is None and fallback and name != "stretch":
        return _main_stretch(profile)
    return found


def place_entry(
    main_start: float,
    entry_point: float,
    overlap: float,
    bpm: float,
) -> tuple[float, float]:
    """Where the incoming song is first heard, and the overlap that fits.

    The song enters ``overlap`` seconds before the takeover. When the takeover
    is earlier than that, it enters on the first usable downbeat and the
    overlap shrinks to the whole bars that fit, at least four when they fit.
    A takeover at the start of the file has no earlier audio, so the join stays
    the requested length and the song enters at that downbeat.
    """
    earliest = max(0.0, min(entry_point, main_start))
    room = main_start - earliest
    if room <= 0.05:
        return earliest, overlap
    if room + 1e-6 >= overlap and main_start + 1e-6 >= overlap:
        return main_start - overlap, overlap
    bar = 240.0 / bpm if bpm > 0 else 2.0
    bars = int(room / bar + 1e-6) if bar > 0 else 0
    if bars < 4 and room + 1e-6 >= 4.0 * bar:
        bars = 4
    length = max(0.0, bars * bar)
    return main_start - length, length


def entry_is_beatless(profile: SongProfile, entry: float, main_start: float) -> bool:
    """True when the audio before the takeover is outside a reliable stretch."""
    if main_start <= entry + 0.05:
        return False
    return not span_inside_reliable(profile, entry, main_start)


def fit_planned_end(
    profile: SongProfile,
    main_start: float,
    proposed: float,
    overlap: float,
) -> tuple[float, bool, str]:
    """Pull ``proposed`` earlier when the join would leave a reliable stretch.

    The returned bool is false when no beat-matched end fits. The note is
    empty when the proposed end already fits.
    """
    if span_inside_reliable(profile, proposed, proposed + overlap):
        return proposed, True, ""
    limit = _latest_reliable_end(profile, main_start, overlap)
    pulled = min(proposed, limit)
    bar = 240.0 / _bpm(profile) if _bpm(profile) > 0 else 2.0
    long_enough = pulled + 1e-6 >= main_start + _MIN_BARS * bar
    if long_enough and span_inside_reliable(profile, pulled, pulled + overlap):
        return pulled, True, "end pulled inside the reliable stretch"
    capped = proposed
    if profile.duration > 0:
        capped = min(proposed, max(0.0, profile.duration - overlap))
    return capped, False, "end leaves the reliable stretch"


def span_inside_reliable(profile: SongProfile, start: float, end: float) -> bool:
    """True when the whole span sits inside one reliable stretch."""
    if end + 1e-6 < start:
        return False
    if profile.duration > 0 and end > profile.duration + 0.05:
        return False
    for region in profile.grid_reliable_regions:
        if region.start - 0.05 <= start and end <= region.end + 0.05:
            return True
    return False


def _main_stretch(profile: SongProfile) -> float | None:
    """First downbeat of the first long reliable stretch after a beatless opening."""
    clear = _clear_time(profile)
    begun = [region for region in beatmatch_regions(profile) if region.start + 1e-6 >= clear]
    pool = begun or [region for region in beatmatch_regions(profile) if region.end > clear + 1e-6]
    if not pool:
        pool = [region for region in profile.grid_reliable_regions if region.end > clear + 1e-6]
    if not pool:
        return _downbeat_at_or_after(profile, clear)
    region = min(pool, key=lambda item: item.start)
    return _downbeat_at_or_after(profile, max(region.start, clear))


def _main_vocal(profile: SongProfile) -> float | None:
    """First downbeat after the opening vocal phrase, when that phrase ends within 30 s."""
    phrases = vocal_phrases(profile)
    if not phrases or phrases[0].end > 30.0:
        return None
    return _downbeat_at_or_after(profile, phrases[0].end)


def _main_drums(profile: SongProfile) -> float | None:
    """First downbeat after the first sustained drum-plus-bass onset."""
    onset = groove_onset_time(profile)
    if onset is None:
        return None
    return _downbeat_at_or_after(profile, onset)


def _main_reliable(profile: SongProfile) -> float | None:
    """First downbeat that sits on the earliest reliable grid."""
    if not profile.grid_reliable_regions:
        return None
    start = min(region.start for region in profile.grid_reliable_regions)
    return _downbeat_at_or_after(profile, start)


_START_CUES = {
    "stretch": _main_stretch,
    "vocal_phrase": _main_vocal,
    "drum_bass": _main_drums,
    "reliable": _main_reliable,
}


def _option(
    profile: SongProfile,
    start: float,
    ends: list[float],
    entry_type: str,
    evidence: str,
) -> WindowOption:
    """A window whose takeover is ``start`` and whose entry is the song's beginning."""
    return WindowOption(
        start=start,
        main_start=start,
        entry_point=_song_entry(profile),
        end_candidates=ends,
        entry_type=entry_type,
        evidence=evidence,
    )


def _song_entry(profile: SongProfile) -> float:
    """The first usable downbeat, where the song itself can start."""
    beat = _downbeat_at_or_after(profile, 0.0)
    return 0.0 if beat is None else beat


def _downbeat_at_or_after(profile: SongProfile, time: float) -> float | None:
    """The downbeat at ``time``, or the next one."""
    marks = [float(mark) for mark in profile.downbeat_times if mark + 1e-3 >= time]
    if marks:
        return min(marks)
    bpm = _bpm(profile)
    if bpm <= 0:
        return None
    step = 240.0 / bpm
    if step <= 0:
        return None
    count = int(time / step + 1e-6)
    beat = count * step
    if beat + 1e-3 < time:
        beat += step
    return float(beat)


def _latest_reliable_end(profile: SongProfile, main_start: float, overlap: float) -> float:
    """The latest overlap start whose join stays inside the takeover's stretch and the file."""
    limit = profile.duration - overlap if profile.duration > 0 else main_start + 10_000.0
    regions = [
        region
        for region in profile.grid_reliable_regions
        if region.start - 0.05 <= main_start <= region.end + 0.05
    ]
    if not regions and profile.grid_reliable_regions:
        regions = list(profile.grid_reliable_regions)
    if regions:
        limit = min(limit, max(region.end for region in regions) - overlap)
    return limit


def _return_downbeat(profile: SongProfile, after: float, bpm: float) -> float | None:
    """The first downbeat at or after the breakdown, on a drop when one exists."""
    drops = [drop for drop in stem_drop_times(profile) if drop + 1e-6 >= after]
    target = drops[0] if drops else after
    marks = list(profile.downbeat_times) or [target]
    later = [mark for mark in marks if mark + 1e-6 >= target]
    if not later:
        return None
    start = float(later[0])
    if _bars_between(start, _horizon(profile, start), bpm) + 1e-6 < _MIN_BARS:
        return None
    return start


def _horizon(profile: SongProfile, start: float) -> float:
    """The latest time a window from ``start`` is allowed to reach."""
    bpm = _bpm(profile)
    cap = start + _DROP_MAX_BARS * (240.0 / bpm)
    if profile.duration > 0:
        cap = min(cap, profile.duration)
    return cap


def _region_end_after(profile: SongProfile, start: float) -> float | None:
    """End of the reliable stretch that contains ``start``."""
    for region in beatmatch_regions(profile):
        if region.start - 1e-6 <= start <= region.end + 1e-6:
            return float(region.end)
    return None


def _bars_between(start: float, end: float, bpm: float) -> float:
    """How many bars fit between two times at ``bpm``."""
    if bpm <= 0 or end <= start:
        return 0.0
    return (end - start) * bpm / 240.0


def _bpm(profile: SongProfile) -> float:
    """Grid tempo, then the display tempo."""
    if profile.grid_bpm:
        return float(profile.grid_bpm)
    if profile.bpm:
        return float(profile.bpm)
    return 0.0
