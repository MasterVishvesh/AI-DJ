"""Overlap geometry for one transition. The audio engine only reads the MixPlan."""

from __future__ import annotations

import logging
import math

import numpy as np

from aidj.analyzer.local_tempo import get_local_grid, get_local_tempo, max_overlap_bars
from aidj.analyzer.stems import VOCAL_HOP_SECONDS, VOCAL_THRESHOLD, vocals_active_between
from aidj.analyzer.vocal_estimate import vocal_mode
from aidj.config import settings
from aidj.schemas import MixPlan, SongProfile, TempoStrategy, TransitionType

logger = logging.getLogger(__name__)

_BAR_CHOICES = (8, 4, 2)
_QUICK_BARS = 2
_MIN_BARS = 2
_EXIT_PHRASES = 2
_ENERGY_TIE = 0.05


def snap_overlap_bars(raw_bars: float) -> int:
    """Round a bar count down to 8, 4, or 2. Zero when it is under 2."""
    for size in _BAR_CHOICES:
        if raw_bars + 1e-6 >= size:
            return size
    return 0


def choose_tempo(outgoing_bpm: float, incoming_bpm: float) -> tuple[float, float, TempoStrategy]:
    """Pick the stretch closest to 1 among the incoming song's tempo and its doubles.

    Returns the librosa-style rate (above 1 speeds the incoming audio up),
    the musical tempo ratio (effective incoming BPM over outgoing BPM), and
    the strategy that produced them.
    """
    if outgoing_bpm <= 0 or incoming_bpm <= 0:
        return 1.0, 1.0, TempoStrategy.none
    choices = (
        (outgoing_bpm / incoming_bpm, incoming_bpm / outgoing_bpm, TempoStrategy.match),
        (
            outgoing_bpm / (incoming_bpm / 2.0),
            (incoming_bpm / 2.0) / outgoing_bpm,
            TempoStrategy.half_time,
        ),
        (
            outgoing_bpm / (incoming_bpm * 2.0),
            (incoming_bpm * 2.0) / outgoing_bpm,
            TempoStrategy.double_time,
        ),
    )
    rate, ratio, strategy = min(choices, key=lambda item: abs(item[0] - 1.0))
    return float(rate), float(ratio), strategy


def build_mix_plan(
    outgoing: SongProfile,
    incoming: SongProfile,
    a_exit: float,
    b_entry: float,
    *,
    beatmatch_a: bool,
    beatmatch_b: bool,
    transition_type: TransitionType | None = None,
    overlap_bars: int | None = None,
    max_overlap_seconds: float | None = None,
    a_entry: float | None = None,
    min_played_fraction: float | None = None,
) -> MixPlan:
    """Fill the overlap fields from the two songs' local tempos.

    The normal overlap is ``settings.overlap_bars`` (4). Pass 8 for a long
    blend or 2 for a quick one. The result is capped by ``max_overlap_seconds``
    and by the reliable bars on each side. Two bars still beatmatch.
    """
    requested = settings.overlap_bars if overlap_bars is None else overlap_bars
    requested = snap_overlap_bars(float(requested))
    cap = settings.max_overlap_seconds if max_overlap_seconds is None else max_overlap_seconds
    a_exit = float(a_exit)
    b_entry = float(b_entry)
    a_bpm = _bpm_at(outgoing, a_exit)
    b_bpm = _bpm_at(incoming, b_entry)
    played_floor = settings.min_played_fraction
    if min_played_fraction is not None:
        played_floor = min_played_fraction
    fade, lowpass, a_exit, a_bpm, requested, vocal_energy, quieter = _vocal_exit(
        outgoing,
        incoming,
        a_exit,
        b_entry,
        a_bpm,
        b_bpm,
        requested,
        a_entry=a_entry,
        min_played_fraction=played_floor if a_entry is not None else None,
    )
    behind = max_overlap_bars(outgoing, a_exit, "out")
    ahead = max_overlap_bars(incoming, b_entry, "in")
    beatmatch = beatmatch_a and beatmatch_b and requested >= _MIN_BARS and a_bpm > 0 and b_bpm > 0
    if not beatmatch:
        logger.info(
            "non-beatmatched transition: %.1f bars behind and %.1f ahead",
            behind,
            ahead,
        )
        return _unmatched_plan(outgoing, incoming, a_exit, b_entry, transition_type)
    rate, ratio, strategy = choose_tempo(a_bpm, b_bpm)
    bars = _bars_that_fit(requested, a_bpm, b_bpm, rate, behind, ahead, cap)
    if bars < _MIN_BARS:
        return _unmatched_plan(outgoing, incoming, a_exit, b_entry, transition_type)
    overlap_seconds = bars * 240.0 / a_bpm
    incoming_seconds = overlap_seconds * rate
    overlap_start = a_exit - overlap_seconds
    fraction, vocal_path = _vocal_path(
        outgoing,
        incoming,
        overlap_start,
        b_entry,
        a_bpm,
        b_bpm,
        bars,
        fade,
        lowpass,
        vocal_energy,
        allow_instrumental=vocal_mode(outgoing) != "estimate",
    )
    glide = settings.glide_bars if abs(ratio - 1.0) > settings.glide_skip_ratio else 0
    kind = transition_type or TransitionType.bass_swap
    if lowpass:
        kind = TransitionType.filter_sweep
    logger.info(
        "overlap %s bars (%.2fs), path %s, exit vocal energy %.3f, quieter bar %s, glide %s",
        bars,
        overlap_seconds,
        vocal_path or "plain",
        vocal_energy,
        quieter,
        glide,
    )
    return MixPlan(
        from_song=outgoing.song_id,
        to_song=incoming.song_id,
        mix_out_time=a_exit,
        mix_in_time=b_entry,
        duration_bars=bars,
        tempo_strategy=strategy,
        transition_type=kind,
        a_overlap_start=a_exit - overlap_seconds,
        a_exit=a_exit,
        b_entry=b_entry,
        b_overlap_end=b_entry + incoming_seconds,
        overlap_bars=bars,
        tempo_ratio=ratio,
        beatmatch_ok=True,
        fade_outgoing_vocals=fade and not lowpass,
        incoming_vocal_fraction=fraction,
        lowpass_outgoing=lowpass,
        glide_bars=glide,
        exit_vocal_energy=vocal_energy,
        quieter_exit_found=quieter,
        vocal_path=vocal_path,
    )


def choose_vocal_exit(
    profile: SongProfile,
    candidate: float,
    bpm: float,
    needed_bars: int,
    *,
    a_entry: float | None = None,
    min_played_fraction: float | None = None,
) -> tuple[float, float, bool]:
    """Pick the bar line within two phrases whose last beat is the quietest.

    The search stays inside the reliable grid. When ``a_entry`` and
    ``min_played_fraction`` are set, an earlier bar that would play less than
    that fraction of the song is left out. Among bars within a small energy
    tie, the end of a vocal phrase wins.

    Returns the exit time, the vocal energy of its last beat, and whether
    that energy is lower than the energy at ``candidate``.
    """
    candidate_energy = vocal_energy(profile, candidate - 60.0 / bpm, candidate) if bpm > 0 else 1.0
    if bpm <= 0 or needed_bars <= 0 or not profile.vocal_activity:
        return candidate, candidate_energy, False
    grid = get_local_grid(profile, candidate)
    if grid is None and candidate > 0.25:
        grid = get_local_grid(profile, candidate - 0.25)
    if grid is None or grid.local_bpm <= 0:
        return candidate, candidate_energy, False
    reach = _EXIT_PHRASES * _phrase_seconds(profile, bpm)
    beat = 60.0 / bpm
    grid_bar = 240.0 / grid.local_bpm
    earliest = _earliest_exit(profile, a_entry, min_played_fraction)
    index = int(round((candidate - grid.local_offset) / grid_bar))
    span = int(math.ceil(reach / grid_bar)) + 1
    options: list[tuple[float, float, bool]] = []
    for step in range(index - span, index + span + 1):
        exit_time = grid.local_offset + step * grid_bar
        if exit_time < candidate - reach - 1e-3 or exit_time > candidate + reach + 1e-3:
            continue
        if exit_time <= beat or exit_time + 1e-6 < earliest:
            continue
        if max_overlap_bars(profile, exit_time, "out") + 1e-6 < needed_bars:
            continue
        energy = vocal_energy(profile, exit_time - beat, exit_time)
        phrase_end = _is_phrase_end(profile, exit_time, bpm)
        options.append((exit_time, energy, phrase_end))
    if not options:
        return candidate, candidate_energy, False
    lowest = min(item[1] for item in options)
    pool = [item for item in options if item[1] <= lowest + _ENERGY_TIE]
    phrase_ends = [item for item in pool if item[2]]
    pool = phrase_ends or pool
    exit_time, energy, _phrase = min(pool, key=lambda item: (abs(item[0] - candidate), item[0]))
    quieter = energy + 1e-3 < candidate_energy and abs(exit_time - candidate) > 1e-2
    return exit_time, energy, quieter


def vocal_energy(profile: SongProfile, t0: float, t1: float) -> float:
    """Mean vocal activity in ``[t0, t1]``. Empty activity scores as silence."""
    if t1 <= t0 or not profile.vocal_activity:
        return 0.0
    start = max(0, int(math.floor(t0 / VOCAL_HOP_SECONDS)))
    end = min(len(profile.vocal_activity), int(math.ceil(t1 / VOCAL_HOP_SECONDS)))
    if start >= end:
        return 0.0
    window = profile.vocal_activity[start:end]
    return float(sum(window) / len(window))


def _vocal_exit(
    outgoing: SongProfile,
    incoming: SongProfile,
    a_exit: float,
    b_entry: float,
    a_bpm: float,
    b_bpm: float,
    requested: int,
    *,
    a_entry: float | None,
    min_played_fraction: float | None,
) -> tuple[bool, bool, float, float, int, float, bool]:
    """Move the exit onto the quietest allowed bar, or plan a fade or a low-pass.

    Returns fade, low-pass, the exit, the outgoing BPM, the requested bars,
    the last-beat vocal energy, and whether a quieter bar than the cue was found.
    """
    mode = vocal_mode(outgoing)
    has_vocal_stem = mode == "stems" and "vocals" in outgoing.stem_paths
    if mode == "none":
        return False, False, a_exit, a_bpm, requested, 0.0, False
    chosen, energy, quieter = choose_vocal_exit(
        outgoing,
        a_exit,
        a_bpm,
        requested,
        a_entry=a_entry,
        min_played_fraction=min_played_fraction,
    )
    if mode == "estimate":
        if abs(chosen - a_exit) > 1e-2:
            a_exit = chosen
            a_bpm = _bpm_at(outgoing, a_exit)
        lowpass = energy >= VOCAL_THRESHOLD
        return False, lowpass, a_exit, a_bpm, requested, energy, quieter
    if energy >= VOCAL_THRESHOLD and not has_vocal_stem and requested > _QUICK_BARS:
        shorter, short_energy, short_quieter = choose_vocal_exit(
            outgoing,
            a_exit,
            a_bpm,
            _QUICK_BARS,
            a_entry=a_entry,
            min_played_fraction=min_played_fraction,
        )
        if short_energy < VOCAL_THRESHOLD:
            chosen, energy, quieter = shorter, short_energy, short_quieter
            requested = _QUICK_BARS
    if abs(chosen - a_exit) > 1e-2:
        a_exit = chosen
        a_bpm = _bpm_at(outgoing, a_exit)
    fade = False
    lowpass = False
    if energy >= VOCAL_THRESHOLD:
        if has_vocal_stem:
            fade = True
        else:
            lowpass = True
            requested = min(requested, _QUICK_BARS)
    if _incoming_cannot_wait(outgoing, incoming, a_exit, b_entry, a_bpm, b_bpm, requested):
        lowpass = True
        fade = False
        requested = min(requested, _QUICK_BARS)
    return fade, lowpass, a_exit, a_bpm, requested, energy, quieter


def _incoming_cannot_wait(
    outgoing: SongProfile,
    incoming: SongProfile,
    a_exit: float,
    b_entry: float,
    a_bpm: float,
    b_bpm: float,
    requested: int,
) -> bool:
    """True when B is singing and there is no instrumental stem to hold it back."""
    if not _vocals_at(incoming, b_entry, b_bpm) or _has_instrumental(incoming):
        return False
    if a_bpm <= 0:
        return True
    start = a_exit - requested * 240.0 / a_bpm
    return vocal_energy(outgoing, start, start + 60.0 / a_bpm) >= VOCAL_THRESHOLD


def _vocal_path(
    outgoing: SongProfile,
    incoming: SongProfile,
    overlap_start: float,
    b_entry: float,
    a_bpm: float,
    b_bpm: float,
    bars: int,
    fade: bool,
    lowpass: bool,
    vocal_energy_at_exit: float,
    allow_instrumental: bool = True,
) -> tuple[float, str]:
    """Decide whether B's vocals wait, or the intro is allowed to sing.

    When A's vocals are already gone as B enters, B's intro is left in.
    Otherwise an instrumental stem holds B's vocal until A has faded.
    """
    if vocal_mode(outgoing) == "none":
        return 0.0, ""
    parts: list[str] = []
    if lowpass:
        parts.append("lowpass")
    elif vocal_energy_at_exit < VOCAL_THRESHOLD:
        parts.append("quiet_exit")
    elif fade:
        parts.append("vocal_fade")
    a_gone = True
    if a_bpm > 0 and outgoing.vocal_activity:
        beat = 60.0 / a_bpm
        a_gone = vocal_energy(outgoing, overlap_start, overlap_start + beat) < VOCAL_THRESHOLD
    b_singing = _vocals_at(incoming, b_entry, b_bpm)
    if lowpass:
        return 0.0, "+".join(parts)
    if a_gone and b_singing:
        parts.append("intro_vocals")
        return 0.0, "+".join(parts)
    hold = b_singing and allow_instrumental and _has_instrumental(incoming)
    if not a_gone and (fade or hold):
        if fade:
            fraction = 0.5
        else:
            fraction = max(0.5, (bars - 1) / bars) if bars else 0.5
        if hold:
            parts.append("instrumental_entry")
        return fraction, "+".join(parts)
    return 0.0, "+".join(parts)


def _earliest_exit(
    profile: SongProfile,
    a_entry: float | None,
    min_played_fraction: float | None,
) -> float:
    """The earliest exit that still plays the requested fraction of the song."""
    if a_entry is None or min_played_fraction is None or profile.duration <= 0:
        return 0.0
    return float(a_entry) + float(min_played_fraction) * profile.duration


def _is_phrase_end(profile: SongProfile, exit_time: float, bpm: float) -> bool:
    """True when the beat before the last beat was sung and the last beat drops."""
    beat = 60.0 / bpm
    previous = vocal_energy(profile, exit_time - 2.0 * beat, exit_time - beat)
    last = vocal_energy(profile, exit_time - beat, exit_time)
    return previous >= VOCAL_THRESHOLD and last + _ENERGY_TIE < previous


def _phrase_seconds(profile: SongProfile, bpm: float) -> float:
    """One phrase, from the stored boundaries or eight bars."""
    if len(profile.phrase_boundaries) >= 2:
        gaps = np.diff(np.asarray(profile.phrase_boundaries, dtype=np.float64))
        positive = gaps[gaps > 0.5]
        if positive.size:
            return float(np.median(positive))
    return 8.0 * 240.0 / bpm


def _vocals_at(profile: SongProfile, time: float, bpm: float) -> bool:
    """True when the bar that starts at ``time`` is above the vocal threshold."""
    if not profile.vocal_activity or bpm <= 0:
        return False
    return vocals_active_between(profile, time, time + 240.0 / bpm)


def _has_instrumental(profile: SongProfile) -> bool:
    """True when a no-vocal mix, or the stems that make one, is already stored."""
    names = set(profile.stem_paths)
    return "instrumental" in names or bool(names & {"drums", "bass", "other"})


def _bars_that_fit(
    bars: int,
    outgoing_bpm: float,
    incoming_bpm: float,
    rate: float,
    behind: float,
    ahead: float,
    max_seconds: float,
) -> int:
    """Drop 8 to 4 to 2 when the overlap would pass the cap or a reliable edge."""
    reliable_out = behind * 240.0 / outgoing_bpm
    reliable_in = ahead * 240.0 / incoming_bpm
    while bars:
        outgoing_seconds = bars * 240.0 / outgoing_bpm
        incoming_seconds = outgoing_seconds * rate
        fits_time = outgoing_seconds <= max_seconds + 1e-3
        fits_out = outgoing_seconds <= reliable_out + 1e-3
        fits_in = incoming_seconds <= reliable_in + 1e-3
        if fits_time and fits_out and fits_in:
            return bars
        bars = {8: 4, 4: 2, 2: 0}.get(bars, 0)
    return 0


def _unmatched_plan(
    outgoing: SongProfile,
    incoming: SongProfile,
    a_exit: float,
    b_entry: float,
    transition_type: TransitionType | None,
) -> MixPlan:
    """A transition that does not lock the beats."""
    kind = transition_type or TransitionType.echo_out
    if kind in (TransitionType.bass_swap, TransitionType.blend, TransitionType.stem_swap):
        kind = TransitionType.echo_out
    return MixPlan(
        from_song=outgoing.song_id,
        to_song=incoming.song_id,
        mix_out_time=a_exit,
        mix_in_time=b_entry,
        duration_bars=0,
        tempo_strategy=TempoStrategy.none,
        transition_type=kind,
        a_overlap_start=a_exit,
        a_exit=a_exit,
        b_entry=b_entry,
        b_overlap_end=b_entry,
        overlap_bars=0,
        tempo_ratio=1.0,
        beatmatch_ok=False,
    )


def _bpm_at(profile: SongProfile, time: float) -> float:
    """Local tempo at ``time``, then the fitted grid, then the display BPM."""
    local = get_local_tempo(profile, time)
    if local is not None and local > 0:
        return float(local)
    if profile.grid_bpm is not None and profile.grid_bpm > 0:
        return float(profile.grid_bpm)
    if profile.bpm is not None and profile.bpm > 0:
        return float(profile.bpm)
    return 0.0
