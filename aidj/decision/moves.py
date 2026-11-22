"""Choose a move for one join. The engine renders it; this module only decides.

Several moves can fit one pair. A stable seed picks among them so a set varies
from song to song and the same pair stays repeatable.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass

import numpy as np

from aidj.analyzer.stems import vocals_active_between
from aidj.analyzer.vocal_estimate import vocal_mode
from aidj.config import settings
from aidj.schemas import MixPlan, SongProfile, TempoStrategy, TransitionType

logger = logging.getLogger(__name__)

JOIN_POLICIES = ("fixed_10_15", "by_move")
TEMPO_MODES = ("a_master", "meet_middle")
SHORT_MOVES = (
    TransitionType.echo_cut_drop.value,
    TransitionType.filter_sweep_bass_kill_drop.value,
)
LONG_BLENDS = (
    TransitionType.long_crossfade.value,
    TransitionType.lowcut_layer_bass_swap.value,
    TransitionType.buildup_drop.value,
)


def meeting_point(
    bpm_outgoing: float,
    bpm_incoming: float,
) -> tuple[float, float, float, bool]:
    """Mean tempo and the two stretch fractions, after half-time or double-time.

    ``bpm_incoming`` is already aligned. The pair can be beat-matched when
    neither stretch is past the configured cap.
    """
    if bpm_outgoing <= 0 or bpm_incoming <= 0:
        return 0.0, 0.0, 0.0, False
    target = (bpm_outgoing + bpm_incoming) / 2.0
    stretch_a = target / bpm_outgoing - 1.0
    stretch_b = target / bpm_incoming - 1.0
    cap = settings.move_max_stretch
    allowed = abs(stretch_a) <= cap + 1e-9 and abs(stretch_b) <= cap + 1e-9
    return target, stretch_a, stretch_b, allowed


def allowed_moves(
    outgoing: SongProfile,
    incoming: SongProfile,
    *,
    bpm_outgoing: float,
    bpm_incoming: float,
    tempo_ratio: float,
) -> list[TransitionType]:
    """Every move this pair may use. The first one is the most specific."""
    gap = abs(tempo_ratio - 1.0)
    _target, _stretch_a, _stretch_b, meeting_ok = meeting_point(bpm_outgoing, bpm_incoming)
    grids = _has_grid(outgoing) and _has_grid(incoming)
    clash = _key_clash(outgoing, incoming)
    if not grids or gap > settings.move_meeting_gap or not meeting_ok:
        return [TransitionType.echo_cut_drop, TransitionType.long_crossfade]
    if clash:
        return [TransitionType.echo_cut_drop]
    allowed: list[TransitionType] = []
    if gap <= settings.move_meeting_gap and meeting_ok:
        allowed.append(TransitionType.lowcut_layer_bass_swap)
        allowed.append(TransitionType.filter_sweep_bass_kill_drop)
    if _energy_rise(outgoing, incoming) or _cross_genre_hook(outgoing, incoming):
        allowed.append(TransitionType.buildup_drop)
    if _similar_vibe(outgoing, incoming):
        allowed.append(TransitionType.long_crossfade)
    if not allowed:
        allowed.append(TransitionType.long_crossfade)
    return _unique(allowed)


def fixed_join_seconds(bpm: float) -> float:
    """A 10 to 15 second join, on a whole number of bars, near 12 seconds."""
    bar = 240.0 / bpm if bpm else 2.0
    best: float | None = None
    for bars in range(2, 20):
        seconds = bars * bar
        if seconds + 1e-6 < 10.0 or seconds - 1e-6 > 15.0:
            continue
        if best is None or abs(seconds - 12.0) < abs(best - 12.0):
            best = seconds
    return 12.0 if best is None else float(best)


def join_seconds(policy: str, move: str, bpm: float) -> float:
    """How long this join lasts under ``policy``.

    ``fixed_10_15`` is the same length for every move. ``by_move`` uses the
    move's own length, still inside 3 to 15 seconds. Beat-matched moves land
    on a whole number of bars. The filter length includes its lead-in.
    """
    if policy != "by_move":
        return fixed_join_seconds(bpm)
    if move == TransitionType.lowcut_layer_bass_swap.value:
        return _whole_bars(bpm, 4, 6, 3.0, 15.0, prefer_bars=5)
    if move == TransitionType.filter_sweep_bass_kill_drop.value:
        return _whole_bars(bpm, 1, 16, 3.0, 6.0, prefer_seconds=4.5)
    if move == TransitionType.echo_cut_drop.value:
        return 4.0
    if move == TransitionType.buildup_drop.value:
        return _whole_bars(bpm, 1, 8, 3.0, 15.0, prefer_bars=8)
    if move == TransitionType.long_crossfade.value:
        return 8.0
    return fixed_join_seconds(bpm)


@dataclass(frozen=True)
class JoinShape:
    """The move, the length, and the tempo a join should actually use."""

    move: str
    seconds: float
    stretch_outgoing: float
    stretch_incoming: float
    tempo_mode: str
    vocals: str
    reason: str
    lowpass: bool
    locked: bool


def shape_join(
    move: str,
    outgoing: SongProfile,
    incoming: SongProfile,
    *,
    policy: str,
    tempo_mode: str,
    bpm_outgoing: float,
    bpm_incoming: float,
    outgoing_end: float,
    incoming_start: float,
) -> JoinShape:
    """Apply the safe-join rules on top of the move the chooser picked.

    ``by_move`` will not fade two tempos that cannot lock, and it will not
    blend unknown vocals for more than 4 seconds. ``a_master`` leaves the
    outgoing song at its own tempo.
    """
    mode = tempo_mode if tempo_mode in TEMPO_MODES else "a_master"
    vocals = _vocal_knowledge(outgoing, incoming)
    gap = _tempo_gap(bpm_outgoing, bpm_incoming)
    seconds = join_seconds(policy, move, bpm_outgoing)
    reason = "chosen move"
    lowpass = False
    if policy == "by_move":
        move, seconds, reason, lowpass = _safe_move(
            move,
            outgoing,
            incoming,
            seconds=seconds,
            gap=gap,
            vocals=vocals,
            bpm_outgoing=bpm_outgoing,
            outgoing_end=outgoing_end,
            incoming_start=incoming_start,
        )
    elif gap > settings.move_lock_gap and move in _LOCKABLE:
        move = _drop_fallback(move)
        reason = "tempo gap above 8 percent, drop without a lock"
    locked = _can_lock(move, gap, policy)
    stretch_out, stretch_in = _tempo_stretches(mode, bpm_outgoing, bpm_incoming, locked)
    if not locked:
        stretch_out = 0.0
        stretch_in = 0.0
    return JoinShape(
        move=move,
        seconds=seconds,
        stretch_outgoing=stretch_out,
        stretch_incoming=stretch_in,
        tempo_mode=mode,
        vocals=vocals,
        reason=reason,
        lowpass=lowpass,
        locked=locked,
    )


def _safe_move(
    move: str,
    outgoing: SongProfile,
    incoming: SongProfile,
    *,
    seconds: float,
    gap: float,
    vocals: str,
    bpm_outgoing: float,
    outgoing_end: float,
    incoming_start: float,
) -> tuple[str, float, str, bool]:
    """The move and length after the lock rule and the unknown-vocal rule."""
    reason = "chosen move"
    lowpass = False
    if move == TransitionType.long_crossfade.value:
        if gap <= settings.move_middle_gap and _either_vocal_gap(
            outgoing, incoming, outgoing_end, incoming_start, seconds
        ):
            return move, min(seconds, 8.0), "tempos within 3 percent and a vocal gap", False
        move = _drop_fallback(move)
        seconds = join_seconds("by_move", move, bpm_outgoing)
        reason = "long crossfade needs a lock and a vocal gap"
    if gap > settings.move_lock_gap and move in _LOCKABLE:
        move = _drop_fallback(move)
        seconds = join_seconds("by_move", move, bpm_outgoing)
        reason = "tempo gap above 8 percent, drop without a lock"
    if vocals == "unknown" and move not in SHORT_MOVES:
        bar = 240.0 / bpm_outgoing if bpm_outgoing > 0 else 2.0
        seconds = min(seconds, 4.0, 2.0 * bar)
        lowpass = True
        reason = "unknown vocals, blend kept to 4 seconds"
    elif vocals == "unknown" and move in SHORT_MOVES:
        seconds = min(max(seconds, 3.0), 6.0)
        reason = "unknown vocals, drop"
    return move, seconds, reason, lowpass


def _drop_fallback(move: str) -> str:
    """A drop that does not lock tempo. A filter stays a filter. Anything else is an echo."""
    if move == TransitionType.filter_sweep_bass_kill_drop.value:
        return move
    return TransitionType.echo_cut_drop.value


def _can_lock(move: str, gap: float, policy: str) -> bool:
    """True when this move may stretch the incoming song onto the outgoing tempo."""
    if move == TransitionType.long_crossfade.value:
        return policy == "by_move" and gap <= settings.move_middle_gap + 1e-9
    if move not in _LOCKABLE:
        return False
    return gap <= settings.move_lock_gap + 1e-9


def _tempo_stretches(
    mode: str,
    bpm_outgoing: float,
    bpm_incoming: float,
    locked: bool,
) -> tuple[float, float]:
    """Outgoing and incoming stretch. ``a_master`` does not move the outgoing song."""
    if not locked or bpm_outgoing <= 0 or bpm_incoming <= 0:
        return 0.0, 0.0
    aligned, _strategy = _aligned_incoming(bpm_outgoing, bpm_incoming)
    if mode == "meet_middle" and _tempo_gap(bpm_outgoing, bpm_incoming) <= settings.move_middle_gap:
        _target, stretch_out, stretch_in, ok = meeting_point(bpm_outgoing, aligned)
        if ok:
            return stretch_out, stretch_in
    stretch_in = bpm_outgoing / aligned - 1.0
    if abs(stretch_in) <= settings.glide_skip_ratio:
        return 0.0, 0.0
    return 0.0, stretch_in


def _vocal_knowledge(outgoing: SongProfile, incoming: SongProfile) -> str:
    """``stems`` when either song has stem vocals. Otherwise ``unknown``."""
    if vocal_mode(outgoing) == "stems" or vocal_mode(incoming) == "stems":
        return "stems"
    return "unknown"


def _either_vocal_gap(
    outgoing: SongProfile,
    incoming: SongProfile,
    outgoing_end: float,
    incoming_start: float,
    seconds: float,
) -> bool:
    """True when stem vocals are quiet on at least one side of the overlap."""
    span = max(seconds, 0.5)
    outgoing_gap = _known_gap(outgoing, outgoing_end - span, outgoing_end)
    incoming_gap = _known_gap(incoming, incoming_start, incoming_start + span)
    return outgoing_gap or incoming_gap


def _known_gap(song: SongProfile, start: float, end: float) -> bool:
    """True when stem-based activity is present and quiet across the span."""
    if vocal_mode(song) != "stems" or not song.vocal_activity:
        return False
    return not vocals_active_between(song, start, end)


def _tempo_gap(bpm_outgoing: float, bpm_incoming: float) -> float:
    """Absolute tempo ratio after the closer half-time or double-time choice."""
    if bpm_outgoing <= 0 or bpm_incoming <= 0:
        return 0.0
    aligned, _strategy = _aligned_incoming(bpm_outgoing, bpm_incoming)
    return abs(aligned / bpm_outgoing - 1.0)


_LOCKABLE = frozenset(
    {
        TransitionType.lowcut_layer_bass_swap.value,
        TransitionType.filter_sweep_bass_kill_drop.value,
        TransitionType.buildup_drop.value,
        TransitionType.long_crossfade.value,
    }
)


def mood_gate(
    move: str,
    outgoing: SongProfile,
    incoming: SongProfile,
    pool: list[SongProfile],
    *,
    bpm_outgoing: float,
    bpm_incoming: float,
    tempo_ratio: float,
) -> str:
    """Use a short move when the mood step is too big for a long blend.

    A large energy step, or a relative vibe in the lowest third of the
    candidates, replaces a long blend with a filter or an echo cut.
    """
    if move not in LONG_BLENDS or not _mood_mismatch(outgoing, incoming, pool):
        return move
    allowed = allowed_moves(
        outgoing,
        incoming,
        bpm_outgoing=bpm_outgoing,
        bpm_incoming=bpm_incoming,
        tempo_ratio=tempo_ratio,
    )
    if TransitionType.filter_sweep_bass_kill_drop in allowed:
        return TransitionType.filter_sweep_bass_kill_drop.value
    return TransitionType.echo_cut_drop.value


def choose_move(
    outgoing: SongProfile,
    incoming: SongProfile,
    *,
    bpm_outgoing: float,
    bpm_incoming: float,
    tempo_ratio: float,
    seed: int | None = None,
    recent_moves: list[str] | None = None,
) -> TransitionType:
    """Pick one allowed move. The seed keeps a pair stable and lets a set vary."""
    allowed = allowed_moves(
        outgoing,
        incoming,
        bpm_outgoing=bpm_outgoing,
        bpm_incoming=bpm_incoming,
        tempo_ratio=tempo_ratio,
    )
    if recent_moves and len(recent_moves) >= 2 and recent_moves[-1] == recent_moves[-2]:
        banned = recent_moves[-1]
        varied = [move for move in allowed if move.value != banned]
        if varied:
            allowed = varied
    choice_seed = settings.move_choice_seed if seed is None else seed
    token = f"{choice_seed}:{outgoing.song_id}:{incoming.song_id}"
    picker = random.Random(token)
    chosen = allowed[picker.randrange(len(allowed))]
    logger.info(
        "move choice %s allowed %s",
        chosen.value,
        ",".join(item.value for item in allowed),
    )
    return chosen


def plan_between(
    outgoing: SongProfile,
    incoming: SongProfile,
    a_exit: float,
    b_entry: float,
    *,
    seed: int | None = None,
) -> MixPlan:
    """Plan the move between two songs that have already been chosen."""
    out_bpm = _bpm_at(outgoing, a_exit)
    in_bpm, strategy = _aligned_incoming(out_bpm, _bpm_at(incoming, b_entry))
    ratio = in_bpm / out_bpm if out_bpm else 1.0
    draft = MixPlan(
        from_song=outgoing.song_id,
        to_song=incoming.song_id,
        mix_out_time=a_exit,
        mix_in_time=b_entry,
        duration_bars=0,
        tempo_strategy=strategy,
        transition_type=TransitionType.long_crossfade,
        a_exit=a_exit,
        b_entry=b_entry,
        tempo_ratio=ratio,
    )
    return apply_move(
        draft,
        outgoing,
        incoming,
        bpm_outgoing=out_bpm,
        bpm_incoming=in_bpm,
        seed=seed,
    )


def apply_move(
    plan: MixPlan,
    outgoing: SongProfile,
    incoming: SongProfile,
    *,
    bpm_outgoing: float,
    bpm_incoming: float,
    seed: int | None = None,
    recent_moves: list[str] | None = None,
) -> MixPlan:
    """Fill the move, the meeting tempo, and both stretch percentages."""
    ratio = 1.0 if plan.tempo_ratio is None else float(plan.tempo_ratio)
    kind = choose_move(
        outgoing,
        incoming,
        bpm_outgoing=bpm_outgoing,
        bpm_incoming=bpm_incoming,
        tempo_ratio=ratio,
        seed=seed,
        recent_moves=recent_moves,
    )
    target, stretch_a, stretch_b, meeting_ok = meeting_point(bpm_outgoing, bpm_incoming)
    beatmatch = kind in {
        TransitionType.lowcut_layer_bass_swap,
        TransitionType.filter_sweep_bass_kill_drop,
        TransitionType.buildup_drop,
    }
    if beatmatch and not meeting_ok:
        kind = TransitionType.echo_cut_drop
        beatmatch = False
    if not beatmatch:
        target, stretch_a, stretch_b = None, 0.0, 0.0
    seconds, bars = output_seconds(kind, bpm_outgoing or bpm_incoming or 120.0)
    rate_a = 1.0 + stretch_a
    rate_b = 1.0 + stretch_b
    a_exit = float(plan.a_exit if plan.a_exit is not None else plan.mix_out_time)
    b_entry = float(plan.b_entry if plan.b_entry is not None else plan.mix_in_time)
    a_exit = _snap_bar(outgoing, a_exit)
    b_entry = _snap_bar(incoming, b_entry)
    source_a = seconds * rate_a
    source_b = seconds * rate_b
    a_start = max(0.0, a_exit - source_a)
    if a_exit - a_start + 1e-6 < source_a:
        source_a = a_exit - a_start
        seconds = source_a / rate_a if rate_a else source_a
        source_b = seconds * rate_b
    logger.info(
        "meeting %s stretch A %+.1f%% B %+.1f%% beatmatch %s",
        "none" if target is None else f"{target:.2f}",
        stretch_a * 100.0,
        stretch_b * 100.0,
        beatmatch,
    )
    glide = 0
    if beatmatch and abs(stretch_b) > settings.glide_skip_ratio:
        glide = settings.glide_bars
    return plan.model_copy(
        update={
            "mix_out_time": a_exit,
            "mix_in_time": b_entry,
            "a_exit": a_exit,
            "b_entry": b_entry,
            "a_overlap_start": a_start,
            "b_overlap_end": b_entry + source_b,
            "overlap_bars": bars,
            "duration_bars": bars,
            "transition_type": kind,
            "beatmatch_ok": beatmatch,
            "stretch_outgoing": stretch_a,
            "stretch_incoming": stretch_b,
            "meeting_bpm": target,
            "glide_bars": glide,
        }
    )


def output_seconds(kind: TransitionType, bpm: float) -> tuple[float, int]:
    """How long one move should last, and the bar count that length is."""
    bar = 240.0 / bpm if bpm and bpm > 0 else 2.0
    if kind == TransitionType.lowcut_layer_bass_swap:
        seconds = _seconds_for_bars(
            bar,
            settings.move_lowcut_seconds,
            settings.move_lowcut_min_bars,
            settings.move_lowcut_max_bars,
            settings.move_lowcut_min_seconds,
            settings.move_lowcut_max_seconds,
        )
    elif kind == TransitionType.filter_sweep_bass_kill_drop:
        seconds = _clamp(
            settings.move_drop_seconds,
            settings.move_drop_min_seconds,
            settings.move_drop_max_seconds,
        )
        seconds += bar
    elif kind == TransitionType.echo_cut_drop:
        seconds = settings.move_echo_seconds + settings.move_echo_tail_seconds + 0.5 * bar
    elif kind == TransitionType.buildup_drop:
        bars = int(
            np.clip(
                settings.move_build_bars,
                settings.move_build_min_bars,
                settings.move_build_max_bars,
            )
        )
        seconds = bars * bar
    else:
        seconds = _clamp(
            settings.move_crossfade_seconds,
            settings.move_crossfade_min_seconds,
            settings.move_crossfade_max_seconds,
        )
    seconds = float(min(max(seconds, settings.move_min_seconds), settings.move_max_seconds))
    return seconds, max(1, int(round(seconds / bar)))


def _seconds_for_bars(
    bar: float,
    target: float,
    min_bars: int,
    max_bars: int,
    min_seconds: float,
    max_seconds: float,
) -> float:
    """The bar count inside the window whose length is closest to ``target``."""
    best = float(np.clip(target, min_seconds, max_seconds))
    for bars in range(min_bars, max_bars + 1):
        seconds = bars * bar
        if seconds < min_seconds - 1e-6 or seconds > max_seconds + 1e-6:
            continue
        if abs(seconds - target) < abs(best - target):
            best = seconds
    return best


def _clamp(value: float, low: float, high: float) -> float:
    """Hold ``value`` inside ``low`` and ``high``."""
    return float(min(max(value, low), high))


def _aligned_incoming(outgoing_bpm: float, incoming_bpm: float) -> tuple[float, TempoStrategy]:
    """Incoming tempo after the half-time or double-time choice closest to the outgoing one."""
    best_bpm = incoming_bpm
    best_strategy = TempoStrategy.match
    best_distance = abs((incoming_bpm / outgoing_bpm) - 1.0) if outgoing_bpm else 0.0
    for factor, strategy in (
        (0.5, TempoStrategy.half_time),
        (2.0, TempoStrategy.double_time),
    ):
        aligned = incoming_bpm * factor
        distance = abs((aligned / outgoing_bpm) - 1.0) if outgoing_bpm else 0.0
        if distance < best_distance:
            best_bpm, best_strategy, best_distance = aligned, strategy, distance
    return best_bpm, best_strategy


def _bpm_at(profile: SongProfile, time: float) -> float:
    """Local tempo at ``time``, then the grid tempo, then 120."""
    for segment in profile.local_tempo_map:
        if segment.start - 1e-3 <= time <= segment.end + 1e-3:
            return float(segment.local_bpm)
    if profile.grid_bpm:
        return float(profile.grid_bpm)
    if profile.bpm:
        return float(profile.bpm)
    return 120.0


def _has_grid(profile: SongProfile) -> bool:
    """True when a join can land on a bar. A stale flag does not hide real downbeats."""
    bpm = profile.grid_bpm or profile.bpm
    if not bpm or bpm <= 0:
        return False
    if profile.grid_reliable_regions or profile.downbeat_times or profile.beat_times:
        return True
    return bool(profile.has_usable_grid)


def _key_clash(outgoing: SongProfile, incoming: SongProfile) -> bool:
    """True when both keys are confident and the Camelot distance is past the cap."""
    if outgoing.key_confidence is None or incoming.key_confidence is None:
        return False
    if outgoing.key_confidence < settings.move_key_confidence:
        return False
    if incoming.key_confidence < settings.move_key_confidence:
        return False
    if not outgoing.camelot_code or not incoming.camelot_code:
        return False
    steps = _camelot_steps(outgoing.camelot_code, incoming.camelot_code)
    return steps > settings.move_key_clash_steps


def _camelot_steps(code_a: str, code_b: str) -> int:
    """Wheel steps. A relative major or minor is one step, not a clash."""
    number_a, letter_a = _parse_code(code_a)
    number_b, letter_b = _parse_code(code_b)
    steps = abs(number_a - number_b)
    steps = min(steps, 12 - steps)
    if letter_a == letter_b:
        return steps
    if steps == 0:
        return 1
    return steps + 1


def _parse_code(code: str) -> tuple[int, str]:
    """Split ``8A`` into a number and a letter."""
    text = code.strip().upper()
    return int(text[:-1]), text[-1]


def _energy_rise(outgoing: SongProfile, incoming: SongProfile) -> bool:
    """True when the incoming song sits clearly above the outgoing song."""
    return _mean_energy(incoming) - _mean_energy(outgoing) >= settings.move_energy_rise


def _mean_energy(profile: SongProfile) -> float:
    """Mean of the energy curve, or a neutral 0.5 when it is missing."""
    if not profile.energy_curve:
        return 0.5
    return float(np.mean(profile.energy_curve))


def _cross_genre_hook(outgoing: SongProfile, incoming: SongProfile) -> bool:
    """True when the genres differ and B's entry section is a hook or a drop."""
    genre_a = outgoing.tags.get("genre", "").strip().lower()
    genre_b = incoming.tags.get("genre", "").strip().lower()
    if not genre_a or not genre_b or genre_a == genre_b:
        return False
    labels = " ".join(section.label.lower() for section in incoming.sections)
    return any(name in labels for name in ("drop", "chorus", "hook"))


def _similar_vibe(outgoing: SongProfile, incoming: SongProfile) -> bool:
    """True when the embeddings point the same way."""
    return _cosine(outgoing.embedding, incoming.embedding) >= settings.move_vibe_similar


def _cosine(left: list[float] | None, right: list[float] | None) -> float:
    """Cosine of two embeddings. Missing vectors score 0."""
    if not left or not right:
        return 0.0
    first = np.asarray(left, dtype=np.float64)
    second = np.asarray(right, dtype=np.float64)
    denom = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denom < 1e-12 or first.size != second.size:
        return 0.0
    return float(np.dot(first, second) / denom)


def _snap_bar(profile: SongProfile, time: float) -> float:
    """The nearest downbeat when it sits inside one bar of ``time``."""
    marks = list(profile.downbeat_times or profile.beat_times)
    if not marks:
        return time
    nearest = min(marks, key=lambda mark: abs(mark - time))
    bpm = profile.grid_bpm or profile.bpm or 120.0
    bar = 240.0 / float(bpm)
    if abs(nearest - time) <= bar + 1e-6:
        return float(nearest)
    return time


def _whole_bars(
    bpm: float,
    min_bars: int,
    max_bars: int,
    min_seconds: float,
    max_seconds: float,
    *,
    prefer_bars: int | None = None,
    prefer_seconds: float | None = None,
) -> float:
    """A whole-bar length inside the move's window, and inside 3 to 15 seconds."""
    bar = 240.0 / bpm if bpm > 0 else 2.0
    low = max(3.0, min_seconds)
    high = min(15.0, max_seconds)
    choices = [
        (bars, bars * bar)
        for bars in range(min_bars, max_bars + 1)
        if low - 1e-6 <= bars * bar <= high + 1e-6
    ]
    if not choices:
        choices = [
            (bars, bars * bar)
            for bars in range(1, 32)
            if 3.0 - 1e-6 <= bars * bar <= 15.0 + 1e-6
        ]
    if not choices:
        return min(15.0, max(3.0, bar))
    if prefer_bars is not None:
        return min(choices, key=lambda item: (abs(item[0] - prefer_bars), item[0]))[1]
    target = 4.5 if prefer_seconds is None else prefer_seconds
    return min(choices, key=lambda item: (abs(item[1] - target), item[0]))[1]


def _mood_mismatch(
    outgoing: SongProfile,
    incoming: SongProfile,
    pool: list[SongProfile],
) -> bool:
    """True when the energy jump is large or the vibe is in the lowest third."""
    if (
        outgoing.energy_curve
        and incoming.energy_curve
        and abs(_mean_energy(incoming) - _mean_energy(outgoing)) >= settings.join_energy_step
    ):
        return True
    return _relative_vibe(outgoing, incoming, pool) <= (1.0 / 3.0) + 1e-9


def _relative_vibe(
    current: SongProfile,
    candidate: SongProfile,
    pool: list[SongProfile],
) -> float:
    """Cosine similarity stretched across the other candidates. One candidate scores 1."""
    raw = {
        song.song_id: _cosine(current.embedding, song.embedding)
        for song in pool
        if song.song_id != current.song_id and song.embedding and current.embedding
    }
    if candidate.song_id not in raw:
        return 0.5
    values = list(raw.values())
    low, high = min(values), max(values)
    if high - low < 1e-6:
        return 1.0
    return (raw[candidate.song_id] - low) / (high - low)


def _unique(moves: list[TransitionType]) -> list[TransitionType]:
    """Drop repeats and keep the first time each move appeared."""
    seen: list[TransitionType] = []
    for move in moves:
        if move not in seen:
            seen.append(move)
    return seen
