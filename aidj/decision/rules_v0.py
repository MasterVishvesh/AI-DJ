"""Rule-based choice of the next song. Every score is soft.

Fitting, when it arrives, uses the training songs only. Hold-out songs stay
out of that fit. Playback may still pick them.
"""

from __future__ import annotations

import logging

import numpy as np

from aidj.config import settings
from aidj.decision.interface import DecisionEngine
from aidj.decision.moves import apply_move
from aidj.schemas import (
    MixPlan,
    SongProfile,
    TempoStrategy,
    TransitionType,
)

logger = logging.getLogger(__name__)

_KEY_FLOOR = 0.25
_VOCAL_HOP = 0.5
_VOCAL_THRESHOLD = 0.2
_GRID_PENALTY = 0.85


def profiles_for_fitting(profiles: list[SongProfile]) -> list[SongProfile]:
    """Return the songs a rule may be tuned on.

    A song with ``holdout`` set is left out. A final check may use the full list.
    """
    return [profile for profile in profiles if not profile.holdout]


class RulesV0:
    """Score every ready candidate and return a plan for the best one."""

    def choose_next(
        self,
        current: SongProfile,
        position: float,
        candidates: list[SongProfile],
        context: dict[str, object],
    ) -> MixPlan:
        """Choose one next song. A poor match is mixed gently, not dropped."""
        ready = [song for song in candidates if _ready(song) and not _same_recording(current, song)]
        present = {song.song_id for song in ready}
        ready = [song for song in ready if not song.alias_of or song.alias_of not in present]
        if not ready:
            raise ValueError(f"no ready song after {current.song_id}")
        ranked = [(_score(current, song, ready), song) for song in ready]
        ranked.sort(key=lambda item: (-item[0]["total"], item[1].song_id))
        breakdown, chosen = ranked[0]
        plan = _plan(current, chosen, position, breakdown)
        logger.info(
            "next %s score %.3f tempo %.2f via %s",
            chosen.song_id,
            breakdown["total"],
            breakdown["tempo"],
            plan.transition_type.value,
        )
        return plan


def chain_next(
    engine: DecisionEngine,
    profiles: list[SongProfile],
) -> tuple[list[SongProfile], list[MixPlan]]:
    """Walk a pool one song at a time. The order is chosen, not supplied."""
    if len(profiles) < 2:
        raise ValueError("a chain needs at least two songs")
    order = [profiles[0]]
    pool = list(profiles[1:])
    plans: list[MixPlan] = []
    while pool:
        if not any(not _same_recording(order[-1], song) for song in pool):
            break
        plan = engine.choose_next(order[-1], 0.0, pool, {})
        chosen = next(song for song in pool if song.song_id == plan.to_song)
        plans.append(plan)
        order.append(chosen)
        pool = [song for song in pool if song.song_id != chosen.song_id]
    return order, plans


def _score(
    current: SongProfile,
    candidate: SongProfile,
    pool: list[SongProfile],
) -> dict[str, float]:
    """Soft scores for one pair. Missing key confidence drops that term."""
    tempo, _ratio, _strategy = _tempo(current, candidate)
    key = _key(current, candidate)
    vibe = _vibe(current, candidate, pool)
    energy = _energy(current, candidate)
    weights = {
        "tempo": settings.weight_tempo,
        "vibe": settings.weight_vibe,
        "energy": settings.weight_energy,
    }
    parts = {"tempo": tempo, "vibe": vibe, "energy": energy}
    if key is None:
        parts["key"] = 0.0
    else:
        parts["key"] = key
        weights["key"] = settings.weight_key
    scale = sum(weights[name] for name in parts if name != "key" or key is not None)
    if key is None:
        scale = sum(weights.values())
    total = sum(parts[name] * weights.get(name, 0.0) for name in parts) / scale
    if not _beatmatchable(candidate):
        total *= _GRID_PENALTY
    parts["total"] = float(total)
    parts["grid"] = 1.0 if _beatmatchable(candidate) and _beatmatchable(current) else 0.0
    return parts


def _plan(
    current: SongProfile,
    chosen: SongProfile,
    position: float,
    breakdown: dict[str, float],
    context: dict[str, object] | None = None,
) -> MixPlan:
    """Turn the winning scores into cue times and a move."""
    _tempo_score, ratio, strategy = _tempo(current, chosen)
    a_exit, _a_match = _exit_time(current, position)
    b_entry, _b_match = _entry_time(chosen)
    outgoing = _local_bpm(current, a_exit)
    incoming = _local_bpm(chosen, b_entry) * _strategy_factor(strategy)
    aligned = incoming / outgoing if outgoing else ratio
    clash = _vocals_between(current, max(0.0, a_exit - 8.0), a_exit) and _vocals_between(
        chosen, b_entry, b_entry + 8.0
    )
    pending = not current.stem_paths and not chosen.stem_paths
    raw_seed = context.get("move_seed") if context else None
    seed = raw_seed if isinstance(raw_seed, int) else None
    draft = MixPlan(
        from_song=current.song_id,
        to_song=chosen.song_id,
        mix_out_time=a_exit,
        mix_in_time=b_entry,
        duration_bars=0,
        tempo_strategy=strategy,
        transition_type=TransitionType.long_crossfade,
        automation={
            "gain_a": [(0.0, 1.0), (1.0, 0.0)],
            "gain_b": [(0.0, 0.0), (1.0, 1.0)],
        },
        a_exit=a_exit,
        b_entry=b_entry,
        tempo_ratio=aligned,
        fade_outgoing_vocals=clash and bool(current.stem_paths),
        incoming_vocal_fraction=0.5 if clash else 0.0,
        stems_pending=pending,
        score_breakdown=breakdown,
    )
    return apply_move(
        draft,
        current,
        chosen,
        bpm_outgoing=outgoing,
        bpm_incoming=incoming,
        seed=seed,
    )


def _tempo(
    current: SongProfile,
    candidate: SongProfile,
) -> tuple[float, float, TempoStrategy]:
    """Best of match, half-time, and double-time.

    The score is 1 when the tempos agree, and 0 once the closer ratio is 16% away.
    """
    outgoing = _bpm(current)
    incoming = _bpm(candidate)
    best: tuple[float, float, TempoStrategy] | None = None
    for factor, strategy in (
        (1.0, TempoStrategy.match),
        (0.5, TempoStrategy.half_time),
        (2.0, TempoStrategy.double_time),
    ):
        ratio = (incoming * factor) / outgoing
        distance = abs(ratio - 1.0)
        if best is None or distance < best[0]:
            best = (distance, ratio, strategy)
    assert best is not None
    distance, ratio, strategy = best
    return max(0.0, 1.0 - distance / 0.16), ratio, strategy


def _strategy_factor(strategy: TempoStrategy) -> float:
    """How the chosen strategy scales the incoming tempo."""
    if strategy == TempoStrategy.half_time:
        return 0.5
    if strategy == TempoStrategy.double_time:
        return 2.0
    return 1.0


def _key(current: SongProfile, candidate: SongProfile) -> float | None:
    """Camelot compatibility, or None when either key is too uncertain to use."""
    if current.key_confidence is None or candidate.key_confidence is None:
        return None
    if current.key_confidence < _KEY_FLOOR or candidate.key_confidence < _KEY_FLOOR:
        return None
    if not current.camelot_code or not candidate.camelot_code:
        return None
    return _camelot(current.camelot_code, candidate.camelot_code)


def _vibe(current: SongProfile, candidate: SongProfile, pool: list[SongProfile]) -> float:
    """Cosine similarity, stretched across this pool so a narrow band can still rank."""
    raw = {
        song.song_id: _cosine(current.embedding, song.embedding)
        for song in pool
        if song.embedding and current.embedding
    }
    if candidate.song_id not in raw:
        return 0.5
    values = list(raw.values())
    low, high = min(values), max(values)
    if high - low < 1e-6:
        return 1.0
    return (raw[candidate.song_id] - low) / (high - low)


def _energy(current: SongProfile, candidate: SongProfile) -> float:
    """Prefer a small step. A slight rise scores a little higher than a slight drop."""
    delta = _mean_energy(candidate) - _mean_energy(current)
    score = 1.0 - min(abs(delta), 1.0)
    if 0.0 < delta <= 0.2:
        score = min(1.0, score + 0.05)
    return score


def _exit_time(profile: SongProfile, position: float) -> tuple[float, bool]:
    """A late cue, after ``position``. Beatmatched only inside a usable grid."""
    duration = profile.duration if profile.duration > 0 else position + 30.0
    if _beatmatchable(profile):
        end = max(region.end for region in profile.grid_reliable_regions)
        cue = min(end, duration)
        if cue > position + 1.0:
            return cue, True
    cue = max(position + 8.0, duration * 0.75)
    return min(cue, duration), False


def _entry_time(profile: SongProfile) -> tuple[float, bool]:
    """Where the next song should be picked up."""
    if _beatmatchable(profile):
        return min(region.start for region in profile.grid_reliable_regions), True
    return 0.0, False


def _beatmatchable(profile: SongProfile) -> bool:
    """True when this song has a usable grid and at least one reliable span."""
    return bool(profile.has_usable_grid and profile.grid_reliable_regions and _bpm(profile) > 0)


def _bpm(profile: SongProfile) -> float:
    """Grid tempo, then the display tempo. A missing tempo is treated as 120."""
    if profile.grid_bpm:
        return float(profile.grid_bpm)
    if profile.bpm:
        return float(profile.bpm)
    return 120.0


def _local_bpm(profile: SongProfile, time: float) -> float:
    """The tempo at ``time`` when a local map exists, otherwise the grid tempo."""
    for segment in profile.local_tempo_map:
        if segment.start - 1e-3 <= time <= segment.end + 1e-3:
            return float(segment.local_bpm)
    return _bpm(profile)


def _same_recording(current: SongProfile, candidate: SongProfile) -> bool:
    """True when both profiles are the same file or a marked near-duplicate."""
    if candidate.song_id == current.song_id:
        return True
    group = current.duplicate_group
    return bool(group and candidate.duplicate_group == group)


def _ready(profile: SongProfile) -> bool:
    """A queued or failed song cannot be next. An analyzed song can."""
    if profile.status in {"queued", "analyzing", "failed"}:
        return False
    if profile.status in {"ready_fast", "ready_full"}:
        return True
    return bool(profile.embedding or profile.beat_times or profile.grid_bpm)


def _vocals_between(profile: SongProfile, start: float, end: float) -> bool:
    """True when stored vocal activity in the window crosses the threshold."""
    if not profile.vocal_activity or end <= start:
        return False
    first = max(0, int(start / _VOCAL_HOP))
    last = min(len(profile.vocal_activity), int(np.ceil(end / _VOCAL_HOP)))
    if last <= first:
        return False
    return max(profile.vocal_activity[first:last]) >= _VOCAL_THRESHOLD


def _mean_energy(profile: SongProfile) -> float:
    """Mean of the energy curve, or a neutral 0.5 when it is missing."""
    if not profile.energy_curve:
        return 0.5
    return float(np.mean(profile.energy_curve))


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


def _camelot(code_a: str, code_b: str) -> float:
    """The same wheel the key detector uses. Same code is 1, one step is 0.8."""
    number_a, letter_a = _parse_code(code_a)
    number_b, letter_b = _parse_code(code_b)
    steps = abs(number_a - number_b)
    steps = min(steps, 12 - steps)
    same_letter = letter_a == letter_b
    if steps == 0 and same_letter:
        return 1.0
    if steps == 0 or (steps == 1 and same_letter):
        return 0.8
    extra = steps if not same_letter else steps - 1
    return float(max(0.0, 0.8 - (0.15 * extra)))


def _parse_code(code: str) -> tuple[int, str]:
    """Split ``8A`` into a number and a letter."""
    text = code.strip().upper()
    number = int(text[:-1])
    return number, text[-1]
