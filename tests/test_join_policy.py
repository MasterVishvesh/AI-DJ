"""Join length follows the policy. A hard mood step does not get a long blend."""

from __future__ import annotations

from aidj.decision.moves import (
    LONG_BLENDS,
    SHORT_MOVES,
    fixed_join_seconds,
    join_seconds,
    mood_gate,
    shape_join,
)
from aidj.engine.time_map import curve_for_stretches
from aidj.schemas import SongProfile, TimeSpan
from aidj.session.planner import SetPlanner

_BEATMATCHED = {
    "lowcut_layer_bass_swap",
    "filter_sweep_bass_kill_drop",
    "buildup_drop",
}


def test_every_move_stays_inside_its_length() -> None:
    """Both policies keep a join inside 3 to 15 seconds, on whole bars when required."""
    for bpm in (90.0, 100.0, 120.0, 128.0, 140.0):
        bar = 240.0 / bpm
        fixed = fixed_join_seconds(bpm)
        assert 10.0 - 1e-6 <= fixed <= 15.0 + 1e-6
        assert _whole_bars(fixed, bar)
        for move in (
            "lowcut_layer_bass_swap",
            "filter_sweep_bass_kill_drop",
            "echo_cut_drop",
            "buildup_drop",
            "long_crossfade",
        ):
            length = join_seconds("by_move", move, bpm)
            low, high = _limits(move, bar)
            assert low - 1e-6 <= length <= high + 1e-6
            if move in _BEATMATCHED:
                assert _whole_bars(length, bar)
            same = join_seconds("fixed_10_15", move, bpm)
            assert same == fixed


def test_a_planned_set_respects_both_policies() -> None:
    """The songs the planner actually joins stay inside the policy that planned them."""
    songs = [_song(index) for index in range(5)]
    for policy in ("fixed_10_15", "by_move"):
        planner = SetPlanner(songs, seed=3, simple_mode=False)
        planner.set_join_policy(policy)
        plays = [planner.next_play() for _ in range(5)]
        assert all(play is not None for play in plays)
        for play in plays[1:]:
            assert play is not None
            bar = 2.0
            low, high = (10.0, 15.0) if policy == "fixed_10_15" else _limits(play.move, bar)
            assert low - 1e-6 <= play.transition_seconds <= high + 1e-6
            if policy == "fixed_10_15" or play.move in _BEATMATCHED:
                assert _whole_bars(play.transition_seconds, bar)


def test_a_policy_change_waits_for_the_next_plan() -> None:
    """The join already planned keeps its length. The one planned after uses the new policy."""
    planner = SetPlanner([_song(index) for index in range(4)], seed=2, simple_mode=False)
    assert planner.next_play() is not None
    planned = planner.next_play()
    assert planned is not None
    kept = planned.transition_seconds
    planner.set_join_policy("by_move")
    assert planned.transition_seconds == kept
    following = planner.next_play()
    assert following is not None
    low, high = _limits(following.move, 2.0)
    assert low - 1e-6 <= following.transition_seconds <= high + 1e-6


def test_a_large_energy_step_uses_a_short_move() -> None:
    """A hard song into a soft song does not get a long blend."""
    hard = _song(0, energy=0.95)
    soft = _song(1, energy=0.15).model_copy(update={"embedding": list(hard.embedding)})
    gated = mood_gate(
        "long_crossfade",
        hard,
        soft,
        [hard, soft],
        bpm_outgoing=120.0,
        bpm_incoming=120.0,
        tempo_ratio=1.0,
    )
    assert gated in SHORT_MOVES
    planner = SetPlanner([hard, soft], seed=1, simple_mode=False)
    planner.set_join_policy("by_move")
    assert planner.next_play() is not None
    second = planner.next_play()
    assert second is not None
    assert second.move in SHORT_MOVES
    assert 3.0 - 1e-6 <= second.transition_seconds <= 6.0 + 1e-6


def test_a_weak_vibe_uses_a_short_move_and_a_close_mood_does_not() -> None:
    """The lowest third of the candidates is shortened. A close pair keeps its blend."""
    current = _song(0, energy=0.5, embedding=[1.0, 0.0, 0.0])
    low = _song(1, energy=0.5, embedding=[0.0, 1.0, 0.0])
    high = _song(2, energy=0.5, embedding=[0.9, 0.1, 0.0])
    pool = [current, low, high]
    for blend in LONG_BLENDS:
        assert _gate(blend, current, low, pool) in SHORT_MOVES
    assert _gate("long_crossfade", current, high, pool) == "long_crossfade"
    close = _song(3, energy=0.55, embedding=[1.0, 0.0, 0.0])
    assert _gate("lowcut_layer_bass_swap", current, close, [current, close]) == (
        "lowcut_layer_bass_swap"
    )


def test_a_long_crossfade_without_a_lock_becomes_a_drop() -> None:
    """by_move does not fade two songs that are more than 3 percent apart."""
    outgoing = _song(0)
    incoming = _song(1).model_copy(update={"bpm": 140.0, "grid_bpm": 140.0})
    shaped = shape_join(
        "long_crossfade",
        outgoing,
        incoming,
        policy="by_move",
        tempo_mode="a_master",
        bpm_outgoing=120.0,
        bpm_incoming=140.0,
        outgoing_end=80.0,
        incoming_start=4.0,
    )
    assert shaped.move != "long_crossfade"
    assert shaped.move in SHORT_MOVES
    assert shaped.stretch_outgoing == 0.0
    assert shaped.stretch_incoming == 0.0
    assert shaped.locked is False


def test_unknown_vocals_never_blend_for_more_than_four_seconds() -> None:
    """No stem vocals means a short blend with a low-pass, or a drop."""
    outgoing = _song(0).model_copy(update={"vocal_activity": [], "stem_paths": {}})
    incoming = _song(1).model_copy(update={"vocal_activity": [], "stem_paths": {}})
    shaped = shape_join(
        "lowcut_layer_bass_swap",
        outgoing,
        incoming,
        policy="by_move",
        tempo_mode="a_master",
        bpm_outgoing=120.0,
        bpm_incoming=120.0,
        outgoing_end=80.0,
        incoming_start=4.0,
    )
    assert shaped.seconds <= 4.0 + 1e-6
    assert shaped.lowpass is True
    assert shaped.vocals == "unknown"


def test_a_master_keeps_the_outgoing_tempo_flat() -> None:
    """The outgoing song is not glided. A 4 percent gap is taken by the incoming song."""
    outgoing = _song(0)
    incoming = _song(1).model_copy(update={"bpm": 125.0, "grid_bpm": 125.0})
    shaped = shape_join(
        "lowcut_layer_bass_swap",
        outgoing,
        incoming,
        policy="by_move",
        tempo_mode="a_master",
        bpm_outgoing=120.0,
        bpm_incoming=125.0,
        outgoing_end=80.0,
        incoming_start=4.0,
    )
    assert shaped.stretch_outgoing == 0.0
    assert shaped.stretch_incoming < 0.0
    assert abs(shaped.stretch_incoming) <= 0.08
    curve = curve_for_stretches(80.0, 120.0, 0.04, shaped.stretch_outgoing, 4.0, 8.0)
    assert curve.exit_ratio == 1.0
    assert abs(curve.rate_at_output(curve.segments[-1].output_end) - 1.0) < 1e-6


def _gate(move: str, outgoing: SongProfile, incoming: SongProfile, pool: list[SongProfile]) -> str:
    """The mood gate at a shared tempo."""
    return mood_gate(
        move,
        outgoing,
        incoming,
        pool,
        bpm_outgoing=120.0,
        bpm_incoming=120.0,
        tempo_ratio=1.0,
    )


def _limits(move: str, bar: float) -> tuple[float, float]:
    """The seconds allowed for ``move``. A bar range that cannot fit stays inside 3 to 15."""
    if move == "echo_cut_drop":
        return 3.0, 5.0
    if move == "filter_sweep_bass_kill_drop":
        return 3.0, 6.0
    if move == "long_crossfade":
        return 8.0, 8.0
    if move == "lowcut_layer_bass_swap":
        fitted = [bars * bar for bars in range(4, 7) if 3.0 - 1e-6 <= bars * bar <= 15.0 + 1e-6]
        if fitted:
            return min(fitted), max(fitted)
        return 3.0, 15.0
    if move == "buildup_drop":
        fitted = [bars * bar for bars in range(1, 9) if 3.0 - 1e-6 <= bars * bar <= 15.0 + 1e-6]
        if fitted:
            return min(fitted), max(fitted)
        return 3.0, 15.0
    return 3.0, 15.0


def _whole_bars(length: float, bar: float) -> bool:
    """True when ``length`` is a whole number of bars."""
    bars = length / bar
    return abs(bars - round(bars)) < 1e-4


def _song(
    index: int,
    *,
    energy: float = 0.4,
    embedding: list[float] | None = None,
) -> SongProfile:
    """A 120 BPM song whose takeover is the downbeat at the start."""
    if embedding is None:
        vector = [1.0 if slot == index else 0.0 for slot in range(8)]
    else:
        vector = embedding
    return SongProfile(
        song_id=f"policy-{index}",
        file_path=f"policy-{index}.wav",
        file_hash=f"policy-hash-{index}",
        duration=180.0,
        bpm=120.0,
        grid_bpm=120.0,
        downbeat_times=[step * 2.0 for step in range(80)],
        phrase_boundaries=[step * 16.0 for step in range(10)],
        grid_reliable_regions=[TimeSpan(start=0.0, end=160.0, local_bpm=120.0)],
        embedding=vector,
        camelot_code=f"{(index % 12) + 1}A",
        key_confidence=0.9,
        energy_curve=[energy] * 12,
        vocal_activity=[0.0] * 40,
        stem_paths={"vocals": "vocals.flac"},
        status="ready_fast",
    )
