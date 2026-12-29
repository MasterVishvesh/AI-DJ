"""Step 8: the next song is chosen one transition at a time."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from aidj.decision.learned_v1 import LearnedV1
from aidj.decision.rules_v0 import RulesV0, chain_next
from aidj.engine.offline_render import render_sequence
from aidj.schemas import SongProfile, TempoStrategy, TimeSpan, TransitionType


def _song(
    song_id: str,
    bpm: float,
    code: str,
    embedding: list[float],
    *,
    energy: float = 0.5,
    vocals: float = 0.0,
    duration: float = 48.0,
) -> SongProfile:
    """A short profile with a usable grid, so the chooser can lock the beats."""
    frames = int(duration / 0.5)
    return SongProfile(
        song_id=song_id,
        file_path=f"{song_id}.wav",
        file_hash=song_id,
        duration=duration,
        grid_bpm=bpm,
        bpm=bpm,
        has_usable_grid=True,
        grid_reliable_regions=[TimeSpan(start=0.0, end=duration, local_bpm=bpm)],
        camelot_code=code,
        key_confidence=0.8,
        embedding=embedding,
        energy_curve=[energy],
        vocal_activity=[vocals] * frames,
        status="ready_fast",
    )


def test_picks_the_closest_song_and_reports_the_score() -> None:
    """Among three songs, the closest tempo, key, and vibe wins."""
    current = _song("now", 120.0, "8A", [1.0, 0.0])
    close = _song("close", 122.0, "8A", [0.95, 0.05], energy=0.55)
    far = _song("far", 160.0, "1B", [0.0, 1.0], energy=0.2)
    other = _song("other", 140.0, "4A", [0.2, 0.8], energy=0.9)
    plan = RulesV0().choose_next(current, 0.0, [far, other, close], {})
    assert plan.to_song == "close"
    assert plan.score_breakdown["total"] > 0.0
    assert set(plan.score_breakdown) >= {"tempo", "key", "vibe", "energy", "total"}
    assert plan.stems_pending is True


def test_tempo_score_falls_to_zero_at_sixteen_percent() -> None:
    """A tempo gap of 16 percent scores 0. A closer tempo stays above 0."""
    from aidj.decision.rules_v0 import _tempo

    current = _song("now", 100.0, "8A", [1.0, 0.0])
    close = _song("close", 108.0, "8A", [1.0, 0.0])
    far = _song("far", 116.0, "8A", [1.0, 0.0])
    close_score, _ratio, _strategy = _tempo(current, close)
    far_score, _ratio, _strategy = _tempo(current, far)
    assert abs(close_score - 0.5) < 1e-9
    assert far_score < 1e-9


def test_half_time_is_a_plan_not_a_rejection() -> None:
    """95 against 190 lands on half-time. The song is still mixed."""
    current = _song("slow", 95.0, "8A", [1.0, 0.0])
    fast = _song("fast", 190.0, "8A", [1.0, 0.0])
    plan = RulesV0().choose_next(current, 0.0, [fast], {})
    assert plan.tempo_strategy in {TempoStrategy.half_time, TempoStrategy.double_time}
    assert plan.tempo_ratio is not None
    assert abs(plan.tempo_ratio - 1.0) < 1e-6


def test_overlapping_vocals_delay_the_incoming_voice() -> None:
    """When both songs are singing at the join, B's vocals wait or the stems swap."""
    current = _song("a", 120.0, "8A", [1.0, 0.0], vocals=1.0)
    incoming = _song("b", 120.0, "8A", [1.0, 0.0], vocals=1.0)
    plan = RulesV0().choose_next(current, 0.0, [incoming], {})
    delayed = plan.incoming_vocal_fraction > 0.0
    swapped = plan.transition_type == TransitionType.stem_swap
    assert delayed or swapped


def test_five_songs_render_a_wav(tmp_path: Path) -> None:
    """A chain of five short songs writes a wav. The order is chosen as it goes."""
    songs = [
        _song(f"song-{index}", 120.0, "8A", [1.0, 0.0], duration=24.0) for index in range(5)
    ]
    order, plans = chain_next(RulesV0(), songs)
    sr = 8000
    tone = np.sin(2 * np.pi * 220 * np.arange(sr * 24) / sr).astype(np.float32)
    audio = [(song, tone) for song in order]
    destination = tmp_path / "mix.wav"
    mixed = render_sequence(audio, plans, sr, destination)
    assert destination.is_file()
    assert mixed.shape[-1] > sr
    assert len(plans) == 4


def test_a_near_duplicate_is_not_played_next() -> None:
    """An alias of the song that is playing is left for a different song."""
    current = _song("canonical", 120.0, "8A", [1.0, 0.0])
    current = current.model_copy(update={"duplicate_group": "canonical"})
    alias = _song("alias", 120.0, "8A", [1.0, 0.0]).model_copy(
        update={"duplicate_group": "canonical", "alias_of": "canonical"}
    )
    other = _song("other", 128.0, "9A", [0.2, 0.8])
    plan = RulesV0().choose_next(current, 0.0, [alias, other], {})
    assert plan.to_song == "other"


def test_learned_v1_is_not_trained() -> None:
    """The learned chooser stays a stub until ratings exist."""
    current = _song("now", 120.0, "8A", [1.0, 0.0])
    try:
        LearnedV1().choose_next(current, 0.0, [current], {})
    except NotImplementedError:
        return
    raise AssertionError("learned_v1 should not choose yet")
