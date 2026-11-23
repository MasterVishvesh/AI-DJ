"""Simple mode starts each song at the file and uses only two joins."""

from __future__ import annotations

import numpy as np

from aidj.analyzer.stems import vocals_active_between
from aidj.config import settings
from aidj.decision.simple import (
    BLEND,
    FALLBACK,
    choose_exit,
    offset_seconds,
    plan_join,
    snapped_start,
)
from aidj.engine.mixer import ducked_blend
from aidj.schemas import Section, SongProfile, TimeSpan
from aidj.session.planner import SetPlanner


def _song(index: int, *, bpm: float = 120.0, quality: float = 0.9) -> SongProfile:
    """A long song with a trustworthy grid and a vocal that rests after 120 s."""
    activity = [0.9] * 140 + [0.0] * 360
    return SongProfile(
        song_id=f"simple-{index}",
        file_path=f"simple-{index}.wav",
        file_hash=f"simple-hash-{index}",
        duration=250.0,
        bpm=bpm,
        grid_bpm=bpm,
        beat_quality=quality,
        has_usable_grid=quality >= 0.8,
        downbeat_times=[step * (240.0 / bpm) for step in range(120)],
        phrase_boundaries=[step * (8.0 * 240.0 / bpm) for step in range(16)],
        grid_reliable_regions=[TimeSpan(start=0.0, end=250.0, local_bpm=bpm)],
        vocal_activity=activity,
        sections=[Section(label="chorus", start=40.0, end=70.0)],
        embedding=[1.0 if slot == index else 0.0 for slot in range(8)],
        status="ready_fast",
    )


def test_every_new_song_starts_at_the_file_and_the_join_is_one_of_two() -> None:
    """Simple mode does not enter mid-song, and it does not use a drop or an echo."""
    planner = SetPlanner([_song(index) for index in range(4)], seed=2)
    plays = [planner.next_play() for _ in range(4)]
    assert plays[0] is not None and plays[0].window_start == 0.0
    for play in plays[1:]:
        assert play is not None
        assert play.simple
        assert play.window_start == 0.0
        assert play.entry_point == 0.0
        assert play.move in {BLEND, FALLBACK}
        assert play.planned_end > 110.0
        assert play.planned_end <= 200.0


def test_a_stem_vocal_blend_waits_for_a_quiet_bar() -> None:
    """The blend does not start while the lead vocal is still singing."""
    song = _song(0)
    exit_time, reason, fade = choose_exit(song, 0.0)
    bar = 2.0
    assert exit_time >= settings.simple_search_start
    assert exit_time <= 200.0
    assert not vocals_active_between(song, exit_time - bar, exit_time)
    assert fade is False
    assert "vocal gap" in reason


def test_a_song_with_no_quiet_bar_stops_at_the_cap_and_fades() -> None:
    """The search does not run past the maximum play length."""
    song = _song(0).model_copy(update={"vocal_activity": [0.9] * 800, "duration": 400.0})
    exit_time, reason, fade = choose_exit(song, 0.0)
    assert exit_time <= 200.0
    assert fade is True
    assert "max play" in reason


def test_a_close_tempo_blends_even_when_the_grid_is_weak() -> None:
    """A small tempo gap overlaps and lines the beats up. A wide gap does not speed either song."""
    outgoing = _song(0)
    weak = _song(1, quality=0.2).model_copy(update={"has_usable_grid": False})
    joined = plan_join(outgoing, weak, 130.0, fade_vocals=False, exit_reason="vocal gap")
    assert joined.blend == "blend"
    assert joined.move == BLEND
    assert joined.bars == 8
    fast = _song(2, bpm=160.0)
    wide = plan_join(outgoing, fast, 130.0, fade_vocals=False, exit_reason="vocal gap")
    assert wide.blend == "fallback"
    assert wide.stretch_incoming == 0.0


def test_a_strong_pair_uses_the_four_bar_blend_and_keeps_the_outgoing_tempo() -> None:
    """Both songs keep a locked blend, and the song already playing is not sped up."""
    joined = plan_join(
        _song(0, bpm=120.0),
        _song(1, bpm=124.0),
        130.0,
        fade_vocals=False,
        exit_reason="vocal gap",
    )
    assert joined.blend == "blend"
    assert joined.move == BLEND
    assert joined.bars == 8
    assert joined.stretch_outgoing == 0.0
    assert joined.stretch_incoming != 0.0


def test_a_blend_overlaps_without_a_filter() -> None:
    """The overlap is a plain fade. The outgoing song is not filtered away."""
    rate = 44100
    count = rate
    times = np.arange(count) / rate
    outgoing = np.sin(2.0 * np.pi * 80.0 * times).astype(np.float32)
    incoming = np.sin(2.0 * np.pi * 2000.0 * times).astype(np.float32)
    mixed = np.asarray(ducked_blend(outgoing, incoming, rate)).reshape(-1)
    start = mixed[: count // 10]
    middle = mixed[count // 3 : 2 * count // 3]
    assert float(np.sqrt(np.mean(start**2))) > 0.4
    assert float(np.sqrt(np.mean(middle**2))) > 0.2


def test_a_start_offset_snaps_forward_to_the_downbeat() -> None:
    """Five seconds of talk lands on the next downbeat, and the queue can name it."""
    song = _song(0)
    assert snapped_start(song, 5.0) == 6.0
    assert offset_seconds(song, [("simple-0", 5.0)]) == 5.0
    joined = plan_join(
        _song(1),
        song,
        130.0,
        fade_vocals=False,
        exit_reason="vocal gap",
        rows=[("simple-0", 5.0)],
    )
    assert joined.entry == 6.0
