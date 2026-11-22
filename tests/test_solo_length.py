"""Adaptive solo length. A short song, a long song, and a song with no cue."""

from __future__ import annotations

import random

from aidj.schemas import Play, Section, SongProfile
from aidj.session.planner import choose_solo_end, solo_distribution


def _song(duration: float, sections: list[Section], energy: list[float]) -> SongProfile:
    """A song whose only mix cues are the sections passed in."""
    return SongProfile(
        song_id="solo",
        file_path="solo.wav",
        file_hash="solo",
        duration=duration,
        bpm=120.0,
        grid_bpm=120.0,
        sections=sections,
        energy_curve=energy,
        status="ready_fast",
    )


def test_a_short_song_ends_when_the_file_ends() -> None:
    """Seventy-five seconds do not fit, so the end is the file."""
    end, reason = choose_solo_end(_song(50.0, [], [0.2] * 10), 0.0, 0.8, random.Random(1))
    assert end == 50.0
    assert reason == "short song"


def test_no_candidate_uses_the_minimum_solo() -> None:
    """Nothing musical in range falls back to 75 seconds."""
    end, reason = choose_solo_end(_song(200.0, [], [0.2] * 20), 0.0, 0.8, random.Random(1))
    assert abs(end - 75.0) < 1e-6
    assert reason == "no candidate in range"


def test_a_weak_match_takes_the_earlier_end_and_a_loud_song_goes_later() -> None:
    """The weak pair leaves at the first drop. The loud pair stays for the next one."""
    sections = [
        Section(label="drop", start=40.0, end=80.0),
        Section(label="drop", start=80.0, end=130.0),
    ]
    energy = [0.2] * 100
    energy[40] = 0.9
    song = _song(200.0, sections, energy)
    early, early_reason = choose_solo_end(song, 0.0, 0.2, random.Random(1))
    late, late_reason = choose_solo_end(song, 0.0, 0.9, random.Random(1))
    assert 75.0 <= early <= 84.0
    assert "weak match" in early_reason
    assert 126.0 <= late <= 134.0
    assert "energy stayed high" in late_reason


def test_the_distribution_reports_the_spread() -> None:
    """Min, median, and max come from the planned ends."""
    plays = [
        Play(song_id="a", window_start=0.0, window_end=80.0, main_start=0.0, planned_end=80.0),
        Play(song_id="b", window_start=0.0, window_end=120.0, main_start=0.0, planned_end=120.0),
        Play(song_id="c", window_start=0.0, window_end=160.0, main_start=0.0, planned_end=160.0),
    ]
    text = solo_distribution(plays)
    assert "min 80" in text
    assert "median 120" in text
    assert "max 160" in text
    assert "over 150s 1" in text
