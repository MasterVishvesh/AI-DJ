"""Windows start after a beatless intro and end on a drop, or on a 40-bar fallback."""

from __future__ import annotations

from aidj.analyzer.window_options import (
    entry_is_beatless,
    fit_planned_end,
    main_start_time,
    place_entry,
    window_options,
)
from aidj.analyzer.windows import _energy_drops
from aidj.schemas import SongProfile, TimeSpan
from aidj.session.planner import SetPlanner


def _song(
    song_id: str,
    *,
    duration: float,
    region: tuple[float, float] | None,
    breaks: list[tuple[float, float]] | None = None,
) -> SongProfile:
    """A 120 BPM grid. Downbeats sit on every bar."""
    downbeats = [index * 2.0 for index in range(int(duration / 2.0))]
    phrases = downbeats[::8]
    regions = []
    if region is not None:
        regions.append(TimeSpan(start=region[0], end=region[1], local_bpm=120.0))
    return SongProfile(
        song_id=song_id,
        file_path=f"{song_id}.wav",
        file_hash=song_id,
        duration=duration,
        bpm=120.0,
        grid_bpm=120.0,
        downbeat_times=downbeats,
        phrase_boundaries=phrases,
        grid_reliable_regions=regions,
        instrumental_breaks=[TimeSpan(start=start, end=end) for start, end in breaks or []],
        status="ready_fast",
    )


def test_intro_window_starts_after_a_beatless_opening() -> None:
    """The first phrase line inside the reliable stretch is the intro entry."""
    song = _song("intro", duration=120.0, region=(16.0, 120.0))
    windows = window_options(song)
    assert windows
    assert windows[0].entry_type == "intro"
    assert windows[0].start == 16.0
    assert windows[0].end_candidates == [96.0]


def test_hook_window_follows_a_breakdown() -> None:
    """Window 2 starts on the downbeat after the break."""
    song = _song("hook", duration=160.0, region=(0.0, 160.0), breaks=[(20.0, 40.0)])
    windows = window_options(song)
    assert [item.entry_type for item in windows] == ["intro", "hook"]
    assert windows[1].start == 40.0


def test_missing_drop_uses_a_forty_bar_fallback() -> None:
    """No drum-plus-bass stem means the end is start plus 40 bars."""
    song = _song("fallback", duration=120.0, region=(0.0, 120.0))
    windows = window_options(song)
    assert windows[0].end_candidates == [80.0]


def test_short_song_has_no_window() -> None:
    """A song shorter than 24 bars is not given a window."""
    song = _song("short", duration=20.0, region=(0.0, 20.0))
    assert window_options(song) == []


def test_the_takeover_is_the_first_downbeat_not_the_phrase() -> None:
    """Window 1 uses the downbeat where the reliable stretch begins."""
    song = _song("downbeat", duration=200.0, region=(10.0, 200.0))
    windows = window_options(song)
    assert windows[0].main_start == 10.0
    assert windows[0].start == 10.0
    assert windows[0].entry_point == 0.0
    assert windows[0].end_candidates == [90.0]


def test_entry_is_the_takeover_minus_the_join() -> None:
    """The song is heard for L seconds before it takes over."""
    entry, overlap = place_entry(20.0, 0.0, 12.0, 120.0)
    assert entry == 8.0
    assert overlap == 12.0


def test_an_early_takeover_shrinks_the_join_to_whole_bars() -> None:
    """A takeover before L enters at the first downbeat and keeps at least four bars."""
    entry, overlap = place_entry(8.0, 0.0, 12.0, 120.0)
    assert entry == 0.0
    assert overlap == 8.0


def test_a_beatless_entry_is_not_beatmatched() -> None:
    """Audio before the reliable stretch does not get a beat-matched move."""
    late = _song("late", duration=160.0, region=(16.0, 160.0))
    follower = _song("next", duration=160.0, region=(16.0, 160.0))
    planner = SetPlanner([late, follower], seed=4, simple_mode=False)
    first = planner.next_play()
    second = planner.next_play()
    assert first is not None and second is not None
    assert second.main_start > second.window_start
    assert abs(second.main_start - second.window_start - second.transition_seconds) < 0.05
    assert entry_is_beatless(follower, second.window_start, second.main_start)
    assert second.move == "echo_cut_drop"
    assert second.stretch_incoming == 0.0
    assert second.stretch_outgoing == 0.0


def test_an_end_outside_the_reliable_stretch_is_pulled_back() -> None:
    """The join, not only the end point, has to stay inside the reliable stretch."""
    song = _song("short-grid", duration=160.0, region=(0.0, 80.0))
    fitted, ok, note = fit_planned_end(song, 0.0, 96.0, 12.0)
    assert ok is True
    assert fitted == 68.0
    assert "pulled" in note
    outside = _song("no-room", duration=40.0, region=(0.0, 30.0))
    end, beatmatched, reason = fit_planned_end(outside, 0.0, 28.0, 12.0)
    assert beatmatched is False
    assert end <= 28.0
    assert "leaves" in reason


def test_the_vocal_phrase_rule_uses_the_downbeat_after_the_phrase() -> None:
    """The opening phrase ends at 4 s, so the takeover is that downbeat, not bar 8."""
    song = _song("vocal", duration=120.0, region=(0.0, 120.0))
    song = song.model_copy(update={"vocal_activity": [0.8] * 8 + [0.0] * 20})
    assert main_start_time(song, "vocal_phrase") == 4.0
    assert main_start_time(song, "reliable") == 0.0
    assert main_start_time(song, "stretch") == 0.0


def test_drop_detector_ignores_a_one_second_wiggle() -> None:
    """A fall has to stay down for three seconds before it counts."""
    held = [0.9] * 8 + [0.4] * 8
    assert _energy_drops(held)
    wiggle = [0.8] * 6 + [0.7] + [0.8] * 6
    assert _energy_drops(wiggle) == []
