"""Beat grids through the time maps, for every way two songs are joined."""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import numpy as np
import pytest

from aidj.decision.moves import meeting_point
from aidj.engine.beat_lock import (
    Join,
    align_plays,
    beat_lock_error,
    correct_planned,
    guard_join,
    immediate_join,
    planned_join,
)
from aidj.engine.time_map import TempoMap, curve_for_stretches
from aidj.live.player import LivePlayer
from aidj.schemas import Play, SongProfile
from aidj.session.dryrun import write_set_log
from scripts.check_set_log import loose_joins, main


def _clicks(bpm: float, seconds: float, offset: float = 0.0) -> tuple[float, ...]:
    """Click times for a steady grid. ``offset`` is the first click."""
    step = 60.0 / bpm
    count = int((seconds - offset) / step + 1e-6) + 1
    return tuple(
        offset + index * step
        for index in range(max(count, 0))
        if 0.0 <= offset + index * step <= seconds + 1e-6
    )


def _song(name: str, bpm: float, beats: tuple[float, ...]) -> SongProfile:
    """A synthetic click song. The beats are the clicks; nothing is analyzed."""
    return SongProfile(
        song_id=name,
        file_path=f"{name}.wav",
        file_hash=name,
        duration=80.0,
        bpm=bpm,
        grid_bpm=bpm,
        beat_times=list(beats),
        downbeat_times=list(beats[::4]),
        status="ready_fast",
    )


def _play(
    song: SongProfile,
    start: float,
    end: float,
    *,
    move: str = "",
    overlap: float = 0.0,
    stretch_out: float = 0.0,
    stretch_in: float = 0.0,
) -> Play:
    """One window. The overlap is how long this song is mixed in."""
    return Play(
        song_id=song.song_id,
        window_start=start,
        window_end=end,
        move=move,
        transition_seconds=overlap,
        stretch_outgoing=stretch_out,
        stretch_incoming=stretch_in,
    )


def _stretches(outgoing: float, incoming: float) -> tuple[float, float]:
    """Meeting stretches, or zeros when the pair cannot be beat-matched."""
    _target, stretch_a, stretch_b, ok = meeting_point(outgoing, incoming)
    if not ok:
        return 0.0, 0.0
    return stretch_a, stretch_b


def test_output_time_inverts_the_source_map() -> None:
    """A beat's output time maps back to the same source time."""
    curve = curve_for_stretches(40.0, 120.0, 0.06, -0.04, 2.0, 2.0)
    for source in (0.0, 0.5, 2.0, 8.0, 20.0, 37.0, 39.5):
        output = curve.output_at_source(source)
        assert abs(curve.source_at_output(output) - source) < 1e-3


def test_planned_exit_locks_120_against_126() -> None:
    """A planned overlap at the meeting tempo lands the clicks together."""
    join = _planned(120.0, 126.0, 0.0)
    lock = beat_lock_error(join)
    assert lock.count > 4
    assert lock.maximum_ms <= 5.0
    assert lock.median_ms <= 5.0


def test_a_late_grid_is_shifted_once() -> None:
    """40 ms late clicks are moved onto the outgoing beat, and only once."""
    join = _planned(120.0, 126.0, 0.04)
    raw = beat_lock_error(join)
    assert raw.maximum_ms > 20.0
    guard = guard_join(join, announce=False)
    assert guard.downgraded is False
    assert guard.move == "buildup_drop"
    assert abs(guard.shift_source_seconds - 0.04) < 0.005
    assert guard.lock.maximum_ms <= 5.0
    shifted = beat_lock_error(guard.join)
    assert shifted.maximum_ms <= 5.0
    again = guard_join(guard.join, announce=False)
    assert abs(again.shift_source_seconds) < 1e-3


def test_play_next_join_locks_in_the_middle_of_the_song() -> None:
    """Play next mixes at a downbeat in the middle, not at the window end."""
    beats = _clicks(120.0, 64.0)
    late = _clicks(120.0, 64.0, 0.04)
    aligned = _immediate(beats, beats, downbeat=20.0, entry=0.0)
    assert beat_lock_error(aligned).maximum_ms <= 1.0
    missed = _immediate(beats, late, downbeat=20.0, entry=0.0)
    assert beat_lock_error(missed).maximum_ms > 20.0
    guard = guard_join(missed, announce=False)
    assert guard.downgraded is False
    assert guard.lock.maximum_ms <= 5.0
    assert abs(guard.join.incoming_window_start - 0.04) < 0.005


def test_skip_join_locks_on_the_downbeat_within_four_seconds() -> None:
    """Skip from 0.5 s at 120 BPM mixes at the downbeat 1.5 s later."""
    beats = _clicks(120.0, 64.0)
    late = _clicks(120.0, 64.0, 0.04)
    aligned = _immediate(beats, beats, downbeat=2.0, entry=0.0)
    assert beat_lock_error(aligned).maximum_ms <= 1.0
    guard = guard_join(_immediate(beats, late, downbeat=2.0, entry=0.0), announce=False)
    assert guard.lock.maximum_ms <= 5.0
    assert guard.downgraded is False


def test_first_song_is_not_a_join() -> None:
    """The opening song has no second grid, so it is not downgraded."""
    song = _song("open", 120.0, _clicks(120.0, 64.0))
    plays, locks = align_plays([_play(song, 0.0, 64.0)], {song.song_id: song})
    assert locks[0].count == 0
    assert locks[0].maximum_ms == 0.0
    assert plays[0].move == ""
    empty = Join(
        outgoing_beats=song_beats_of(song),
        incoming_beats=(),
        outgoing_map=_flat(),
        incoming_map=_flat(),
        outgoing_window_start=0.0,
        incoming_window_start=0.0,
        outgoing_overlap=(0.0, 12.0),
        incoming_overlap=(0.0, 12.0),
        move="buildup_drop",
    )
    guard = guard_join(empty, announce=False)
    assert guard.downgraded is False
    assert guard.lock.maximum_ms == 0.0


def test_a_dropped_in_song_locks_from_its_entry() -> None:
    """A song that enters at a later downbeat is measured from that entry."""
    outgoing = _song("out", 120.0, _clicks(120.0, 64.0))
    incoming = _song("drop", 120.0, _clicks(120.0, 64.0))
    late = _song("late", 120.0, _clicks(120.0, 64.0, 0.04))
    out = _play(outgoing, 0.0, 48.0)
    dropped = _play(incoming, 16.0, 64.0, move="buildup_drop", overlap=12.0)
    lock = beat_lock_error(planned_join(out, dropped, outgoing, incoming))
    assert lock.maximum_ms <= 1.0
    late_play = _play(late, 16.0, 64.0, move="buildup_drop", overlap=12.0)
    corrected, after = correct_planned(out, late_play, outgoing, late, announce=False)
    assert abs(corrected.window_start - 16.04) < 0.005
    assert after.maximum_ms <= 5.0
    assert corrected.move == "buildup_drop"


def test_half_time_uses_the_slow_grid() -> None:
    """A 60 BPM song is not stretched to 120. Its beats land on every other beat."""
    aligned = _planned(120.0, 60.0, 0.0)
    lock = beat_lock_error(aligned)
    assert lock.maximum_ms <= 1.0
    assert lock.count >= 4
    guard = guard_join(_planned(120.0, 60.0, 0.04), announce=False)
    assert guard.lock.maximum_ms <= 5.0
    assert guard.downgraded is False
    assert abs(guard.shift_source_seconds - 0.04) < 0.005


def test_double_time_uses_the_slow_grid() -> None:
    """A 240 BPM song keeps its own grid. The 120 BPM beats are the reference."""
    assert beat_lock_error(_planned(120.0, 240.0, 0.0)).maximum_ms <= 1.0
    guard = guard_join(_planned(120.0, 240.0, 0.04), announce=False)
    assert guard.lock.maximum_ms <= 5.0
    assert guard.downgraded is False
    assert abs(guard.shift_source_seconds - 0.04) < 0.005


def test_a_period_mismatch_is_downgraded(caplog: pytest.LogCaptureFixture) -> None:
    """One shift cannot fix two different periods, so the move stops beat-matching."""
    caplog.set_level(logging.WARNING)
    outgoing = _song("out", 120.0, _clicks(120.0, 64.0))
    incoming = _song("in", 100.0, _clicks(100.0, 64.0))
    out = _play(outgoing, 0.0, 48.0)
    inn = _play(incoming, 0.0, 48.0, move="buildup_drop", overlap=12.0)
    corrected, lock = correct_planned(out, inn, outgoing, incoming)
    assert corrected.move == "echo_cut_drop"
    assert lock.maximum_ms > 20.0
    assert "echo_cut_drop" in caplog.text


def test_set_log_records_the_error_after_the_guard(tmp_path: Path) -> None:
    """The log shows the gap of the join that will be rendered."""
    outgoing = _song("out", 120.0, _clicks(120.0, 64.0))
    incoming = _song("in", 126.0, _clicks(126.0, 64.0, 0.04))
    stretch_a, stretch_b = _stretches(120.0, 126.0)
    plays = [
        _play(outgoing, 0.0, 64.0),
        _play(
            incoming,
            0.0,
            64.0,
            move="buildup_drop",
            overlap=12.0,
            stretch_out=stretch_a,
            stretch_in=stretch_b,
        ),
    ]
    library = {song.song_id: song for song in (outgoing, incoming)}
    path = tmp_path / "set_log.csv"
    write_set_log(path, plays, library)
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert "beat_lock_max_ms" in rows[0]
    assert float(rows[0]["beat_lock_max_ms"]) == 0.0
    assert float(rows[1]["beat_lock_max_ms"]) <= 5.0
    assert rows[1]["entry_move"] == "buildup_drop"


def test_check_set_log_lists_joins_over_10_ms(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The checker prints the loose joins and stays quiet when every join is close."""
    loose = tmp_path / "loose.csv"
    _write_log(loose, [("1", "0.0"), ("2", "11.5"), ("3", "8.0")])
    found = loose_joins(loose)
    assert len(found) == 1
    assert "order 2" in found[0]
    assert "11.5 ms" in found[0]
    clean = tmp_path / "clean.csv"
    _write_log(clean, [("1", "0.0"), ("2", "4.0")])
    assert main([str(clean)]) == 0
    assert "no join is over 10 ms" in capsys.readouterr().out


def test_play_next_corrects_a_40_ms_grid_before_the_mix() -> None:
    """The page shows the corrected gap, and the mix starts on the shifted beat."""
    outgoing = _song("out", 120.0, _clicks(120.0, 70.0))
    outgoing = outgoing.model_copy(
        update={"downbeat_times": [step * 2.0 for step in range(36)]}
    )
    incoming = _song("in", 120.0, _clicks(120.0, 70.0, 0.04))
    incoming = incoming.model_copy(
        update={"downbeat_times": [step * 2.0 for step in range(36)]}
    )
    raw = beat_lock_error(
        _immediate(
            song_beats_of(outgoing),
            song_beats_of(incoming),
            downbeat=2.0,
            entry=0.0,
        )
    )
    assert raw.maximum_ms > 20.0
    player = _ready(outgoing, incoming)
    play = _play(incoming, 0.0, 48.0, move="long_crossfade", overlap=12.0)
    player._mix_immediately(play)
    assert player.snapshot()["beat_lock_ms"] <= 20.0
    skipped = _ready(outgoing, incoming)
    skipped._mix_immediately(play, soon=4.0)
    assert skipped.snapshot()["beat_lock_ms"] <= 20.0


def test_a_planned_join_is_corrected_before_it_is_rendered() -> None:
    """The live planned join moves the incoming window before the mix is written."""
    outgoing = _song("out", 120.0, _clicks(120.0, 70.0))
    incoming = _song("in", 120.0, _clicks(120.0, 70.0, 0.04))
    player = _ready(outgoing, incoming)
    player._exit_samples = 8 * player.sample_rate
    played = player._join(_play(incoming, 0.0, 32.0, move="long_crossfade", overlap=8.0))
    assert abs(played.window_start - 0.04) < 0.005
    assert player.snapshot()["beat_lock_ms"] <= 20.0
    assert played.move == "long_crossfade"


def _planned(outgoing_bpm: float, incoming_bpm: float, offset: float) -> Join:
    """A planned exit. Half-time and double-time stay at their own tempo."""
    return planned_join(*_pair(outgoing_bpm, incoming_bpm, offset))


def _pair(
    outgoing_bpm: float,
    incoming_bpm: float,
    offset: float,
) -> tuple[Play, Play, SongProfile, SongProfile]:
    """Two click songs and the windows that meet at the end of the first."""
    outgoing = _song("out", outgoing_bpm, _clicks(outgoing_bpm, 64.0))
    incoming = _song("in", incoming_bpm, _clicks(incoming_bpm, 64.0, offset))
    stretch_a, stretch_b = _stretches(outgoing_bpm, incoming_bpm)
    out = _play(outgoing, 0.0, 64.0)
    inn = _play(
        incoming,
        0.0,
        64.0,
        move="buildup_drop",
        overlap=12.0,
        stretch_out=stretch_a,
        stretch_in=stretch_b,
    )
    return out, inn, outgoing, incoming


def _immediate(
    outgoing: tuple[float, ...],
    incoming: tuple[float, ...],
    *,
    downbeat: float,
    entry: float,
) -> Join:
    """A constant-rate mix of the kind Play next and skip render."""
    return immediate_join(
        outgoing_beats=outgoing,
        incoming_beats=incoming,
        downbeat=downbeat,
        entry=entry,
        seconds=12.0,
        exit_rate=1.0,
        entry_rate=1.0,
        outgoing_bpm=120.0,
        incoming_bpm=120.0,
        move="long_crossfade",
        incoming_duration=48.0,
    )


def song_beats_of(song: SongProfile) -> tuple[float, ...]:
    """The clicks stored on a synthetic song."""
    return tuple(song.beat_times)


def _flat() -> TempoMap:
    """A one-second hold at rate 1, enough for an empty comparison."""
    return curve_for_stretches(12.0, 120.0, 0.0, 0.0, 12.0, 0.0)


def _write_log(path: Path, rows: list[tuple[str, str]]) -> None:
    """A tiny set log with a beat-lock column."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["order", "song", "beat_lock_max_ms", "beat_lock_median_ms"])
        for order, error in rows:
            writer.writerow([order, f"song-{order}", error, error])


def _ready(outgoing: SongProfile, incoming: SongProfile) -> LivePlayer:
    """A player sitting 0.5 s into the outgoing song, with no files on disk."""
    silence = np.zeros(80 * 8000, dtype=np.float32)
    player = LivePlayer(
        [outgoing, incoming],
        seed=1,
        sample_rate=8000,
        audio_for={outgoing.song_id: silence, incoming.song_id: silence.copy()},
    )
    first = _play(outgoing, 0.0, 48.0)
    player._current = first
    window = player._window(first, fade_in=0.0)
    player.timeline.write(window)
    player._place(first, window, 0)
    player._output_block(int(0.5 * 8000))
    return player
