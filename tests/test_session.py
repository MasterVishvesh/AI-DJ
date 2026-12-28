"""The planner plays every song once per round and does not repeat that order."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile

from aidj.schemas import SongProfile, TimeSpan
from aidj.session.dryrun import plan_rounds
from aidj.session.planner import SetPlanner
from aidj.session.playlist import load_playlist, watch


def _song(index: int, *, status: str = "ready_fast") -> SongProfile:
    """One ready song with its own embedding and a long reliable grid."""
    vector = np.zeros(8, dtype=np.float64)
    vector[index % 8] = 1.0
    return SongProfile(
        song_id=f"song-{index}",
        file_path=f"song-{index}.wav",
        file_hash=f"hash-{index}",
        duration=180.0,
        bpm=100.0 + index,
        grid_bpm=100.0 + index,
        downbeat_times=[step * 2.0 for step in range(80)],
        phrase_boundaries=[step * 16.0 for step in range(10)],
        grid_reliable_regions=[TimeSpan(start=0.0, end=160.0, local_bpm=100.0 + index)],
        embedding=vector.tolist(),
        camelot_code=f"{(index % 12) + 1}A",
        key_confidence=0.8,
        energy_curve=[0.3 + (index % 5) * 0.1] * 20,
        status=status,
    )


def _pairs(planner: SetPlanner, round_index: int) -> list[tuple[str, str]]:
    """Consecutive song ids inside one round."""
    songs = [play.song_id for play in planner.history if play.round_index == round_index]
    return list(zip(songs, songs[1:], strict=False))


def test_the_opener_starts_at_zero_and_the_exit_waits_for_a_beat() -> None:
    """The first song of a run starts at the top. The exit waits for a beat."""
    late = _song(0)
    late = late.model_copy(
        update={
            "phrase_boundaries": [16.0, 32.0, 48.0, 64.0],
            "grid_reliable_regions": [TimeSpan(start=16.0, end=160.0, local_bpm=120.0)],
            "downbeat_times": [step * 2.0 for step in range(80)],
            "bpm": 120.0,
            "grid_bpm": 120.0,
        }
    )
    follower = _song(1).model_copy(
        update={
            "phrase_boundaries": [16.0, 32.0, 48.0, 64.0],
            "grid_reliable_regions": [TimeSpan(start=16.0, end=160.0, local_bpm=121.0)],
            "downbeat_times": [step * 2.0 for step in range(80)],
        }
    )
    planner = SetPlanner([late, follower], seed=4, simple_mode=False)
    first = planner.next_play()
    second = planner.next_play()
    assert first is not None and second is not None
    assert first.window_start == 0.0
    assert second.window_start > 0.0
    assert second.move == "echo_cut_drop"
    assert 3.0 <= second.transition_seconds <= 6.0
    assert first.window_end >= 10.0


def test_every_song_plays_within_three_rounds_and_order_changes() -> None:
    """A poor match can wait, and every song is back within three rounds."""
    library = [_song(index) for index in range(8)]
    planner = SetPlanner(library, seed=3, simple_mode=False)
    for _ in range(24):
        assert planner.next_play() is not None
    played = {play.song_id for play in planner.history if play.round_index <= 3}
    assert played == {song.song_id for song in library}
    left = _pairs(planner, 1)
    right = _pairs(planner, 2)
    shared = len(set(left) & set(right)) / max(1, len(left))
    assert shared <= 0.30
    lengths = {round(play.bars, 1) for play in planner.history}
    moves = {play.move for play in planner.history if play.move}
    assert len(lengths) > 1
    assert len(moves) > 1


def test_the_same_seed_builds_the_same_set() -> None:
    """Two planners with one seed agree on every song."""
    library = [_song(index) for index in range(6)]
    first = SetPlanner(library, seed=11)
    second = SetPlanner(library, seed=11)
    for _ in range(12):
        assert first.next_play().song_id == second.next_play().song_id


def test_a_poor_match_is_postponed_and_returns_within_three_rounds() -> None:
    """A song under the floor waits, and it is back on the third round."""
    library = [_song(index) for index in range(3)]
    planner = SetPlanner(library, seed=1)
    kept, forced = planner._eligible([(0.8, library[0]), (0.1, library[1])])
    assert forced is False
    assert [song.song_id for _score, song in kept] == [library[0].song_id]
    assert library[1].song_id not in planner._postponed
    empty, forced = planner._eligible([(0.1, library[1])])
    assert forced is False
    assert empty == []
    assert library[1].song_id in planner._postponed
    planner.round_index = 2
    planner._unplayed = {song.song_id for song in library}
    planner._apply_postponements()
    assert library[1].song_id not in planner._unplayed
    planner.round_index = 3
    planner._unplayed = {song.song_id for song in library}
    planner._apply_postponements()
    assert library[1].song_id in planner._unplayed
    assert library[1].song_id not in planner._postponed


def test_nothing_above_the_floor_uses_a_drop() -> None:
    """When every match is poor, the join is a drop instead of a blend."""
    library = [_song(index) for index in range(4)]
    planner = SetPlanner(library, seed=2, simple_mode=False)
    planner.match_floor = 2.0
    plays = [planner.next_play() for _ in range(4)]
    assert all(play is not None for play in plays)
    assert plays[1] is not None and plays[1].move in {
        "echo_cut_drop",
        "filter_sweep_bass_kill_drop",
    }


def test_plan_rounds_stops_when_the_last_round_is_complete() -> None:
    """Four requested rounds do not leave a stub of the fifth."""
    library = [_song(index) for index in range(4)]
    plays = plan_rounds(library, rounds=4, seed=5)
    assert max(play.round_index for play in plays) == 4
    last = [play for play in plays if play.round_index == 4]
    assert len(last) == 3


def test_small_playlists_run_three_rounds() -> None:
    """One, two, and three songs each complete three rounds."""
    for count in (1, 2, 3):
        planner = SetPlanner([_song(index) for index in range(count)], seed=2)
        for _ in range(count * 3):
            play = planner.next_play()
            assert play is not None
        assert max(play.round_index for play in planner.history) >= 3


def test_a_song_that_is_not_ready_is_never_chosen() -> None:
    """Queued songs stay out of the set."""
    ready = [_song(index) for index in range(3)]
    waiting = _song(9, status="queued")
    planner = SetPlanner([*ready, waiting], seed=1)
    for _ in range(6):
        play = planner.next_play()
        assert play is not None
        assert play.song_id != waiting.song_id


def test_playlist_folder_skips_subfolders(tmp_path: Path) -> None:
    """The automatic folder load keeps subfolder songs out of the set."""
    from aidj.session.playlist import subfolder_songs

    nested = tmp_path / "haryanvi"
    nested.mkdir()
    soundfile.write(tmp_path / "top.wav", np.zeros(100, dtype=np.float32), 8000)
    soundfile.write(nested / "inner.wav", np.ones(120, dtype=np.float32), 8000)
    found = load_playlist(tmp_path)
    assert [path.name for path in found] == ["top.wav"]
    extra = subfolder_songs(tmp_path)
    assert [item["title"] for item in extra] == ["inner.wav"]
    assert extra[0]["folder"] == "haryanvi"


def test_playlist_folder_and_watcher(tmp_path: Path) -> None:
    """A folder lists audio files. The watcher reports a file added after the first scan."""
    soundfile.write(tmp_path / "a.wav", np.zeros(100, dtype=np.float32), 8000)
    found = load_playlist(tmp_path)
    assert len(found) == 1
    added: list[Path] = []

    def _on_change(new_paths: list[Path], _removed: list[Path]) -> None:
        added.extend(new_paths)

    import threading

    stop = threading.Event()
    watch(tmp_path, _on_change, interval=0.2, stop=stop)
    soundfile.write(tmp_path / "b.wav", np.ones(120, dtype=np.float32), 8000)
    deadline = time_limit()
    while not added and deadline():
        pass
    stop.set()
    assert added


def time_limit():
    """True until about two seconds have passed."""
    import time

    end = time.perf_counter() + 2.0

    def _pending() -> bool:
        time.sleep(0.05)
        return time.perf_counter() < end

    return _pending
