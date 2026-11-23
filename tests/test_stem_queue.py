"""The stem queue resumes, waits when the player is overloaded, and prefers the next song."""

from __future__ import annotations

import threading

from aidj.analyzer.stems import demucs_thread_count
from aidj.schemas import SongProfile
from aidj.session.queue import wants_stems_only
from aidj.session.stem_queue import (
    SAFE_AHEAD_SECONDS,
    SAFE_RENDER_SPEED,
    StemQueue,
    stems_safe_to_drop,
    stems_to_keep,
)


def test_the_queue_uses_two_workers() -> None:
    """Demucs work stays on two threads unless a test asks for one."""
    assert StemQueue([_song("a")]).workers == 2


def test_resume_skips_songs_that_already_have_stems() -> None:
    """A song finished before this launch is not separated again."""
    seen: list[str] = []
    finished = threading.Event()

    def separate(song: SongProfile) -> None:
        seen.append(song.song_id)
        finished.set()

    queue = StemQueue(
        [_song("a"), _song("b")],
        separate=separate,
        has_stems=lambda song: song.song_id == "a",
        workers=1,
    )
    assert "a" in queue.done
    queue.start()
    try:
        assert finished.wait(2.0)
        assert seen == ["b"]
    finally:
        queue.stop()


def test_the_queue_pauses_while_the_player_is_overloaded() -> None:
    """Nothing starts while render speed or look-ahead is under the safe limit."""
    state = {"speed": SAFE_RENDER_SPEED - 1.0, "ahead": SAFE_AHEAD_SECONDS - 1.0}
    started = threading.Event()

    def separate(song: SongProfile) -> None:
        started.set()

    queue = StemQueue(
        [_song("a")],
        separate=separate,
        status=lambda: (state["speed"], state["ahead"]),
        workers=1,
    )
    queue.start()
    try:
        assert queue._stop.wait(0.5) is False
        assert started.is_set() is False
        assert queue.paused is True
        state["speed"] = SAFE_RENDER_SPEED
        state["ahead"] = SAFE_AHEAD_SECONDS
        assert started.wait(2.0)
    finally:
        queue.stop()


def test_demo_songs_run_before_the_rest_and_keep_playlist_order() -> None:
    """A priority list is separated first, in that order, ahead of the rank list."""
    order: list[str] = []
    finished = threading.Event()

    def separate(song: SongProfile) -> None:
        order.append(song.song_id)
        if len(order) == 3:
            finished.set()

    queue = StemQueue(
        [_song("later"), _song("demo-b"), _song("demo-a")],
        separate=separate,
        rank=lambda: ["later", "demo-b", "demo-a"],
        priority=["demo-a", "demo-b"],
        workers=1,
    )
    queue.start()
    try:
        assert finished.wait(2.0)
        assert order == ["demo-a", "demo-b", "later"]
    finally:
        queue.stop()


def test_idle_four_cores_halves_the_one_thread_song_time() -> None:
    """Two songs at once, two threads each, against a one-thread measurement."""
    from aidj.session.stem_queue import idle_wall_hours

    assert idle_wall_hours(2, 4.5) == 2.25 / 60.0


def test_the_next_song_is_separated_first() -> None:
    """The rank list is the order, not the order the songs were stored."""
    order: list[str] = []
    finished = threading.Event()

    def separate(song: SongProfile) -> None:
        order.append(song.song_id)
        if len(order) == 2:
            finished.set()

    queue = StemQueue(
        [_song("a"), _song("b")],
        separate=separate,
        rank=lambda: ["b", "a"],
        workers=1,
    )
    queue.start()
    try:
        assert finished.wait(2.0)
        assert order == ["b", "a"]
    finally:
        queue.stop()


def test_every_stem_file_is_still_needed() -> None:
    """Vocals, drums, bass, other, and the instrumental are still read."""
    assert stems_to_keep() == ("vocals", "drums", "bass", "other", "instrumental")
    assert stems_safe_to_drop() == ()


def test_idle_uses_four_cores_and_playback_drops_to_two() -> None:
    """A quiet set may use 4 cores. Playback keeps 2 threads at below-normal priority."""
    queue = StemQueue([_song("a"), _song("b")], separate=lambda song: None, workers=2)
    queue.apply_budget(playing=False)
    assert queue.threads_per_worker * queue.workers == 4
    assert queue.below_normal is False
    queue.apply_budget(playing=True)
    assert queue.threads_per_worker * queue.workers == 2
    assert queue.below_normal is True


def test_a_restart_skips_stems_that_were_already_finished() -> None:
    """A new process continues the queue and does not separate a finished song."""
    first = StemQueue([_song("a"), _song("b")], has_stems=lambda song: song.song_id == "a")
    assert first.done == {"a"}
    second = StemQueue([_song("a"), _song("b")], has_stems=lambda song: song.song_id in first.done)
    assert second.done == {"a"}
    assert "b" not in second.done


def test_stems_only_is_the_idle_job() -> None:
    """``python -m aidj.session.queue --stems-only`` is the idle stem job."""
    assert wants_stems_only(["--stems-only"]) is True
    assert wants_stems_only([]) is False


def test_the_budget_function_changes_demucs_threads() -> None:
    """The shared thread count follows the budget and can be put back."""
    from aidj.analyzer import stems as stems_module

    previous = stems_module._thread_override
    try:
        stems_module.set_demucs_budget(4, below_normal=False)
        assert demucs_thread_count() == 4
        stems_module.set_demucs_budget(1, below_normal=True)
        assert demucs_thread_count() == 1
    finally:
        stems_module._thread_override = previous


def _song(song_id: str) -> SongProfile:
    """A profile with no stems on disk."""
    return SongProfile(song_id=song_id, file_path=f"{song_id}.wav", file_hash=song_id)
