"""The player copies prepared audio. A slow render holds the current song."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from aidj.live.player import LivePlayer, _entry_downbeat, _next_downbeat, _skip_target
from aidj.schemas import SongProfile, TimeSpan


def _song(index: int) -> SongProfile:
    """A short grid at 120 BPM so a window is a little over 24 bars."""
    return SongProfile(
        song_id=f"live-{index}",
        file_path=f"live-{index}.wav",
        file_hash=f"live-hash-{index}",
        duration=70.0,
        bpm=120.0,
        grid_bpm=120.0,
        downbeat_times=[step * 2.0 for step in range(34)],
        phrase_boundaries=[0.0, 16.0, 32.0, 48.0],
        grid_reliable_regions=[TimeSpan(start=0.0, end=70.0, local_bpm=120.0)],
        embedding=[1.0 if slot == index else 0.0 for slot in range(8)],
        camelot_code=f"{index + 1}A",
        key_confidence=0.9,
        status="ready_fast",
    )


def _tone(index: int, sample_rate: int) -> np.ndarray:
    """A steady tone so a real gap is a run of zeros."""
    times = np.arange(70 * sample_rate, dtype=np.float32) / sample_rate
    return (0.2 * np.sin(2.0 * np.pi * (110.0 + index * 20.0) * times)).astype(np.float32)


def test_null_output_covers_fifteen_minutes_without_a_gap(tmp_path: Path) -> None:
    """Six songs and three rounds, with no long silence and no clipping.

    The pull runs as fast as the renderer, not in real time.
    """
    sample_rate = 8000
    songs = [_song(index) for index in range(6)]
    audio = {song.song_id: _tone(index, sample_rate) for index, song in enumerate(songs)}
    player = LivePlayer(songs, seed=5, sample_rate=sample_rate, audio_for=audio)
    rendered = player.run_null(tmp_path / "soak.wav", seconds=15 * 60, realtime=False)
    assert rendered.shape[-1] >= int(14.5 * 60 * sample_rate)
    assert float(np.max(np.abs(rendered))) < 1.0
    silent = np.abs(rendered) < 1e-4
    longest = _longest_run(silent)
    assert longest < int(0.20 * sample_rate)
    assert max(play.round_index for play in player.played) >= 3


def test_controls_pause_skip_and_stop() -> None:
    """Pause writes silence, skip asks for a jump, and stop ends the block."""
    songs = [_song(index) for index in range(2)]
    player = LivePlayer(songs, seed=1, sample_rate=8000, audio_for={})
    player.controls.handle("p")
    assert player.controls.paused
    assert float(np.max(np.abs(player._output_block(100)))) == 0.0
    player.controls.handle("n")
    assert player.controls.take_skip()
    player.controls.handle("s")
    assert player.controls.stopped


def test_a_new_song_is_mixed_in_next() -> None:
    """A song that becomes ready replaces the song that was planned next."""
    songs = [_song(index) for index in range(2)]
    player = LivePlayer(songs, seed=2, sample_rate=8000)
    first = player.planner.next_play()
    upcoming = player.planner.next_play()
    assert first is not None and upcoming is not None
    player._current = first
    player._upcoming = upcoming
    extra = _song(5)
    player.play_next(extra)
    assert player._upcoming is not None
    assert player._upcoming.song_id == extra.song_id
    assert upcoming.song_id in player.planner._unplayed


def test_play_now_selects_that_song_and_mixes_from_the_playhead() -> None:
    """Play next chooses that song and the mix replaces the audio waiting at the playhead."""
    songs = [_song(index) for index in range(2)]
    extra = _song(5)
    player = LivePlayer(
        [*songs, extra],
        seed=2,
        sample_rate=8000,
        audio_for={song.song_id: _tone(index, 8000) for index, song in enumerate([*songs, extra])},
    )
    first = player.planner.next_play()
    upcoming = player.planner.next_play()
    assert first is not None and upcoming is not None
    player._current = first
    player._upcoming = upcoming
    player.timeline.write(np.ones(20 * 8000, dtype=np.float32))
    player.play_now(extra.song_id)
    assert player._mix_now is True
    assert player._upcoming is not None
    assert player._upcoming.song_id == extra.song_id
    player._mix_immediately(player._upcoming)
    assert player.timeline.seconds_ahead() > 10.0
    assert float(np.max(np.abs(player.timeline.copy_front(8000)))) < 1.0


def test_play_now_lines_the_mix_up_on_a_downbeat() -> None:
    """Play next waits for the next downbeat instead of starting mid-bar."""
    sample_rate = 8000
    songs = [_song(index) for index in range(2)]
    extra = _song(5)
    clicks = np.zeros(70 * sample_rate, dtype=np.float32)
    for step in range(34):
        clicks[int(step * 2.0 * sample_rate)] = 0.8
    player = LivePlayer(
        [*songs, extra],
        seed=2,
        sample_rate=sample_rate,
        audio_for={
            songs[0].song_id: clicks,
            extra.song_id: np.zeros(70 * sample_rate, dtype=np.float32),
        },
    )
    first = player.planner.next_play()
    assert first is not None and first.window_start == 0.0
    player._current = first
    window = player._window(first, fade_in=0.0)
    player.timeline.write(window)
    player._place(first, window, 0)
    player._output_block(int(0.5 * sample_rate))
    upcoming = player.planner.next_play()
    assert upcoming is not None
    player._upcoming = upcoming
    player.play_now(extra.song_id)
    assert player._upcoming is not None
    chosen = player._upcoming.model_copy(update={"move": "long_crossfade"})
    player._mix_immediately(chosen)
    mixed = player.timeline.copy_front(70 * sample_rate)
    peaks = np.flatnonzero(np.abs(mixed) > 0.4)
    assert peaks.size
    assert abs(int(peaks[0]) - int(1.5 * sample_rate)) <= 2


def test_skip_keeps_the_lead_and_has_no_sample_step() -> None:
    """Skip mixes at the next downbeat. The audio already waiting is not thrown away."""
    sample_rate = 8000
    player, first = _ready(sample_rate, _sine)
    upcoming = player.planner.next_play()
    assert upcoming is not None
    player._upcoming = upcoming.model_copy(update={"move": "long_crossfade"})
    player._output_block(int(0.5 * sample_rate))
    lead = player.timeline.copy_front(int(1.5 * sample_rate)).copy()
    player._begin_skip()
    rendered = player.timeline.copy_front(int(4.0 * sample_rate))
    assert np.allclose(rendered[: lead.size], lead, atol=1e-4)
    assert player.consumed_samples == int(0.5 * sample_rate)
    _assert_no_step(rendered)
    assert player.snapshot()["skipping"] is True
    assert player._current is not None and player._current.song_id != first.song_id


def test_skip_join_beats_land_within_10_ms() -> None:
    """The mix skip starts on a downbeat, and the beats in that join stay within 10 ms."""
    sample_rate = 8000
    songs = [_song(index) for index in range(2)]
    clicks = _downbeat_clicks(sample_rate)
    player = LivePlayer(
        songs,
        seed=1,
        sample_rate=sample_rate,
        audio_for={song.song_id: clicks for song in songs},
    )
    first = player.planner.next_play()
    assert first is not None and first.window_start == 0.0
    player._current = first
    window = player._window(first, fade_in=0.0)
    player.timeline.write(window)
    player._place(first, window, 0)
    upcoming = player.planner.next_play()
    assert upcoming is not None
    player._upcoming = upcoming.model_copy(update={"move": "long_crossfade"})
    player._output_block(int(0.5 * sample_rate))
    player._begin_skip()
    mixed = player.timeline.copy_front(int(8.0 * sample_rate))
    lead = int(1.5 * sample_rate)
    peaks = np.flatnonzero(np.abs(mixed[lead : lead + int(6.0 * sample_rate)]) > 0.4)
    assert peaks.size >= 3
    hits = _cluster(peaks)
    for hit in hits:
        moment = (lead + hit) / sample_rate
        nearest = round((moment - 1.5) / 2.0) * 2.0 + 1.5
        assert abs(moment - nearest) <= 0.010


def test_a_second_skip_within_a_second_is_ignored() -> None:
    """Two presses in the same second start one mix."""
    player, _first = _ready(8000, _sine)
    upcoming = player.planner.next_play()
    assert upcoming is not None
    player._upcoming = upcoming
    player.controls.request_skip()
    assert player._consider_skip() is True
    player.controls.request_skip()
    assert player._consider_skip() is False
    assert player._skip_again is False


def test_a_skip_during_a_join_moves_on_once() -> None:
    """A second skip while the join is rendering waits, then mixes the following song once."""
    sample_rate = 8000
    songs = [_song(index) for index in range(3)]
    player = LivePlayer(
        songs,
        seed=1,
        sample_rate=sample_rate,
        audio_for={song.song_id: _sine(index, sample_rate) for index, song in enumerate(songs)},
    )
    first = player.planner.next_play()
    assert first is not None
    player._current = first
    player.timeline.write(player._window(first, fade_in=0.0))
    player._place(first, player.timeline.copy_front(1), 0)
    upcoming = player.planner.next_play()
    assert upcoming is not None
    player._upcoming = upcoming.model_copy(update={"move": "long_crossfade"})
    calls = {"n": 0}
    real = player._mix_immediately

    def _wrapped(play, following=None, soon=None):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 1:
            player._skip_accepted_at = time.monotonic() - 2.0
            player.controls.request_skip()
        return real(play, following, soon=soon)

    player._mix_immediately = _wrapped  # type: ignore[method-assign]
    player._begin_skip()
    assert calls["n"] == 2
    assert len(player.played) == 2


def test_pause_during_a_join_keeps_the_timeline() -> None:
    """Pause holds the playhead. Resume plays the next sample that was already rendered."""
    sample_rate = 8000
    player, _first = _ready(sample_rate, _sine)
    upcoming = player.planner.next_play()
    assert upcoming is not None
    player._upcoming = upcoming.model_copy(update={"move": "long_crossfade"})
    player._begin_skip()
    waiting = player.timeline.copy_front(400).copy()
    consumed = player.consumed_samples
    player.controls.pause()
    assert float(np.max(np.abs(player._output_block(200)))) == 0.0
    assert player.consumed_samples == consumed
    assert np.array_equal(player.timeline.copy_front(400), waiting)
    player.controls.resume()
    heard = player._output_block(200)
    assert np.array_equal(heard, waiting[:200])


def test_skip_uses_the_next_bar_when_the_downbeat_is_far() -> None:
    """A downbeat more than four seconds away is not what skip waits for."""
    song = _song(0).model_copy(
        update={"bpm": 20.0, "grid_bpm": 20.0, "downbeat_times": [0.0, 12.0]}
    )
    assert _skip_target(_song(0), 0.5) == 2.0
    assert _skip_target(song, 0.5) == 4.5


def test_the_next_downbeat_is_the_following_bar() -> None:
    """A playhead between bars waits for the bar line. A playhead on it stays."""
    song = _song(0)
    assert _next_downbeat(song, 0.5) == 2.0
    assert _next_downbeat(song, 2.0) == 2.0
    assert _entry_downbeat(song, 0.0) == 0.0
    assert _entry_downbeat(song, 0.4) == 2.0


def test_a_song_added_while_playing_can_be_chosen() -> None:
    """A song that becomes ready joins the round."""
    songs = [_song(index) for index in range(2)]
    player = LivePlayer(songs, seed=2, sample_rate=8000)
    extra = _song(5)
    player.planner.add_song(extra)
    seen: set[str] = set()
    for _ in range(12):
        play = player.planner.next_play()
        assert play is not None
        seen.add(play.song_id)
    assert extra.song_id in seen


def test_a_late_render_holds_the_current_song() -> None:
    """When the buffer is already short, a slow render extends the current song."""
    songs = [_song(index) for index in range(2)]
    player = LivePlayer(
        songs,
        seed=3,
        sample_rate=8000,
        audio_for={song.song_id: _tone(index, 8000) for index, song in enumerate(songs)},
        render_delay=0.01,
    )
    player._current = player.planner.next_play()
    player.timeline.write(np.ones(100, dtype=np.float32))
    assert player._late()
    assert player.fallbacks == 1
    assert player.timeline.seconds_ahead() > 1.0


def _sine(index: int, sample_rate: int) -> np.ndarray:
    """A smooth tone, so a jump cut shows up as one large sample step."""
    times = np.arange(70 * sample_rate, dtype=np.float32) / sample_rate
    return (0.2 * np.sin(2.0 * np.pi * (80.0 + index * 15.0) * times)).astype(np.float32)


def _downbeat_clicks(sample_rate: int) -> np.ndarray:
    """One impulse on each downbeat."""
    audio = np.zeros(70 * sample_rate, dtype=np.float32)
    for step in range(34):
        audio[int(step * 2.0 * sample_rate)] = 0.8
    return audio


def _ready(sample_rate: int, tone) -> tuple[LivePlayer, object]:
    """A player paused on the first song, half a second in, with the waveform loaded."""
    songs = [_song(index) for index in range(2)]
    player = LivePlayer(
        songs,
        seed=1,
        sample_rate=sample_rate,
        audio_for={song.song_id: tone(index, sample_rate) for index, song in enumerate(songs)},
    )
    first = player.planner.next_play()
    assert first is not None
    player._current = first
    window = player._window(first, fade_in=0.0)
    player.timeline.write(window)
    player._place(first, window, 0)
    return player, first


def _assert_no_step(audio: np.ndarray) -> None:
    """No sample jumps away from its neighbours. A crossfade stays close to them."""
    diff = np.abs(np.diff(audio.astype(np.float64)))
    for index in range(1, diff.size - 1):
        left = diff[max(0, index - 16) : index]
        right = diff[index + 1 : index + 17]
        neighbours = np.concatenate((left, right))
        typical = float(np.median(neighbours)) if neighbours.size else 0.0
        assert float(diff[index]) <= typical * 8.0 + 0.05


def _cluster(peaks: np.ndarray) -> list[int]:
    """One index per run of neighbouring peak samples."""
    hits: list[int] = []
    previous = -100
    for peak in peaks:
        if int(peak) - previous > 40:
            hits.append(int(peak))
        previous = int(peak)
    return hits


def _longest_run(mask: np.ndarray) -> int:
    """The longest streak of True values."""
    longest = 0
    run = 0
    for value in mask:
        if value:
            run += 1
            longest = max(longest, run)
        else:
            run = 0
    return longest
