"""The demo list stays in file order, and READY requires stems and a window."""

from __future__ import annotations

from pathlib import Path

from aidj.schemas import SongProfile, TimeSpan
from aidj.session.playlist import paths_in_file_order
from scripts.check_demo_ready import inspect_song, report_lines


def test_an_m3u_keeps_the_line_order(tmp_path: Path) -> None:
    """Later lines stay later, even when the file names would sort the other way."""
    first = tmp_path / "b song.mp3"
    second = tmp_path / "a song.mp3"
    first.write_bytes(b"1")
    second.write_bytes(b"2")
    playlist = tmp_path / "demo.m3u"
    playlist.write_text(f"{first}\n{second}\n", encoding="utf-8")
    assert paths_in_file_order(playlist) == [first, second]


def test_ready_requires_stems_and_a_window_on_every_song() -> None:
    """READY is the last line only when nothing is missing."""
    ready = report_lines(
        [_row("One", stems=True, windows=True), _row("Two", stems=True, windows=True)]
    )
    assert ready[-1] == "READY"
    blocked = report_lines(
        [
            _row("Needs stems", stems=False, windows=True),
            _row("Needs window", stems=True, windows=False),
        ]
    )
    assert blocked[-1] != "READY"
    assert "Needs stems (stems)" in blocked[-1]
    assert "Needs window (window)" in blocked[-1]


def test_a_short_song_has_no_window_and_a_long_one_does() -> None:
    """The readiness row uses the real window finder."""
    short = inspect_song(_profile("short", 20.0))
    long = inspect_song(_profile("long", 120.0))
    assert short["windows"] is False
    assert long["windows"] is True
    assert short["stems"] is False


def _row(title: str, *, stems: bool, windows: bool) -> dict[str, object]:
    """One printed row, without touching the database."""
    return {
        "title": title,
        "status": "ready_fast",
        "stems": stems,
        "beat_quality": 0.9,
        "usable": True,
        "windows": windows,
    }


def _profile(song_id: str, duration: float) -> SongProfile:
    """A 120 BPM grid long enough, or not, for a window."""
    return SongProfile(
        song_id=song_id,
        file_path=f"{song_id}.wav",
        file_hash=song_id,
        duration=duration,
        bpm=120.0,
        grid_bpm=120.0,
        downbeat_times=[index * 2.0 for index in range(int(duration / 2.0))],
        phrase_boundaries=[0.0],
        grid_reliable_regions=[TimeSpan(start=0.0, end=duration, local_bpm=120.0)],
        status="ready_fast",
        has_usable_grid=True,
        beat_quality=0.9,
    )
