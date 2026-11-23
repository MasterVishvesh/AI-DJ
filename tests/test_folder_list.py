"""The folder test lists songs and ignores generated beat-check files."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from test_folder import list_songs, report_path_for, select_songs  # noqa: E402


def test_list_songs_skips_beat_checks_and_reports(tmp_path: Path) -> None:
    """Only source audio is queued. Click tracks and the text report are not."""
    (tmp_path / "one.mp3").write_bytes(b"mp3")
    (tmp_path / "two.wav").write_bytes(b"wav")
    (tmp_path / "one.beat-check.wav").write_bytes(b"wav")
    (tmp_path / "test-report.txt").write_text("report", encoding="utf-8")
    (tmp_path / "one.instrumental.wav").write_bytes(b"wav")
    (tmp_path / "notes.txt").write_text("notes", encoding="utf-8")

    names = [path.name for path in list_songs(tmp_path)]

    assert names == ["one.mp3", "two.wav"]


def test_select_songs_uses_one_based_numbers(tmp_path: Path) -> None:
    """--from and --to count from 1 and include both ends."""
    songs = [tmp_path / name for name in ("a.mp3", "b.mp3", "c.mp3", "d.mp3")]

    chosen = [path.name for path in select_songs(songs, 2, 3)]

    assert chosen == ["b.mp3", "c.mp3"]


def test_select_songs_rejects_a_number_past_the_folder(tmp_path: Path) -> None:
    """A terminal cannot ask for a song number that is not in the folder."""
    songs = [tmp_path / "a.mp3"]

    try:
        select_songs(songs, 1, 3)
    except ValueError as error:
        assert "1 to 1" in str(error)
    else:
        raise AssertionError("expected ValueError")


def test_ranged_runs_get_separate_reports(tmp_path: Path) -> None:
    """Parallel terminals append to different report files."""
    full = report_path_for(tmp_path, 1, 4, 4, ranged=False)
    first = report_path_for(tmp_path, 1, 3, 7, ranged=True)
    second = report_path_for(tmp_path, 4, 6, 7, ranged=True)

    assert full.name == "test-report.txt"
    assert first.name == "test-report-1-to-3.txt"
    assert second.name == "test-report-4-to-6.txt"
