"""Read-only chat access to run logs."""

from __future__ import annotations

from pathlib import Path

import pytest

from aidj.chat import context


def _run(base: Path, name: str, titles: list[str]) -> Path:
    """Write a small run folder with played songs."""
    folder = base / name
    folder.mkdir(parents=True)
    rows = ["play,title,mix_t_start"]
    rows += [f"{index},{title}.mp3,{index * 10}" for index, title in enumerate(titles, 1)]
    rows.append(f"{len(titles) + 1},Upcoming.mp3,")
    (folder / "plays.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (folder / "app.log").write_text(
        "2026-12-29 10:00:00,000 WARNING aidj.live.player low buffer\n", encoding="utf-8"
    )
    (folder / "events.jsonl").write_text(
        '{"ts": "2026-12-29T10:00:00", "lvl": "WARNING", "ev": "warn.player", '
        '"data": {"message": "low buffer"}}\n',
        encoding="utf-8",
    )
    return folder


def test_past_songs_reach_into_earlier_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Past songs skip the current and upcoming ones and continue into older runs."""
    older = _run(tmp_path, "20261228-100000-s1", ["Alpha", "Beta"])
    newer = _run(tmp_path, "20261229-100000-s2", ["Gamma", "Delta"])
    monkeypatch.setattr(context, "_runs", lambda: [newer, older])
    found = context.gather(
        "do you have the list of past 3 songs ?", {"now": {"title": "Delta.mp3"}}
    )
    assert found.listing.splitlines()[1:] == [
        "1. Gamma",
        "2. Beta (earlier session 20261228-100000)",
        "3. Alpha (earlier session 20261228-100000)",
    ]
    assert "plays.csv" in found.sources


def test_logs_and_warnings_are_readable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Warnings come from the event and app logs."""
    run = _run(tmp_path, "20261229-100000-s2", ["Gamma"])
    monkeypatch.setattr(context, "_runs", lambda: [run])
    found = context.gather("show the warnings in the logs", {})
    assert {"events.jsonl", "app.log"} <= set(found.sources)
    assert "low buffer" in found.listing
