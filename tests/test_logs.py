"""Run logs write a folder and never sit on the audio callback."""

from __future__ import annotations

import inspect
import json
import threading
from pathlib import Path

import numpy as np

from aidj.live.player import LivePlayer
from aidj.logs.pack import pack_run
from aidj.logs.report import write_report
from aidj.logs.writer import _retain, finish_run, start_run
from aidj.schemas import SongProfile, TimeSpan
from aidj.session.planner import SetPlanner


def _song(index: int) -> SongProfile:
    """A ready song long enough for one adaptive window."""
    return SongProfile(
        song_id=f"log-{index}",
        file_path=f"log-{index}.wav",
        file_hash=f"hash-{index:04d}",
        duration=180.0,
        bpm=120.0,
        grid_bpm=120.0,
        downbeat_times=[step * 2.0 for step in range(80)],
        phrase_boundaries=[16.0, 32.0, 48.0, 64.0],
        grid_reliable_regions=[TimeSpan(start=0.0, end=160.0, local_bpm=120.0)],
        embedding=[1.0 if slot == index else 0.0 for slot in range(8)],
        camelot_code=f"{index + 1}A",
        key_confidence=0.8,
        energy_curve=[0.4, 0.6, 0.8],
        status="ready_fast",
    )


def _plan(root: Path, mode: str) -> Path:
    """Plan two songs into a run folder and return that folder."""
    run = start_run(mode, seed=1, playlist="playlist", root=root, song_counts={"ready_fast": 2})
    assert run is not None
    try:
        planner = SetPlanner([_song(0), _song(1)], seed=1)
        assert planner.next_play() is not None
        assert planner.next_play() is not None
    finally:
        finish_run("finished")
    return run.root


def test_each_mode_writes_the_folder(tmp_path: Path) -> None:
    """Live, dry-run, and plan-only each leave a manifest, events, and tables."""
    for mode in ("live", "dry-run", "plan-only"):
        folder = _plan(tmp_path / mode, mode)
        manifest = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
        assert manifest["mode"] == mode
        assert manifest["schema_version"] == 1
        assert (folder / "events.jsonl").is_file()
        assert (folder / "plays.csv").is_file()
        assert (folder / "joins.csv").is_file()
        assert (folder / "summary.md").is_file()
        assert list((folder / "joins").glob("*.json"))


def test_every_event_line_has_the_common_fields(tmp_path: Path) -> None:
    """Each line is JSON and carries the shared columns."""
    folder = _plan(tmp_path, "plan-only")
    seen: set[str] = set()
    for line in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        for key in ("v", "ts", "run", "mix_t", "lvl", "ev"):
            assert key in item
        seen.add(item["ev"])
        if item["ev"] == "plan.window":
            assert "entry_point" in item["data"]
            assert "main_start" in item["data"]
        if item["ev"] == "join.planned":
            assert "move" in item["data"]
            assert "seconds" in item["data"]
        if item["ev"] == "plan.candidates":
            assert item["data"]["candidates"]
    assert "run.start" in seen
    assert "run.stop" in seen
    assert "plan.window" in seen
    assert "join.planned" in seen


def test_join_rows_match_the_dossiers(tmp_path: Path) -> None:
    """The flat join table and the JSON dossier describe the same move."""
    folder = _plan(tmp_path, "dry-run")
    import csv

    with (folder / "joins.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    for row in rows:
        path = folder / "joins" / f"{row['join_id']}.json"
        dossier = json.loads(path.read_text(encoding="utf-8"))
        assert dossier["move"] == row["move"]
        assert dossier["join_id"] == row["join_id"]
        assert float(dossier["length_seconds"]) == float(row["length_seconds"])


def test_the_audio_callback_does_not_log() -> None:
    """The callback and the block it copies contain no logging calls."""
    block = inspect.getsource(LivePlayer._output_block)
    assert "logger" not in block
    assert "emit(" not in block
    source = inspect.getsource(LivePlayer.play_device)
    callback = source[source.index("def _callback") : source.index("with sounddevice")]
    assert "logger" not in callback
    assert "emit(" not in callback
    assert "logging" not in callback


def test_a_worker_thread_writes_into_the_open_run(tmp_path: Path) -> None:
    """A thread started after the run opens still records its events."""
    run = start_run("plan-only", seed=4, root=tmp_path)
    assert run is not None

    def _plan() -> None:
        planner = SetPlanner([_song(0), _song(1)], seed=4)
        assert planner.next_play() is not None
        assert planner.next_play() is not None

    def _from_worker() -> None:
        from aidj.logs.writer import emit

        emit("player.lookahead", minimum=1.0, median=2.0)

    worker = threading.Thread(target=_plan, name="log-batch")
    extra = threading.Thread(target=_from_worker, name="log-emit")
    worker.start()
    extra.start()
    worker.join()
    extra.join()
    finish_run("finished")
    text = (run.root / "events.jsonl").read_text(encoding="utf-8")
    assert "plan.window" in text
    assert "join.planned" in text
    assert "player.lookahead" in text
    assert list((run.root / "joins").glob("*.json"))


def test_a_broken_writer_does_not_stop_planning(tmp_path: Path) -> None:
    """A queue that rejects events leaves the next play in place."""
    run = start_run("plan-only", seed=2, root=tmp_path)
    assert run is not None

    class _Broken:
        def put(self, *_args: object, **_kwargs: object) -> None:
            raise RuntimeError("disk full")

    run._queue = _Broken()
    try:
        planner = SetPlanner([_song(0), _song(1)], seed=2)
        assert planner.next_play() is not None
    finally:
        finish_run("stopped")


def test_events_rotate_and_old_runs_are_gzipped(tmp_path: Path) -> None:
    """A small rotate limit splits the event file, and retention packs older runs."""
    run = start_run("plan-only", seed=3, root=tmp_path, rotate_bytes=400, keep_runs=20)
    assert run is not None
    try:
        for index in range(30):
            run.event("render.timing", stage="pad", seconds=index, note="x" * 40)
    finally:
        finish_run("finished")
    assert (run.root / "events-001.jsonl").is_file()
    logs = tmp_path / "kept"
    for name in ("20200101-000000-s1", "20200101-000001-s1", "20200101-000002-s1"):
        folder = logs / name
        folder.mkdir(parents=True)
        (folder / "events.jsonl").write_text("{}\n", encoding="utf-8")
    _retain(logs, 2)
    oldest = logs / "20200101-000000-s1"
    assert (oldest / "events.jsonl.gz").is_file()
    assert not (oldest / "events.jsonl").exists()
    assert (logs / "20200101-000002-s1" / "events.jsonl").is_file()


def test_report_and_pack_cover_a_plan(tmp_path: Path) -> None:
    """The report and the zip are written from the run folder."""
    folder = _plan(tmp_path, "plan-only")
    report = write_report(folder)
    packed = pack_run(folder)
    assert report.is_file()
    assert "Risky joins" in report.read_text(encoding="utf-8")
    assert packed.is_file()
    assert packed.stat().st_size > 0


def test_a_short_null_run_writes_a_live_log(tmp_path: Path) -> None:
    """A null-output player uses the same folder as a planned run."""
    sample_rate = 8000
    songs = [_song(0), _song(1)]
    times = np.arange(180 * sample_rate) / sample_rate
    tone = (0.2 * np.sin(2.0 * np.pi * 110.0 * times)).astype(np.float32)
    audio = {song.song_id: tone for song in songs}
    player = LivePlayer(songs, seed=1, sample_rate=sample_rate, audio_for=audio)
    run = start_run(
        "live",
        seed=1,
        playlist="memory",
        root=tmp_path,
        mix_time=lambda: player.consumed_samples / player.sample_rate,
    )
    assert run is not None
    try:
        player.run_null(tmp_path / "null.wav", seconds=0.4, realtime=False)
    finally:
        finish_run("stopped")
    assert (run.root / "run_manifest.json").is_file()
    assert (run.root / "summary.md").is_file()
    text = (run.root / "events.jsonl").read_text(encoding="utf-8")
    assert "run.start" in text
    assert "plan.window" in text
    assert "play.started" in text
    report = write_report(run.root)
    packed = pack_run(run.root)
    assert report.is_file()
    assert packed.is_file()
