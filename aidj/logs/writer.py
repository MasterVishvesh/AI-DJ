"""A background writer for one run folder.

The audio callback never calls this module. Callers hand messages to a queue.
If the disk or the thread fails, the error is swallowed.
"""

from __future__ import annotations

import contextvars
import csv
import gzip
import json
import logging
import os
import queue
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from aidj.config import project_root, settings

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
_KEEP_RUNS = 20
_ROTATE_BYTES = 5 * 1024 * 1024

PLAY_COLUMNS = (
    "play",
    "round",
    "song",
    "title",
    "window_id",
    "entry_type",
    "entry_point",
    "entry_point_clock",
    "main_start",
    "main_start_clock",
    "planned_end",
    "planned_end_clock",
    "exit",
    "exit_clock",
    "solo_seconds",
    "audible_seconds",
    "bars",
    "entry_ratio",
    "exit_ratio",
    "mix_t_start",
    "mix_t_end",
)

JOIN_COLUMNS = (
    "join_id",
    "play_a",
    "play_b",
    "title_a",
    "title_b",
    "song_a",
    "song_b",
    "move",
    "policy",
    "tempo_mode",
    "move_reason",
    "length_reason",
    "length_seconds",
    "length_bars",
    "tempo_ratio",
    "beat_lock_max_ms",
    "beat_lock_median_ms",
    "vocals",
    "match_quality",
    "downgraded_from",
    "downgrade_reason",
    "reliable",
)

_current: contextvars.ContextVar[RunLog | None] = contextvars.ContextVar("aidj_run", default=None)
_shared: RunLog | None = None
_shared_lock = threading.Lock()


def active() -> RunLog | None:
    """The open run. Worker threads see it too; a thread does not copy this on its own."""
    run = _current.get()
    if run is not None:
        return run
    return _shared


def emit(
    name: str,
    *,
    level: str = "INFO",
    play: int | None = None,
    join: str | None = None,
    song: str | None = None,
    title: str | None = None,
    **data: Any,
) -> None:
    """Queue one event. This never raises."""
    run = active()
    if run is None:
        return
    run.event(name, level=level, play=play, join=join, song=song, title=title, **data)


def start_run(
    mode: str,
    *,
    seed: int,
    playlist: str = "",
    song_counts: dict[str, int] | None = None,
    mix_time: Callable[[], float | None] | None = None,
    root: Path | None = None,
    keep_runs: int = _KEEP_RUNS,
    rotate_bytes: int = _ROTATE_BYTES,
) -> RunLog | None:
    """Open ``data/logs/RUN_ID`` and start its writer. None when that fails."""
    try:
        run = RunLog(
            mode,
            seed=seed,
            playlist=playlist,
            song_counts=song_counts or {},
            mix_time=mix_time,
            root=root,
            keep_runs=keep_runs,
            rotate_bytes=rotate_bytes,
        )
        run.open()
    except Exception:
        logger.exception("could not open the run log")
        return None
    global _shared
    _current.set(run)
    with _shared_lock:
        _shared = run
    run.event("run.start", mode=mode, seed=seed, playlist=playlist)
    return run


def finish_run(reason: str = "finished") -> None:
    """Flush the run log and write ``summary.md``. Safe to call twice."""
    run = active()
    if run is None:
        return
    global _shared
    with _shared_lock:
        if _shared is run:
            _shared = None
    _current.set(None)
    try:
        run.event("run.stop", reason=reason)
        run.close(reason)
    except Exception:
        logger.exception("could not finish the run log")


class RunLog:
    """One run folder and the thread that writes it."""

    def __init__(
        self,
        mode: str,
        *,
        seed: int,
        playlist: str,
        song_counts: dict[str, int],
        mix_time: Callable[[], float | None] | None,
        root: Path | None,
        keep_runs: int,
        rotate_bytes: int,
    ) -> None:
        """Remember the run. ``open`` creates the folder."""
        self.mode = mode
        self.seed = seed
        self.playlist = playlist
        self.song_counts = dict(song_counts)
        self.mix_time = mix_time
        self.keep_runs = keep_runs
        self.rotate_bytes = rotate_bytes
        stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
        self.run_id = f"{stamp}-s{seed}"
        base = settings.data_dir / "logs" if root is None else root
        self.root = base / self.run_id
        self.started = _now()
        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._plays: list[dict[str, Any]] = []
        self._joins: list[dict[str, Any]] = []
        self._failed = False

    def open(self) -> None:
        """Create the folder, keep the newest runs, and start the writer."""
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "joins").mkdir(exist_ok=True)
        _retain(self.root.parent, self.keep_runs)
        self._write_manifest(ended="")
        self._thread = threading.Thread(target=self._loop, name="run-log", daemon=True)
        self._thread.start()

    def event(self, name: str, *, level: str = "INFO", **fields: Any) -> None:
        """Queue one JSON line. Playback continues when the queue rejects it."""
        try:
            play = fields.pop("play", None)
            join = fields.pop("join", None)
            song = fields.pop("song", None)
            title = fields.pop("title", None)
            line = {
                "v": SCHEMA_VERSION,
                "ts": _now(),
                "run": self.run_id,
                "mix_t": _mix_time(self.mix_time),
                "lvl": level,
                "ev": name,
            }
            if play is not None:
                line["play"] = play
            if join is not None:
                line["join"] = join
            if song is not None:
                line["song"] = song
            if title is not None:
                line["title"] = title
            if fields:
                line["data"] = fields
            self._queue.put(("event", line))
        except Exception:
            self._failed = True

    def add_play(self, row: dict[str, Any]) -> None:
        """Queue one ``plays.csv`` row."""
        self._put("play", row)

    def add_join(self, row: dict[str, Any], dossier: dict[str, Any]) -> None:
        """Queue one ``joins.csv`` row and its dossier."""
        self._put("join", (row, dossier))

    def update_play(self, play: int, **fields: Any) -> None:
        """Fill mix times on a play row that was planned earlier."""
        self._put("update_play", (play, fields))

    def update_join(self, join_id: str, **fields: Any) -> None:
        """Fill measured fields on a join that was planned earlier."""
        self._put("update_join", (join_id, fields))

    def perf(self, row: dict[str, Any]) -> None:
        """Queue one ``perf.csv`` row."""
        self._put("perf", row)

    def close(self, reason: str) -> None:
        """Ask the writer to flush and wait for it."""
        try:
            self._queue.put(("stop", reason))
            if self._thread is not None:
                self._thread.join(timeout=5)
        except Exception:
            self._failed = True

    def _put(self, kind: str, payload: Any) -> None:
        """Queue one message. A failure is remembered and ignored."""
        try:
            self._queue.put((kind, payload))
        except Exception:
            self._failed = True

    def _loop(self) -> None:
        """Write queued messages until stop. Flush about every 2 seconds."""
        try:
            events = _EventFile(self.root, self.rotate_bytes)
            plays = _Csv(self.root / "plays.csv", PLAY_COLUMNS)
            joins = _Csv(self.root / "joins.csv", JOIN_COLUMNS)
            perf = _Csv(
                self.root / "perf.csv",
                (
                    "mix_t",
                    "look_ahead",
                    "cpu_load",
                    "memory_mb",
                    "underruns",
                    "stem_state",
                    "analysis_queue",
                    "last_join_seconds",
                ),
            )
            while True:
                try:
                    kind, payload = self._queue.get(timeout=2)
                except queue.Empty:
                    events.flush()
                    plays.flush()
                    joins.flush()
                    perf.flush()
                    continue
                if kind == "stop":
                    self._drain(events, plays, joins, perf)
                    self._summary(str(payload))
                    events.close()
                    break
                self._apply(kind, payload, events, plays, joins, perf)
        except Exception:
            self._failed = True
            logger.exception("run log writer stopped")

    def _drain(self, events: _EventFile, plays: _Csv, joins: _Csv, perf: _Csv) -> None:
        """Write messages that were queued before stop."""
        while True:
            try:
                kind, payload = self._queue.get_nowait()
            except queue.Empty:
                break
            if kind == "stop":
                continue
            self._apply(kind, payload, events, plays, joins, perf)
        events.flush()
        plays.flush()
        joins.flush()
        perf.flush()

    def _apply(
        self,
        kind: str,
        payload: Any,
        events: _EventFile,
        plays: _Csv,
        joins: _Csv,
        perf: _Csv,
    ) -> None:
        """Write one queued message."""
        if kind == "event":
            events.write(payload)
            return
        if kind == "play":
            self._plays.append(payload)
            plays.write(payload)
            return
        if kind == "join":
            row, dossier = payload
            self._joins.append(row)
            joins.write(row)
            path = self.root / "joins" / f"{row['join_id']}.json"
            path.write_text(json.dumps(dossier, ensure_ascii=False, indent=2), encoding="utf-8")
            return
        if kind == "update_play":
            number, fields = payload
            self._patch(self._plays, "play", number, fields)
            plays.rewrite(self._plays)
            return
        if kind == "update_join":
            join_id, fields = payload
            self._patch(self._joins, "join_id", join_id, fields)
            joins.rewrite(self._joins)
            self._patch_dossier(join_id, fields)
            return
        if kind == "perf":
            perf.write(payload)

    def _patch(
        self,
        rows: list[dict[str, Any]],
        key: str,
        value: Any,
        fields: dict[str, Any],
    ) -> None:
        """Replace fields on the row whose ``key`` equals ``value``."""
        for row in rows:
            if row.get(key) == value:
                row.update(fields)
                return

    def _patch_dossier(self, join_id: str, fields: dict[str, Any]) -> None:
        """Merge measured fields into the join's JSON file."""
        path = self.root / "joins" / f"{join_id}.json"
        if not path.is_file():
            return
        try:
            dossier = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        dossier.update(fields)
        beats = dossier.get("beats")
        if isinstance(beats, dict):
            if "beat_lock_max_ms" in fields:
                beats["lock_max_ms"] = fields["beat_lock_max_ms"]
            if "beat_lock_median_ms" in fields:
                beats["lock_median_ms"] = fields["beat_lock_median_ms"]
        audio = dossier.get("audio")
        if isinstance(audio, dict):
            for key in ("peak", "rms", "bass_share", "clipped"):
                logged = fields.get(f"audio_{key}")
                if logged is not None:
                    audio[key] = logged
            if "render_seconds" in fields:
                audio["render_seconds"] = fields["render_seconds"]
        path.write_text(json.dumps(dossier, ensure_ascii=False, indent=2), encoding="utf-8")

    def _summary(self, reason: str) -> None:
        """Write ``summary.md`` and the end time in the manifest."""
        warnings = 0
        events_path = self.root / "events.jsonl"
        if events_path.is_file():
            for line in events_path.read_text(encoding="utf-8").splitlines():
                if '"lvl": "WARNING"' in line or '"lvl": "ERROR"' in line:
                    warnings += 1
        text = "\n".join(
            [
                f"# {self.run_id}",
                "",
                f"- mode: {self.mode}",
                f"- seed: {self.seed}",
                f"- started: {self.started}",
                f"- ended: {_now()}",
                f"- reason: {reason}",
                f"- plays: {len(self._plays)}",
                f"- joins: {len(self._joins)}",
                f"- warnings: {warnings}",
                f"- log failure: {self._failed}",
                "",
            ]
        )
        (self.root / "summary.md").write_text(text, encoding="utf-8")
        self._write_manifest(ended=_now())

    def _write_manifest(self, *, ended: str) -> None:
        """Write ``run_manifest.json``."""
        body = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "started": self.started,
            "ended": ended,
            "mode": self.mode,
            "seed": self.seed,
            "command": list(sys.argv),
            "python": sys.version.split()[0],
            "packages": _packages(),
            "git": _git_commit(),
            "cpu_count": os.cpu_count() or 0,
            "memory_mb": round(_memory_mb(), 1),
            "settings": _settings_snapshot(),
            "playlist": self.playlist,
            "song_counts": self.song_counts,
        }
        (self.root / "run_manifest.json").write_text(
            json.dumps(body, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


class _EventFile:
    """``events.jsonl``, rotated at about ``limit`` bytes."""

    def __init__(self, root: Path, limit: int) -> None:
        """Open the first events file."""
        self.root = root
        self.limit = limit
        self.part = 0
        self.bytes = 0
        self._handle = (root / "events.jsonl").open("a", encoding="utf-8")

    def write(self, line: dict[str, Any]) -> None:
        """Append one JSON object."""
        text = json.dumps(line, ensure_ascii=False) + "\n"
        self._handle.write(text)
        self.bytes += len(text.encode("utf-8"))
        if self.bytes >= self.limit:
            self._rotate()

    def flush(self) -> None:
        """Push the buffer to disk."""
        self._handle.flush()

    def close(self) -> None:
        """Close the current file."""
        self._handle.close()

    def _rotate(self) -> None:
        """Move the current file aside and start a new one."""
        self._handle.close()
        self.part += 1
        target = self.root / f"events-{self.part:03d}.jsonl"
        (self.root / "events.jsonl").replace(target)
        self._handle = (self.root / "events.jsonl").open("a", encoding="utf-8")
        self.bytes = 0


class _Csv:
    """A CSV file that can be rewritten after a row is updated."""

    def __init__(self, path: Path, columns: tuple[str, ...]) -> None:
        """Create the file with its header."""
        self.path = path
        self.columns = columns
        self._handle = path.open("w", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(self._handle, fieldnames=list(columns), extrasaction="ignore")
        self._writer.writeheader()

    def write(self, row: dict[str, Any]) -> None:
        """Append one row."""
        self._writer.writerow(row)

    def rewrite(self, rows: list[dict[str, Any]]) -> None:
        """Write the header and every row again."""
        self._handle.close()
        self._handle = self.path.open("w", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(
            self._handle,
            fieldnames=list(self.columns),
            extrasaction="ignore",
        )
        self._writer.writeheader()
        for row in rows:
            self._writer.writerow(row)

    def flush(self) -> None:
        """Push the buffer to disk."""
        self._handle.flush()


def _retain(folder: Path, keep: int) -> None:
    """Gzip ``events`` files in runs older than the newest ``keep``."""
    if not folder.is_dir():
        return
    runs = sorted(path for path in folder.iterdir() if path.is_dir())
    for run in runs[:-keep] if len(runs) > keep else []:
        for path in run.glob("events*.jsonl"):
            _gzip(path)


def _gzip(path: Path) -> None:
    """Replace ``path`` with ``path.gz``."""
    target = path.with_name(path.name + ".gz")
    if target.exists():
        return
    with path.open("rb") as source, gzip.open(target, "wb") as packed:
        shutil.copyfileobj(source, packed)
    path.unlink()


def _now() -> str:
    """ISO time with milliseconds and a time zone."""
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _mix_time(source: Callable[[], float | None] | None) -> float | None:
    """Seconds on the master timeline, or None when nothing is playing."""
    if source is None:
        return None
    try:
        value = source()
    except Exception:
        return None
    if value is None:
        return None
    return round(float(value), 3)


def _settings_snapshot() -> dict[str, Any]:
    """The settings that change how a set is planned, as plain values."""
    names = (
        "join_policy",
        "tempo_mode",
        "length_mode",
        "match_floor",
        "min_solo_seconds",
        "max_solo_seconds",
        "render_channels",
        "move_middle_gap",
        "move_lock_gap",
        "main_start_rule",
        "sample_rate",
    )
    return {name: getattr(settings, name) for name in names}


def _packages() -> dict[str, str]:
    """Versions of the libraries this run imported, when they are installed."""
    import importlib.metadata as metadata

    found = {"python": sys.version.split()[0]}
    for name in ("numpy", "librosa", "soundfile", "fastapi"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def _git_commit() -> str:
    """The short git commit, or an empty string when git is unavailable."""
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=project_root(),
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return output.decode("utf-8", errors="replace").strip()


def _memory_mb() -> float:
    """The process working set, in megabytes."""
    try:
        from aidj.timing import working_set

        return working_set()[0] / (1024 * 1024)
    except Exception:
        return 0.0
