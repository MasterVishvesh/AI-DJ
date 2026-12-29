"""Read-only access to run logs, stored songs, ratings, and project files for chat."""

from __future__ import annotations

import csv
import gzip
import json
import logging
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from aidj.chat.questions import short_title
from aidj.config import project_root, settings
from aidj.logs.writer import active

logger = logging.getLogger(__name__)

_BUDGET = 1400
_LOG_FILES = (
    "plays.csv",
    "joins.csv",
    "events.jsonl",
    "app.log",
    "perf.csv",
    "chat.jsonl",
    "chat.md",
    "run_manifest.json",
    "summary.md",
    "report.md",
)
_STOP = {
    "what",
    "which",
    "when",
    "where",
    "does",
    "this",
    "that",
    "with",
    "have",
    "about",
    "tell",
    "show",
    "give",
    "list",
    "from",
    "there",
    "your",
    "please",
    "code",
    "work",
    "works",
    "working",
    "how",
    "the",
    "and",
    "for",
    "are",
    "you",
    "can",
    "song",
    "songs",
    "file",
    "files",
    "project",
    "function",
    "does",
    "into",
    "explain",
    "why",
    "last",
}
_NUMBERS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "fifteen": 15,
    "twenty": 20,
}


@dataclass
class Context:
    """Records picked for one chat message."""

    sources: list[str] = field(default_factory=list)
    sections: list[str] = field(default_factory=list)
    listing: str = ""
    matched: bool = False

    def add(self, source: str, heading: str, lines: list[str]) -> None:
        """Append one titled block of records."""
        if not lines:
            return
        if source not in self.sources:
            self.sources.append(source)
        self.sections.append(heading + ":\n" + "\n".join(lines))

    def text(self, budget: int = _BUDGET) -> str:
        """The records joined and cut to ``budget`` characters."""
        joined = "\n\n".join(self.sections)
        return joined if len(joined) <= budget else joined[:budget].rsplit("\n", 1)[0]


def gather(message: str, snapshot: dict[str, object]) -> Context:
    """Pick the read-only records that help answer ``message``."""
    folded = " ".join(message.casefold().split())
    found = Context()
    try:
        _gather(found, folded, snapshot)
    except (OSError, ValueError, sqlite3.Error, csv.Error) as exc:
        logger.warning("chat context could not be read: %s", exc)
    return found


def _gather(found: Context, folded: str, snapshot: dict[str, object]) -> None:
    """Fill ``found`` from every topic named in ``folded``."""
    runs = _runs()
    run = _chosen_run(runs, folded)
    count = _count(folded, 10)
    named = [name for name in _LOG_FILES if name in folded or name.split(".")[0] + " log" in folded]
    join_id = re.search(r"\bj\d{4}\b", folded)
    if run is not None and join_id:
        found.add(
            f"joins/{join_id.group()}.json",
            f"Join {join_id.group()}",
            _join_detail(run, join_id.group()),
        )
    if run is not None:
        for name in named:
            found.add(name, name, _file_tail(run, name, count))
    if _has(folded, r"\b(past|previous|previously|history|played|earlier|before)\b") and _has(
        folded, r"\b(songs?|tracks?|history|played|music)\b"
    ):
        plays = _past_plays(runs, run, count, snapshot)
        lines = [f"{index}. {title}" for index, title in enumerate(plays, start=1)]
        found.add("plays.csv", "Past songs, newest first", lines)
        if lines and _is_listing(folded):
            found.listing = f"The last {len(lines)} songs played, newest first:\n" + "\n".join(
                lines
            )
    if run is not None and _has(
        folded,
        r"\b(joins?|transitions?|mixes|last mix|previous mix|crossfades?|reliable|beat ?lock)\b",
    ):
        lines = _joins(run, _count(folded, 6))
        found.add("joins.csv", "Recent joins, newest first", lines)
        if lines and _is_listing(folded) and not found.listing:
            found.listing = "Recent joins, newest first:\n" + "\n".join(lines)
    if run is not None and _has(
        folded, r"\b(logs?|events?|warnings?|errors?|problems?|issues?|crash\w*|fail\w*)\b"
    ):
        only_bad = _has(folded, r"\b(warnings?|errors?|problems?|issues?|crash\w*|fail\w*)\b")
        events = _events(run, _count(folded, 10), only_bad=only_bad)
        found.add("events.jsonl", "Recent events, newest first", events)
        app = _app_log(run, 8, only_bad=only_bad)
        found.add("app.log", "Recent app log lines", app)
        if not only_bad:
            found.add("run folder", "Log files in this run", [_run_files(run)])
        if _is_listing(folded) and not found.listing:
            found.listing = found.text(4000)
    if run is not None and _has(
        folded, r"\b(cpu|memory|ram|perf\w*|underruns?|look.?ahead|lag|slow)\b"
    ):
        found.add("perf.csv", "Latest performance", _perf(run))
    if _has(folded, r"\b(ratings?|rated|scores?|feedback|reviews?)\b"):
        lines = _ratings(_count(folded, 8))
        found.add("features.db:transition_log", "Saved ratings, newest first", lines)
        if lines and _is_listing(folded) and not found.listing:
            found.listing = "Saved ratings, newest first:\n" + "\n".join(lines)
    if _has(folded, r"\b(bpm|tempo|key|camelot|database|library|analy\w*)\b"):
        found.add("features.db:songs", "Song details", _song_details(folded, snapshot))
    if _has(folded, r"\b(queue|playlist)\b") and _is_listing(folded):
        queue = snapshot.get("queue")
        titles = (
            [short_title(str(item.get("title") or "")) for item in queue if isinstance(item, dict)]
            if isinstance(queue, list)
            else []
        )
        lines = [f"{index}. {title}" for index, title in enumerate(titles, start=1)]
        found.add("queue", "Queue", lines)
        if lines and not found.listing:
            found.listing = f"{len(lines)} songs in the queue:\n" + "\n".join(lines)
    if _has(folded, r"\b(runs?|sessions?|sets)\b"):
        found.add("data/logs", "Recent runs, newest first", [_run_line(item) for item in runs[:8]])
    if _has(
        folded,
        r"\b(code|source|function|module|class|implement\w*|docs?|readme|plan|file|script|algorithm)\b|\.py\b|\.md\b",
    ):
        for source, snippet in _project_snippets(folded):
            found.add(source, source, [snippet])
    if _has(folded, r"\b(settings?|config\w*|manifest|seed)\b") and run is not None:
        found.add("run_manifest.json", "Run settings", _manifest(run))
    if found.sections and not found.listing and (named or join_id) and _is_listing(folded):
        found.listing = found.text(4000)
    found.matched = bool(found.sections)
    if run is not None and not found.sections:
        plays = _past_plays(runs, run, 5, snapshot)
        found.add("plays.csv", "Past songs, newest first", plays)
        found.add("joins.csv", "Latest joins", _joins(run, 2))
    chat = _recent_chat(run)
    if chat and "chat.jsonl" not in found.sources:
        found.sources.append("chat.jsonl")
        found.sections.insert(0, "Earlier chat:\n" + "\n".join(chat))


def _has(text: str, pattern: str) -> bool:
    """Whether ``pattern`` occurs in ``text``."""
    return re.search(pattern, text) is not None


def _is_listing(folded: str) -> bool:
    """Whether the listener wants to see the records themselves."""
    return _has(
        folded,
        r"\b(list|show|give|display|what are|what is in|what's in|which|"
        r"past \d+|last \d+|previous \d+)\b|^what \w+ (have|did)\b",
    )


def _count(folded: str, default: int) -> int:
    """How many records the listener asked for, capped at 30."""
    match = re.search(r"\b(?:past|last|previous|recent|top|latest)\s+(\d+|[a-z]+)\b", folded)
    if match:
        word = match.group(1)
        value = int(word) if word.isdigit() else _NUMBERS.get(word, 0)
        if value:
            return min(value, 30)
    match = re.search(r"\b(\d+)\s+(?:songs|tracks|joins|logs|events|ratings|transitions)\b", folded)
    if match:
        return max(1, min(int(match.group(1)), 30))
    return default


def _runs() -> list[Path]:
    """Run folders, newest first, with the open run leading."""
    current = active()
    base = current.root.parent if current is not None else settings.data_dir / "logs"
    if not base.is_dir():
        return []
    runs = sorted(
        (path for path in base.iterdir() if path.is_dir()), key=lambda p: p.name, reverse=True
    )
    if current is not None and current.root in runs:
        runs.remove(current.root)
        runs.insert(0, current.root)
    return runs


def _chosen_run(runs: list[Path], folded: str) -> Path | None:
    """The run the listener named, the previous one, or the current one."""
    if not runs:
        return None
    match = re.search(r"\d{8}-\d{6}", folded)
    if match:
        for run in runs:
            if run.name.startswith(match.group()):
                return run
    if _has(folded, r"\b(previous|last|earlier) (run|session)\b") and len(runs) > 1:
        return runs[1]
    return runs[0]


def _read(path: Path) -> str:
    """Text of ``path`` or its gzipped copy."""
    if path.is_file():
        return path.read_text(encoding="utf-8", errors="replace")
    packed = path.with_name(path.name + ".gz")
    if packed.is_file():
        with gzip.open(packed, "rt", encoding="utf-8", errors="replace") as handle:
            return handle.read()
    return ""


def _rows(path: Path) -> list[dict[str, str]]:
    """CSV rows of ``path``."""
    text = _read(path)
    return list(csv.DictReader(text.splitlines())) if text else []


def _past_plays(
    runs: list[Path], run: Path | None, count: int, snapshot: dict[str, object]
) -> list[str]:
    """Songs already played, newest first, reaching into earlier runs."""
    if run is None:
        return []
    now = snapshot.get("now")
    now_title = str(now.get("title") or "") if isinstance(now, dict) else ""
    found: list[str] = []
    start = runs.index(run)
    for offset, folder in enumerate(runs[start:]):
        rows = [row for row in _rows(folder / "plays.csv") if row.get("mix_t_start")]
        if offset == 0 and start == 0 and rows and rows[-1].get("title") == now_title:
            rows = rows[:-1]
        for row in reversed(rows):
            title = short_title(row.get("title") or "")
            if offset:
                title += f" (earlier session {folder.name[:15]})"
            found.append(title)
            if len(found) == count:
                return found
    return found


def _joins(run: Path, count: int) -> list[str]:
    """One line per recent join, newest first."""
    lines = []
    for row in reversed(_rows(run / "joins.csv")[-count:]):
        move = (row.get("move") or "").replace("_", " ")
        lines.append(
            f"{row.get('join_id')}: {short_title(row.get('title_a') or '')} -> "
            f"{short_title(row.get('title_b') or '')}, {move}, "
            f"{_num(row.get('length_seconds'))}s, "
            f"beat lock {_num(row.get('beat_lock_median_ms'))} ms, "
            f"reliable {row.get('reliable')}, reason: {row.get('move_reason')}"
        )
    return lines


def _join_detail(run: Path, join_id: str) -> list[str]:
    """A compact view of one join dossier."""
    text = _read(run / "joins" / f"{join_id}.json")
    if not text:
        return [f"{join_id} is not in this run."]
    data = json.loads(text)
    lines = []
    for key, value in data.items():
        if key.startswith("song"):
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            lines.append(f"{key}: {value}")
        elif isinstance(value, dict):
            small = {k: v for k, v in value.items() if isinstance(v, (str, int, float, bool))}
            lines.append(f"{key}: {json.dumps(small, ensure_ascii=False)[:300]}")
    return lines


def _events(run: Path, count: int, *, only_bad: bool) -> list[str]:
    """Recent events, newest first, without the routine look-ahead ticks."""
    lines: list[str] = []
    for raw in reversed(_read(run / "events.jsonl").splitlines()):
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            continue
        name = str(event.get("ev") or "")
        level = str(event.get("lvl") or "INFO")
        bad = (
            level != "INFO"
            or name.startswith(("warn", "error"))
            or name
            in {
                "player.underrun",
                "player.fallback",
                "join.downgraded",
            }
        )
        if (only_bad and not bad) or name == "player.lookahead":
            continue
        data = json.dumps(event.get("data") or {}, ensure_ascii=False)[:140]
        title = short_title(str(event.get("title") or ""))
        stamp = str(event.get("ts") or "")[11:19]
        lines.append(f"{stamp} {name} {title} {data}".replace("  ", " "))
        if len(lines) == count:
            break
    return lines


def _app_log(run: Path, count: int, *, only_bad: bool) -> list[str]:
    """The newest app log lines."""
    lines = _read(run / "app.log").splitlines()
    if not only_bad:
        return [line[11:200] for line in lines[-count:]]
    groups: dict[str, list[str]] = {}
    for line in lines:
        if " WARNING " in line or " ERROR " in line:
            key = line[24:].split(":", 1)[0][:60]
            groups.setdefault(key, []).append(line)
    picked = []
    for items in list(groups.values())[-count:]:
        more = f" (x{len(items)})" if len(items) > 1 else ""
        picked.append(items[-1][11:200] + more)
    return picked


def _perf(run: Path) -> list[str]:
    """The latest performance sample."""
    rows = _rows(run / "perf.csv")
    if not rows:
        return []
    row = rows[-1]
    return [", ".join(f"{key} {value}" for key, value in row.items())]


def _run_files(run: Path) -> str:
    """Names of the files in a run folder."""
    return f"{run.name}: " + ", ".join(sorted(path.name for path in run.iterdir()))


def _run_line(run: Path) -> str:
    """One summary line for a run folder."""
    plays = [row for row in _rows(run / "plays.csv") if row.get("mix_t_start")]
    return f"{run.name}: {len(plays)} songs played"


def _manifest(run: Path) -> list[str]:
    """Seed, mode, and settings from the run manifest."""
    text = _read(run / "run_manifest.json")
    if not text:
        return []
    data = json.loads(text)
    keep = {
        key: data.get(key) for key in ("run_id", "started", "mode", "seed", "playlist", "settings")
    }
    return [json.dumps(keep, ensure_ascii=False)]


def _file_tail(run: Path, name: str, count: int) -> list[str]:
    """The end of one named log file."""
    if name == "plays.csv":
        return [
            f"{row.get('play')}. {short_title(row.get('title') or '')}"
            for row in _rows(run / name)[-count:]
        ]
    if name == "joins.csv":
        return _joins(run, count)
    if name == "events.jsonl":
        return _events(run, count, only_bad=False)
    if name == "run_manifest.json":
        return _manifest(run)
    if name == "chat.jsonl":
        return _recent_chat(run, count)
    lines = _read(run / name).splitlines()
    tail = [line[:200] for line in lines[-count:]]
    if name.endswith(".csv") and len(lines) > count:
        tail.insert(0, lines[0][:200])
    return tail


def _recent_chat(run: Path | None, count: int = 3) -> list[str]:
    """The latest chat turns of this run."""
    if run is None:
        return []
    lines = []
    for raw in _read(run / "chat.jsonl").splitlines()[-count:]:
        try:
            turn = json.loads(raw)
        except json.JSONDecodeError:
            continue
        reply = " ".join(str(turn.get("reply") or "").split())[:120]
        lines.append(f"you: {str(turn.get('message') or '')[:100]} | dj: {reply}")
    return lines


def _database() -> sqlite3.Connection | None:
    """A read-only connection to the song database."""
    path = settings.database_path
    if not path.is_file():
        return None
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


def _song_name(connection: sqlite3.Connection, song_id: str) -> str:
    """Short title for a stored song id."""
    row = connection.execute(
        "SELECT json_extract(profile_json, '$.file_path') FROM songs WHERE song_id = ?", (song_id,)
    ).fetchone()
    return short_title(Path(str(row[0])).name) if row and row[0] else song_id[:8]


def _ratings(count: int) -> list[str]:
    """Saved ratings, newest first."""
    connection = _database()
    if connection is None:
        return []
    try:
        rows = connection.execute(
            "SELECT created_at, from_song, to_song, rating, tags, note FROM transition_log "
            "WHERE rating IS NOT NULL ORDER BY id DESC LIMIT ?",
            (count,),
        ).fetchall()
        return [
            f"{created[:16]} {_song_name(connection, a)} -> {_song_name(connection, b)}: "
            f"{rating}/5 {tags} {note[:100]}".strip()
            for created, a, b, rating, tags, note in rows
        ]
    finally:
        connection.close()


def _song_details(folded: str, snapshot: dict[str, object]) -> list[str]:
    """BPM and key for the named song, or for the current and next songs."""
    connection = _database()
    if connection is None:
        return []
    try:
        rows = connection.execute(
            "SELECT song_id, bpm, camelot_code, json_extract(profile_json, '$.file_path'), "
            "json_extract(profile_json, '$.key') FROM songs"
        ).fetchall()
    finally:
        connection.close()
    words = (
        {word for word in re.findall(r"\w+", folded) if len(word) > 3}
        - _STOP
        - {
            "tempo",
            "camelot",
            "database",
            "library",
            "current",
            "next",
            "playing",
            "analysis",
        }
    )
    ids = {
        str(view.get("song_id"))
        for view in (snapshot.get("now"), snapshot.get("next"))
        if isinstance(view, dict)
    }
    named = [
        row
        for row in rows
        if words & set(re.findall(r"\w+", short_title(Path(str(row[3])).name).casefold()))
    ]
    chosen = named[:4] or [row for row in rows if row[0] in ids]
    lines = [f"{len(rows)} songs are stored in the database."]
    for _id, bpm, camelot, path, key in chosen:
        lines.append(f"{short_title(Path(str(path)).name)}: {_num(bpm)} BPM, key {key} ({camelot})")
    return lines


def _project_snippets(folded: str) -> list[tuple[str, str]]:
    """Up to two read-only excerpts from project code or docs."""
    root = project_root()
    files = [
        root / "README.md",
        *sorted((root / "docs").glob("*.md")),
        *sorted((root / "aidj").rglob("*.py")),
    ]
    files = [path for path in files if path.is_file() and not path.name.startswith("CURSOR_")]
    named = [path for path in files if path.name.casefold() in folded]
    words = [word for word in re.findall(r"[a-z_]{4,}", folded) if word not in _STOP]
    scored: list[tuple[int, Path, list[str], int]] = []
    for path in named or files:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        best, at, total = 0, 0, 0
        for index, line in enumerate(lines):
            low = line.casefold()
            hits = sum(1 for word in words if word in low)
            total += hits
            if hits > best:
                best, at = hits, index
        if total or named:
            scored.append(
                (total + (5 if any(w in path.stem for w in words) else 0), path, lines, at)
            )
    scored.sort(key=lambda item: item[0], reverse=True)
    snippets = []
    for _score, path, lines, at in scored[:2]:
        start = max(0, at - 3)
        kept = [
            line
            for line in lines[start:]
            if not line.startswith(("import ", "from ")) and line.strip()
        ]
        body = "\n".join(kept[:18])[:800]
        snippets.append((path.relative_to(root).as_posix(), body))
    return snippets


def _num(value: object) -> str:
    """A number rounded to one decimal, or a dash."""
    try:
        return f"{float(str(value)):.1f}"
    except ValueError:
        return "-"
