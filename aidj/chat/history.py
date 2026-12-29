"""Keep every chat turn in memory and in the current run log."""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime
from typing import Any

from aidj.logs.writer import active, emit

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_TURNS: list[dict[str, Any]] = []
_LIMIT = 200


def chat_history() -> list[dict[str, Any]]:
    """Recent chat turns, oldest first."""
    with _LOCK:
        return [{key: value for key, value in item.items() if key != "prompt"} for item in _TURNS]


def record_turn(turn: dict[str, Any]) -> dict[str, Any]:
    """Store one chat turn and write it into the open run log."""
    saved = {
        "ts": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "message": str(turn.get("message") or ""),
        "reply": str(turn.get("reply") or ""),
        "action": str(turn.get("action") or ""),
        "source": str(turn.get("source") or ""),
        "route": str(turn.get("route") or "auto"),
        "intent": str(turn.get("intent") or ""),
        "prompt": str(turn.get("prompt") or ""),
        "sources": [str(name) for name in turn.get("sources") or []],
        "pending": str(turn.get("pending") or ""),
        "model": str(turn.get("model") or ""),
        "raw": str(turn.get("raw") or ""),
        "seconds": round(float(turn.get("seconds") or 0.0), 3),
        "error": str(turn.get("error") or ""),
    }
    with _LOCK:
        _TURNS.append(saved)
        del _TURNS[:-_LIMIT]
    _write_run_files(saved)
    try:
        emit(
            "user.chat",
            message=saved["message"],
            reply=saved["reply"],
            action=saved["action"],
            source=saved["source"],
            route=saved["route"],
            intent=saved["intent"],
            sources=saved["sources"],
            model=saved["model"],
            seconds=saved["seconds"],
            error=saved["error"],
        )
    except Exception:
        logger.info("chat event was not written")
    return saved


def clear_history() -> None:
    """Drop in-memory turns. Tests use this between cases."""
    with _LOCK:
        _TURNS.clear()


def _write_run_files(turn: dict[str, Any]) -> None:
    """Append ``chat.jsonl`` and a short ``chat.md`` in the open run folder."""
    run = active()
    if run is None:
        return
    try:
        folder = run.root
        with (folder / "chat.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(turn, ensure_ascii=False) + "\n")
        lines = [
            f"# Chat {run.run_id}",
            "",
        ]
        for item in chat_history():
            kind = f"{item['route']}, {item['intent']}" if item["intent"] else item["route"]
            lines.append(f"- {item['ts']}  you ({kind}): {item['message']}")
            source = item["source"] or "unknown"
            model = f" {item['model']}" if item["model"] else ""
            lines.append(
                f"  dj ({source}{model}, {item['seconds']}s, {item['action']}): {item['reply']}"
            )
            if item["sources"]:
                lines.append(f"  read from: {', '.join(item['sources'])}")
            if item["raw"]:
                lines.append(f"  model raw: {item['raw']}")
            if item["error"]:
                lines.append(f"  error: {item['error']}")
            lines.append("")
        (folder / "chat.md").write_text("\n".join(lines), encoding="utf-8")
    except OSError as exc:
        logger.info("chat log was not written: %s", exc)
