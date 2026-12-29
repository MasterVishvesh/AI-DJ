"""Read one chat message, run a player command, and return a short reply."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from typing import Any

from aidj.chat import pending
from aidj.chat.context import gather
from aidj.chat.history import chat_history, record_turn
from aidj.chat.intent import (
    keyword_command,
    normalize_command,
    parse_model_json,
    system_prompt,
)
from aidj.chat.ollama import (
    ANSWER_SCHEMA,
    DEFAULT_MODEL,
    DEFAULT_URL,
    ask_ollama,
    ollama_status,
)
from aidj.chat.questions import (
    answer_prompt,
    direct_answer,
    is_code_change,
    is_question,
    request_text,
    short_title,
)
from aidj.live.player import LivePlayer

logger = logging.getLogger(__name__)

AskFn = Callable[[list[dict[str, str]]], str]


def chat_status() -> dict[str, object]:
    """Whether the local chat model can be reached."""
    return ollama_status(base_url=DEFAULT_URL, model=DEFAULT_MODEL)


def handle_chat(
    player: LivePlayer,
    message: str,
    *,
    ask: AskFn | None = None,
    route: str = "auto",
) -> dict[str, object]:
    """Answer a question or run a player command, and return the reply plus state.

    ``route`` is ``auto`` (quick commands first), ``model``, or ``keywords``.
    """
    text = message.strip()
    started = time.perf_counter()
    if not text:
        result = _result(player, "Type a command or a note about the last mix.", "reply", "none")
        return _logged(text, result, started=started, route=route)
    if is_code_change(text):
        return _code_request(player, text, ask=ask, route=route, started=started)
    if is_question(text):
        return _answer(player, text, ask=ask, route=route, started=started)
    request = request_text(text)
    command = None if route == "model" else keyword_command(request)
    source = "keywords"
    raw = ""
    error = ""
    prompt = ""
    if command is None and route != "keywords":
        prompt = system_prompt(player.snapshot(), request)
        command, source, raw, error = _from_model(request, prompt, ask=ask)
    if command is None:
        reply = (
            "I could not turn that into a DJ command. "
            "Try skip, pause, play next, energy, or a note about the last mix."
        )
        if route == "keywords":
            reply = "That is not a quick command. Switch to Auto or Always model to ask the model."
        result = _result(player, reply, "reply", source)
    elif source == "model" and command["action"] not in {"reply", "explain"}:
        key = pending.hold(command, text)
        ask_text = f"The model wants to {pending.describe(command)}. Should I do it?"
        result = _result(player, ask_text, "confirm", source)
        result["pending"] = key
    else:
        reply = _apply(player, command, text)
        result = _result(player, reply, str(command["action"]), source)
    return _logged(
        text,
        result,
        raw=raw,
        error=error,
        started=started,
        route=route,
        intent="command",
        prompt=prompt,
    )


def confirm_chat(player: LivePlayer, key: str, approve: bool) -> dict[str, object]:
    """Run or drop the action the model proposed."""
    started = time.perf_counter()
    held = pending.take(key)
    if held is None:
        result = _result(player, "That request is no longer waiting.", "reply", "none")
        return _logged("Confirm", result, started=started, intent="confirm")
    command, original = held
    if approve:
        reply = _apply(player, command, original)
        result = _result(player, reply, str(command["action"]), "confirmed")
        return _logged("Yes, do it", result, started=started, intent="confirm")
    result = _result(player, "Cancelled. Nothing was changed.", "reply", "confirmed")
    return _logged("No, cancel that", result, started=started, intent="confirm")


def _code_request(
    player: LivePlayer,
    text: str,
    *,
    ask: AskFn | None,
    route: str,
    started: float,
) -> dict[str, object]:
    """Describe a requested code change. Chat never edits project files."""
    notice = "I can read the project but cannot change its code or features."
    found = gather(f"code {text}", player.snapshot())
    raw = error = prompt = ""
    source = "keywords"
    reply = notice
    if route != "keywords":
        prompt = (
            answer_prompt(player.snapshot(), found.text(1600))
            + "\nThe listener asks about a code change. Suggest the change in two "
            "sentences and ask whether they want to make it themselves."
        )
        try:
            raw = (ask or _ask_answer)(
                [{"role": "system", "content": prompt}, {"role": "user", "content": text}]
            )
            said = str((parse_model_json(raw) or {}).get("reply") or "").strip()
            source = "model"
            if said:
                reply = f"{notice}\n\n{said}"
        except OSError as exc:
            logger.info("chat model unavailable: %s", exc)
            error = str(exc)
    result = _result(player, reply, "answer", source)
    return _logged(
        text,
        result,
        raw=raw,
        error=error,
        started=started,
        route=route,
        intent="code",
        prompt=prompt,
        sources=found.sources,
    )


def _answer(
    player: LivePlayer,
    text: str,
    *,
    ask: AskFn | None,
    route: str,
    started: float,
) -> dict[str, object]:
    """Answer a question without changing the player."""
    state = player.snapshot()
    known = direct_answer(text, state)
    action = "answer"
    found = gather(text, state)
    if not known and found.listing:
        known = found.listing
    if (
        not known
        and not found.matched
        and re.search(r"\bwhy\b|^explain\b|what happened", text.casefold())
    ):
        known = _explain(player)
        action = "explain"
    raw = ""
    error = ""
    prompt = ""
    source = "keywords"
    reply = known
    if route == "model" or (route == "auto" and not known):
        prompt = answer_prompt(state, found.text())
        talk = ask or _ask_answer
        source = "model"
        try:
            raw = talk(
                [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": text},
                ]
            )
        except OSError as exc:
            logger.info("chat model unavailable: %s", exc)
            error = str(exc)
            fallback = found.text() if found.matched else ""
            reply = known or fallback or "The chat model took too long or is offline."
        else:
            payload = parse_model_json(raw) or {}
            reply = str(payload.get("reply") or "").strip()
            if not reply:
                error = "model reply had no answer text"
                reply = known or "The model did not give an answer. Try asking again."
            elif action == "explain" or found.listing:
                reply = f"{reply}\n\n{known}"
    elif not known:
        reply = (
            found.text()
            if found.matched
            else ("I cannot answer that with quick commands. Switch to Auto to ask the model.")
        )
    result = _result(player, reply, action, source)
    used = found.sources if (source == "model" or found.matched) else []
    if source != "model" and found.listing:
        used = [name for name in used if name != "chat.jsonl"] or used
    return _logged(
        text,
        result,
        raw=raw,
        error=error,
        started=started,
        route=route,
        intent="question",
        prompt=prompt,
        sources=used,
    )


def _from_model(
    text: str,
    prompt: str,
    *,
    ask: AskFn | None,
) -> tuple[dict[str, Any] | None, str, str, str]:
    """Ask Ollama, then fall back to keywords if the model is missing or unclear."""
    talk = ask or _ask_default
    try:
        raw = talk(
            [
                {"role": "system", "content": prompt},
                {"role": "user", "content": text},
            ]
        )
    except OSError as exc:
        logger.info("chat model unavailable: %s", exc)
        fallback = keyword_command(text)
        if fallback is not None:
            return fallback, "keywords", "", str(exc)
        reply = "The chat model took too long or is offline. Try skip, pause, or energy."
        return _reply_only(reply), "model", "", str(exc)
    payload = parse_model_json(raw)
    command = normalize_command(payload)
    if command is None:
        reason = _reject_reason(payload)
        logger.info("chat model reply rejected (%s): %s", reason, raw[:200])
        fallback = keyword_command(text)
        if fallback is not None:
            return fallback, "keywords", raw, reason
        said = str((payload or {}).get("reply") or "").strip()
        if said:
            return _reply_only(f"{said}\n\nNothing was changed."), "model", raw, reason
        return None, "model", raw, reason
    return command, "model", raw, ""


def _reject_reason(payload: dict[str, Any] | None) -> str:
    """Why a model reply could not become a command."""
    if payload is None:
        return "model reply was not JSON"
    action = str(payload.get("action") or "").strip()
    if not action:
        return "model reply had no action"
    if action == "play_next" and not payload.get("song"):
        return "play_next needs a song name"
    if action == "rate":
        return "rate needs a rating or a known tag"
    return f"unknown action {action}"


def _reply_only(reply: str) -> dict[str, Any]:
    """A command that only shows ``reply``."""
    return {"action": "reply", "reply": reply}


def _ask_default(messages: list[dict[str, str]]) -> str:
    """Call the local Ollama model for a command."""
    _require_model()
    return ask_ollama(messages)


def _ask_answer(messages: list[dict[str, str]]) -> str:
    """Call the local Ollama model for a plain answer."""
    _require_model()
    return ask_ollama(messages, schema=ANSWER_SCHEMA)


def _require_model() -> None:
    """Raise OSError when the local model is missing."""
    status = ollama_status()
    if not status["available"]:
        raise OSError("ollama model is not available")


def _apply(player: LivePlayer, command: dict[str, Any], original: str) -> str:
    """Run one validated command on ``player``."""
    action = str(command["action"])
    reply = str(command.get("reply") or "")
    if action == "skip":
        player.controls.request_skip()
        return reply or "Skipping to the next song."
    if action == "pause":
        player.controls.pause()
        return reply or "Paused."
    if action == "play":
        player.ensure_started()
        return reply or "Playing."
    if action == "mute":
        player.set_mute(True)
        return reply or "Muted."
    if action == "unmute":
        player.set_mute(False)
        return reply or "Unmuted."
    if action == "set_energy":
        energy = float(command.get("energy") if command.get("energy") is not None else 0.5)
        player.planner.set_energy(energy)
        return reply or f"Set energy to {energy:.2f}."
    if action == "set_blend":
        mode = str(command.get("mode") or "simple")
        player.planner.simple_mode = mode != "classic"
        label = "classic moves" if mode == "classic" else "simple blends"
        return reply or f"Using {label}."
    if action == "play_next":
        return _play_named(player, str(command.get("song") or ""), reply)
    if action == "explain":
        facts = _explain(player)
        return f"{reply}\n\n{facts}" if reply else facts
    if action == "rate":
        return _rate(player, command, original)
    return reply or "Okay."


def _play_named(player: LivePlayer, query: str, reply: str) -> str:
    """Mix the queue song whose title matches ``query``."""
    match = _find_song(player, query)
    if match is None:
        return f"I could not find {query} in the queue."
    player.play_now(match["song_id"])
    return reply or f"Playing {match['title']} next."


def _find_song(player: LivePlayer, query: str) -> dict[str, str] | None:
    """The unique queue row whose title contains ``query``."""
    needle = query.casefold().strip()
    if not needle:
        return None
    hits: list[dict[str, str]] = []
    for item in player.snapshot().get("queue", []):
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "")
        song_id = str(item.get("song_id") or "")
        if needle in title.casefold() and song_id:
            hits.append({"title": title, "song_id": song_id})
    if len(hits) == 1:
        return hits[0]
    exact = [item for item in hits if item["title"].casefold() == needle]
    if len(exact) == 1:
        return exact[0]
    return None


def _explain(player: LivePlayer) -> str:
    """A short account of the current song, the next song, and the last join."""
    state = player.snapshot()
    now = short_title(_view_title(state.get("now"))) or "nothing"
    nxt = state.get("next")
    next_title = short_title(_view_title(nxt)) or "nothing planned"
    move = ""
    if isinstance(nxt, dict) and nxt.get("move"):
        move = str(nxt["move"]).replace("_", " ")
    lock = state.get("beat_lock_median_ms")
    join = state.get("last_join_seconds")
    parts = [f"Now playing {now}.", f"Up next is {next_title}."]
    if move:
        parts.append(f"The planned join is {move}.")
    if isinstance(join, (int, float)) and join:
        parts.append(f"The last join took {float(join):.1f} seconds to render.")
    if isinstance(lock, (int, float)):
        parts.append(f"Beat lock median is {float(lock):.1f} ms.")
    parts.append("The chooser uses tempo, vibe, energy, and key as soft scores.")
    return " ".join(parts)


def _rate(player: LivePlayer, command: dict[str, Any], original: str) -> str:
    """Save a rating and the listener's words for the last transition."""
    rating = command.get("rating")
    tags = list(command.get("tags") or [])
    note = str(command.get("note") or original)
    if not isinstance(rating, int):
        rating = 4 if "loved_it" in tags or "smooth_beats" in tags else 2
    player.submit_rating(int(rating), tags, note=note)
    if player.notice:
        return player.notice
    return f"Saved rating {rating}."


def _result(
    player: LivePlayer,
    reply: str,
    action: str,
    source: str,
) -> dict[str, object]:
    """Chat payload the page can draw."""
    return {
        "reply": reply,
        "action": action,
        "source": source,
        "model": DEFAULT_MODEL if source == "model" else "",
        "history": chat_history(),
        "state": player.snapshot(),
    }


def _logged(
    message: str,
    result: dict[str, object],
    *,
    started: float,
    raw: str = "",
    error: str = "",
    route: str = "auto",
    intent: str = "",
    prompt: str = "",
    sources: list[str] | None = None,
) -> dict[str, object]:
    """Write the turn, then return the payload with the saved history."""
    record_turn(
        {
            "message": message,
            "route": route,
            "intent": intent,
            "prompt": prompt,
            "sources": sources or [],
            "pending": result.get("pending", ""),
            "reply": result.get("reply"),
            "action": result.get("action"),
            "source": result.get("source"),
            "model": result.get("model"),
            "raw": raw,
            "seconds": time.perf_counter() - started,
            "error": error,
        }
    )
    result["raw"] = raw
    result["error"] = error
    result["route"] = route
    result["intent"] = intent
    result["sources"] = sources or []
    result["pending"] = pending.current()
    result["history"] = chat_history()
    return result


def _view_title(value: object) -> str:
    """Title from a now/next object."""
    if isinstance(value, dict):
        return str(value.get("title") or "")
    return ""
