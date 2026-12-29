"""Hold player actions the model proposed until the listener confirms them."""

from __future__ import annotations

import threading
import uuid
from typing import Any

_LOCK = threading.Lock()
_PENDING: dict[str, tuple[dict[str, Any], str]] = {}


def hold(command: dict[str, Any], message: str) -> str:
    """Store ``command`` and return the id used to confirm it."""
    key = uuid.uuid4().hex[:12]
    with _LOCK:
        _PENDING.clear()
        _PENDING[key] = (dict(command), message)
    return key


def take(key: str) -> tuple[dict[str, Any], str] | None:
    """Remove and return the held command for ``key``."""
    with _LOCK:
        return _PENDING.pop(key, None)


def current() -> str:
    """The id still waiting for an answer, or an empty string."""
    with _LOCK:
        return next(iter(_PENDING), "")


def describe(command: dict[str, Any]) -> str:
    """A plain sentence naming what ``command`` would do."""
    action = str(command.get("action") or "")
    if action == "set_energy":
        energy = command.get("energy")
        value = round(float(energy) * 100) if isinstance(energy, (int, float)) else 50
        return f"set energy to {value} out of 100"
    if action == "set_blend":
        return f"switch to {command.get('mode') or 'simple'} blend mode"
    if action == "play_next":
        return f"play {command.get('song')} next"
    if action == "rate":
        tags = ", ".join(str(tag).replace("_", " ") for tag in command.get("tags") or [])
        score = command.get("rating") or "a"
        return f"save rating {score}" + (f" ({tags})" if tags else "")
    return {
        "skip": "skip to the next song",
        "pause": "pause playback",
        "play": "start or resume playback",
        "mute": "mute the sound",
        "unmute": "unmute the sound",
    }.get(action, action)
