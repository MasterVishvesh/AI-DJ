"""Talk to a local Ollama server. The DJ still plays when this is missing."""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen2.5:3b"
_TIMEOUT_SECONDS = 90.0
_REPLY_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": [
                "reply",
                "skip",
                "pause",
                "play",
                "mute",
                "unmute",
                "set_energy",
                "play_next",
                "set_blend",
                "explain",
                "rate",
            ],
        },
        "reply": {"type": "string"},
        "song": {"type": "string"},
        "mode": {"type": "string"},
        "energy": {"type": "number"},
        "rating": {"type": "integer"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "note": {"type": "string"},
    },
    "required": ["action", "reply"],
}
ANSWER_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {"reply": {"type": "string"}},
    "required": ["reply"],
}


def ollama_status(
    *,
    base_url: str = DEFAULT_URL,
    model: str = DEFAULT_MODEL,
) -> dict[str, object]:
    """Whether Ollama is reachable and the chosen model is present."""
    try:
        payload = _get_json(f"{base_url.rstrip('/')}/api/tags", timeout=2.0)
    except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        logger.info("ollama is not reachable: %s", exc)
        return {"available": False, "model": model, "models": []}
    names = [
        str(item.get("name", "")) for item in payload.get("models", []) if isinstance(item, dict)
    ]
    present = any(name == model or name.startswith(f"{model}:") for name in names)
    return {"available": present, "model": model, "models": names}


def ask_ollama(
    messages: list[dict[str, str]],
    *,
    base_url: str = DEFAULT_URL,
    model: str = DEFAULT_MODEL,
    timeout: float = _TIMEOUT_SECONDS,
    schema: dict[str, object] | None = None,
) -> str:
    """Send one chat turn and return the model text. Raises OSError on failure."""
    body = {
        "model": model,
        "stream": False,
        "format": schema or _REPLY_SCHEMA,
        "messages": messages,
        "keep_alive": "30m",
        "options": {"temperature": 0.1, "num_predict": 240 if schema else 160},
    }
    payload = _post_json(f"{base_url.rstrip('/')}/api/chat", body, timeout=timeout)
    message = payload.get("message")
    if isinstance(message, dict):
        return str(message.get("content") or "")
    return str(payload.get("response") or "")


def _get_json(url: str, *, timeout: float) -> dict[str, Any]:
    """GET one JSON object."""
    request = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        loaded = json.loads(response.read().decode("utf-8"))
    if not isinstance(loaded, dict):
        raise json.JSONDecodeError("expected object", "", 0)
    return loaded


def _post_json(url: str, body: dict[str, object], *, timeout: float) -> dict[str, Any]:
    """POST one JSON object and read a JSON object back."""
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        loaded = json.loads(response.read().decode("utf-8"))
    if not isinstance(loaded, dict):
        raise json.JSONDecodeError("expected object", "", 0)
    return loaded
