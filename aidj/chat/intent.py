"""Turn a chat sentence into one player command."""

from __future__ import annotations

import json
import re
from typing import Any

from aidj.listening import RATING_TAGS

ACTIONS = (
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
    "reply",
)

_TAG_PHRASES: tuple[tuple[str, str], ...] = (
    ("smooth beats", "smooth_beats"),
    ("beats off", "beats_off"),
    ("beats were off", "beats_off"),
    ("out of sync", "beats_off"),
    ("vocals clash", "vocals_clash"),
    ("vocal clash", "vocals_clash"),
    ("vocals crashed", "vocals_clash"),
    ("cut mid word", "cut_mid_word"),
    ("spoken intro", "spoken_intro_issue"),
    ("mood mismatch", "mood_mismatch"),
    ("vibe shift good", "vibe_shift_good"),
    ("vibe shift bad", "vibe_shift_bad"),
    ("too short", "too_short_to_judge"),
    ("too long", "too_long"),
    ("good exit", "good_exit_point"),
    ("bad exit", "bad_exit_point"),
    ("good entry", "good_entry_point"),
    ("bad entry", "bad_entry_point"),
    ("loved it", "loved_it"),
)


def parse_model_json(text: str) -> dict[str, Any] | None:
    """Read the first JSON object in ``text``. Fenced replies are accepted."""
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?", "", raw).strip()
        raw = re.sub(r"```$", "", raw).strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        loaded = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None
    return loaded if isinstance(loaded, dict) else None


def normalize_command(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Keep only a known action and clean its fields."""
    if payload is None:
        return None
    action = str(payload.get("action") or "").strip().casefold().replace("-", "_")
    aliases = {
        "resume": "play",
        "continue": "play",
        "next": "skip",
        "calmer": "set_energy",
        "energy": "set_energy",
        "blend": "set_blend",
        "set_mode": "set_blend",
        "mode": "set_blend",
        "classic": "set_blend",
        "why": "explain",
        "rating": "rate",
        "feedback": "rate",
    }
    action = aliases.get(action, action)
    mode = str(payload.get("mode") or "").strip().casefold()
    if action not in ACTIONS and mode in {"simple", "classic"}:
        action = "set_blend"
    if action not in ACTIONS:
        return None
    command: dict[str, Any] = {
        "action": action,
        "reply": str(payload.get("reply") or "").strip(),
        "song": str(payload.get("song") or "").strip(),
        "mode": mode,
        "note": str(payload.get("note") or "").strip(),
        "tags": _clean_tags(payload.get("tags")),
        "energy": _energy_value(payload.get("energy")),
        "rating": _rating_value(payload.get("rating")),
        "muted": payload.get("muted"),
    }
    if action == "set_energy" and command["energy"] is None:
        command["energy"] = 0.3
    if action == "set_blend" and command["mode"] not in {"simple", "classic"}:
        command["mode"] = "simple"
    if action == "rate" and command["rating"] is None and not command["tags"]:
        return None
    if action == "play_next" and not command["song"]:
        return None
    return command


def keyword_command(message: str) -> dict[str, Any] | None:
    """A confident command from plain words, used before or without Ollama."""
    text = " ".join(message.strip().split())
    if not text:
        return None
    folded = text.casefold()
    if folded in {"skip", "next", "skip this", "skip this one", "next song"}:
        return _command("skip", "Skipping to the next song.")
    if folded in {"pause", "hold"}:
        return _command("pause", "Paused.")
    if folded in {"play", "resume", "continue", "start"}:
        return _command("play", "Playing.")
    if folded in {"mute", "silence"}:
        return _command("mute", "Muted.")
    if folded in {"unmute"}:
        return _command("unmute", "Unmuted.")
    if any(word in folded for word in ("why", "explain", "what happened")):
        return _command("explain", "")
    blend = _blend_from_text(folded)
    if blend:
        return _command("set_blend", f"Blend mode is {blend}.", mode=blend)
    energy = _energy_from_text(folded)
    if energy is not None:
        return _command("set_energy", f"Set energy to {energy:.2f}.", energy=energy)
    song = _song_from_text(text)
    if song:
        return _command("play_next", f"Playing {song} next.", song=song)
    rating = _rating_from_text(folded)
    tags = tags_from_text(folded)
    if rating is not None or tags:
        score = rating if rating is not None else (4 if "loved_it" in tags else 2)
        return _command(
            "rate",
            f"Saved rating {score}.",
            rating=score,
            tags=tags,
            note=text,
        )
    return None


def tags_from_text(text: str) -> list[str]:
    """Rating tags named in ``text``."""
    folded = text.casefold()
    found: list[str] = []
    for phrase, tag in _TAG_PHRASES:
        if phrase in folded and tag not in found:
            found.append(tag)
    for tag in RATING_TAGS:
        spoken = tag.replace("_", " ")
        if (tag in folded or spoken in folded) and tag not in found:
            found.append(tag)
    return found


def system_prompt(snapshot: dict[str, object], message: str = "") -> str:
    """Instructions plus a short view of the running set.

    Only queue titles that share a word with ``message`` are listed, so the
    prompt stays short for a CPU model.
    """
    now = _brief(_title(snapshot.get("now")))
    nxt = _brief(_title(snapshot.get("next")))
    titles = _matching_titles(snapshot.get("queue"), message)
    tags = ", ".join(RATING_TAGS)
    prompt = (
        "You control a local DJ. Reply with one JSON object only.\n"
        "Pick a control action only when the listener asks for that change. "
        "Otherwise use reply.\n"
        "Keys: action, reply, song, mode, energy, rating, tags, note.\n"
        "action is one of: skip, pause, play, mute, unmute, set_energy, "
        "play_next, set_blend, explain, rate, reply.\n"
        "set_energy uses energy from 0 to 1. set_blend mode is simple or classic.\n"
        "play_next.song must match a queue title. rate uses rating 1 to 5 and "
        f"tags from: {tags}.\n"
        "Use rate only when the listener gives their own opinion of the last mix. "
        "Use explain when they ask why a song or join was chosen. "
        "Use reply for greetings and general questions.\n"
        "Keep reply to one or two short sentences.\n"
        f"Now playing: {now or 'none'}.\n"
        f"Up next: {nxt or 'none'}.\n"
        f"Energy: {snapshot.get('energy')}. "
        f"Simple mode: {snapshot.get('simple_mode')}. "
        f"Paused: {snapshot.get('paused')}. Muted: {snapshot.get('muted')}."
    )
    if titles:
        prompt += f"\nQueue titles: {'; '.join(titles)}."
    return prompt


def _brief(title: str) -> str:
    """The song name without its extension and trailing credits."""
    name = re.sub(r"\.[A-Za-z0-9]{2,4}$", "", title)
    return re.split(r"\s*[｜|]\s*", name, maxsplit=1)[0].strip()[:48]


def _matching_titles(queue: object, message: str) -> list[str]:
    """Up to six queue titles that share a word with ``message``."""
    if not isinstance(queue, list):
        return []
    words = {word for word in re.findall(r"\w+", message.casefold()) if len(word) > 2}
    words -= {"the", "play", "next", "song", "please", "and", "this", "that", "now", "set"}
    found: list[str] = []
    for item in queue:
        if not isinstance(item, dict) or not item.get("title"):
            continue
        title = str(item["title"])
        if words & set(re.findall(r"\w+", title.casefold())):
            found.append(title[:48])
        if len(found) == 6:
            break
    return found


def _command(action: str, reply: str, **fields: object) -> dict[str, Any]:
    """Build one normalized command."""
    payload = {"action": action, "reply": reply, **fields}
    command = normalize_command(payload)
    if command is None:
        return {
            "action": "reply",
            "reply": reply,
            "song": "",
            "mode": "",
            "note": "",
            "tags": [],
            "energy": None,
            "rating": None,
            "muted": None,
        }
    return command


def _clean_tags(value: object) -> list[str]:
    """Keep known rating tags only."""
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",")]
    elif isinstance(value, list):
        items = [str(part).strip() for part in value]
    else:
        return []
    allowed = set(RATING_TAGS)
    found: list[str] = []
    for item in items:
        tag = item.casefold().replace(" ", "_")
        if tag in allowed and tag not in found:
            found.append(tag)
    return found


def _energy_value(value: object) -> float | None:
    """Clamp energy to 0..1 when a number is present."""
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return min(1.0, max(0.0, number))


def _rating_value(value: object) -> int | None:
    """A 1 to 5 score, or None."""
    if value is None or value == "":
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    if 1 <= number <= 5:
        return number
    return None


def _energy_from_text(folded: str) -> float | None:
    """Energy from words such as calmer, or from 'energy 0.3'."""
    match = re.search(r"energy\s*(?:to|=|:)?\s*(0(?:\.\d+)?|1(?:\.0+)?)", folded)
    if match:
        return float(match.group(1))
    if any(word in folded for word in ("calmer", "calm down", "lower energy", "chill")):
        return 0.25
    if any(word in folded for word in ("higher energy", "more energy", "party", "pump")):
        return 0.8
    return None


def _blend_from_text(folded: str) -> str:
    """simple or classic when the sentence names a blend mode."""
    if "classic" in folded:
        return "classic"
    if "simple blend" in folded or "simple mode" in folded:
        return "simple"
    return ""


def _song_from_text(text: str) -> str:
    """The song name in 'play X next' or 'play next X'."""
    match = re.search(
        r"play(?:\s+next)?\s+(.+?)(?:\s+next)?$",
        text.strip(),
        flags=re.IGNORECASE,
    )
    if not match:
        return ""
    name = match.group(1).strip(" .?!")
    if name.casefold() in {"", "next", "it", "this", "something", "anything", "music", "a song"}:
        return ""
    return name


def _rating_from_text(folded: str) -> int | None:
    """A score named as '3 stars' or 'rate 4'."""
    match = re.search(r"(?:rate|rating|score)?\s*([1-5])\s*(?:stars?|/5)?", folded)
    if match and any(word in folded for word in ("star", "rate", "rating", "score", "/5")):
        return int(match.group(1))
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    for word, score in words.items():
        if f"{word} star" in folded:
            return score
    return None


def _title(value: object) -> str:
    """Title from a now/next snapshot object."""
    if isinstance(value, dict):
        return str(value.get("title") or "")
    return ""
