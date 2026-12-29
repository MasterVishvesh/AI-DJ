"""Answer listener questions from the player state. Questions never run commands."""

from __future__ import annotations

import re

_ASK_START = re.compile(
    r"^(what|what's|whats|which|who|whose|when|where|why|how|is|are|was|were|am|"
    r"do|does|did|has|have|had|should|shall|may|might|any)\b"
)
_TELL_START = re.compile(
    r"^(please\s+)?(tell me|show|list|explain|describe|let me know|display|i want to see|"
    r"i want to know|give me (the |a |an )?(list|logs?|history|details|info|summary|report))\b"
)
_CODE_CHANGE = re.compile(
    r"\b(change|edit|modify|rewrite|update|fix|refactor|delete|remove|add|write|patch)\b"
    r".{0,40}\b(code|codebase|source|functionality|feature|function|module|script|\.py)\b"
    r"|\b(code|codebase|functionality)\b.{0,20}\b(change|edit|fix|update)\b"
)


def is_code_change(message: str) -> bool:
    """Whether ``message`` asks to alter the project's code or features."""
    return _CODE_CHANGE.search(" ".join(message.casefold().split())) is not None


_POLITE = re.compile(r"^(can|could|would|will)\s+(you|u|we)\s+(please\s+)?")
_CONTROL = re.compile(
    r"^(skip|pause|play|resume|continue|start|stop|mute|unmute|change|set|switch|"
    r"turn|make|put|add|raise|lower|increase|decrease|rate|use|go|move|keep|give me more)\b"
)


def is_question(message: str) -> bool:
    """Whether ``message`` asks for information rather than for a change."""
    folded = " ".join(message.casefold().split())
    if not folded:
        return False
    polite = _POLITE.match(folded)
    if polite:
        rest = folded[polite.end() :]
        return not _CONTROL.match(rest)
    if _ASK_START.match(folded) or _TELL_START.match(folded):
        return True
    if folded.endswith("?"):
        return not _CONTROL.match(folded)
    return False


def request_text(message: str) -> str:
    """Strip a polite lead-in so ``can you skip?`` reads as ``skip``."""
    text = " ".join(message.split())
    polite = _POLITE.match(text.casefold())
    if polite:
        text = text[polite.end() :]
    text = re.sub(r"^please\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[\s,]*(please)?[\s?.!]*$", "", text, flags=re.IGNORECASE)
    return text or message.strip()


def short_title(title: str) -> str:
    """Drop the file extension and the long credits after a title."""
    name = re.sub(r"\.(mp3|wav|flac|m4a|ogg|aac|opus)$", "", title, flags=re.IGNORECASE)
    head = re.split(r"\s*[｜|]\s*", name, maxsplit=1)[0].strip()
    return head or name


def direct_answer(message: str, snapshot: dict[str, object]) -> str:
    """A factual answer for a common question, or an empty string."""
    folded = " ".join(message.casefold().split())
    facts = _facts(snapshot)
    if re.search(r"\bwhy\b|^explain\b|what happened", folded):
        return ""
    if re.search(r"how many (songs|tracks)|queue (size|length)|number of (songs|tracks)", folded):
        return f"There are {facts['count']} songs in the queue."
    if re.search(r"\b(next|upcoming|coming up|after this)\b", folded) and re.search(
        r"\b(song|track|one|play|playing|what's next|whats next|what is next|up next)\b", folded
    ):
        if not facts["next"]:
            return "No next song is planned yet."
        answer = f"The next song is {facts['next']}."
        if facts["move"]:
            answer += f" It joins with a {facts['move']}."
        return answer
    if re.search(r"\b(now playing|playing now|current (song|track)|this song)\b", folded) and (
        re.match(r"^(what|which|tell me)", folded)
    ):
        return f"Now playing {facts['now']}." if facts["now"] else "Nothing is playing yet."
    if re.match(r"^what('s| is|s)? (song |track )?(is )?playing\b", folded):
        return f"Now playing {facts['now']}." if facts["now"] else "Nothing is playing yet."
    if re.search(r"\benergy\b", folded) and re.match(r"^(what|how)", folded):
        return f"Energy is set to {facts['energy']} out of 100."
    return ""


def answer_prompt(snapshot: dict[str, object], records: str = "") -> str:
    """Instructions for answering a question. No command is requested."""
    facts = _facts(snapshot)
    extra = f"\nRecords from the DJ logs and files:\n{records}" if records else ""
    return (
        "You are the assistant of a local DJ player. Answer the listener's question "
        "in one to three short sentences. Use only the facts below. "
        "If the facts do not say, answer that you do not know. "
        'Reply with JSON {"reply": "..."}.\n'
        f"Now playing: {facts['now'] or 'nothing'}\n"
        f"Next song: {facts['next'] or 'none planned'}\n"
        f"Next join: {facts['move'] or 'none planned'}\n"
        f"Songs in queue: {facts['count']}\n"
        f"Energy: {facts['energy']} out of 100\n"
        f"Blend mode: {facts['blend']}\n"
        f"Playback: {facts['playback']}\n"
        f"Round: {snapshot.get('round', 1)}\n"
        "Song choice uses tempo, vibe, energy, and key as soft scores. "
        "Simple mode uses smooth blends; classic mode uses varied DJ moves. "
        "You can read the project but cannot change its code. If a code change "
        "would help, describe it and ask the listener first." + extra
    )


def _facts(snapshot: dict[str, object]) -> dict[str, str]:
    """Readable values from one player snapshot."""
    now = snapshot.get("now")
    nxt = snapshot.get("next")
    queue = snapshot.get("queue")
    energy = snapshot.get("energy")
    move = str(nxt.get("move") or "") if isinstance(nxt, dict) else ""
    if snapshot.get("stopped"):
        playback = "stopped"
    elif snapshot.get("paused"):
        playback = "paused"
    elif snapshot.get("muted"):
        playback = "muted"
    else:
        playback = "playing" if now else "idle"
    return {
        "now": _title(now),
        "next": _title(nxt),
        "move": move.replace("_", " "),
        "count": str(len(queue) if isinstance(queue, list) else 0),
        "energy": str(round(float(energy) * 100)) if isinstance(energy, (int, float)) else "50",
        "blend": "classic" if snapshot.get("simple_mode") is False else "simple",
        "playback": playback,
    }


def _title(value: object) -> str:
    """Short title from a now/next object."""
    if isinstance(value, dict):
        return short_title(str(value.get("title") or ""))
    return ""
