"""Chat commands, feedback labels, and the fallback when Ollama is missing."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from aidj.api.server import create_app
from aidj.chat.history import chat_history, clear_history
from aidj.chat.intent import keyword_command, normalize_command, parse_model_json
from aidj.chat.service import confirm_chat, handle_chat
from aidj.live.player import LivePlayer
from aidj.schemas import SongProfile, TimeSpan


def _song(index: int, title: str) -> SongProfile:
    """A short ready song the chat can name."""
    return SongProfile(
        song_id=f"chat-{index}",
        file_path=title,
        file_hash=f"chat-hash-{index}",
        duration=70.0,
        bpm=120.0,
        grid_bpm=120.0,
        downbeat_times=[step * 2.0 for step in range(34)],
        phrase_boundaries=[0.0, 16.0, 32.0, 48.0],
        grid_reliable_regions=[TimeSpan(start=0.0, end=70.0, local_bpm=120.0)],
        embedding=[1.0 if slot == index else 0.0 for slot in range(8)],
        status="ready_fast",
    )


def setup_function() -> None:
    """Each chat test starts with an empty history."""
    clear_history()


def _player() -> LivePlayer:
    """Two named songs and silent waveforms."""
    songs = [_song(0, "alpha.wav"), _song(1, "Gori Nache.wav")]
    tone = np.zeros(70 * 8000, dtype=np.float32)
    return LivePlayer(
        songs,
        seed=1,
        sample_rate=8000,
        audio_for={song.song_id: tone for song in songs},
    )


def test_keyword_skip_and_energy() -> None:
    """Plain words become skip and energy commands without a model."""
    skip = keyword_command("skip")
    assert skip is not None
    assert skip["action"] == "skip"
    energy = keyword_command("keep it calmer")
    assert energy is not None
    assert energy["action"] == "set_energy"
    assert energy["energy"] == 0.25


def test_feedback_words_become_rating_tags() -> None:
    """A mix comment becomes a score and the matching tags."""
    command = keyword_command("the beats were off and the vocals crashed")
    assert command is not None
    assert command["action"] == "rate"
    assert "beats_off" in command["tags"]
    assert "vocals_clash" in command["tags"]


def test_model_json_can_be_fenced() -> None:
    """A fenced JSON reply still yields a command object."""
    payload = parse_model_json('```json\n{"action": "pause", "reply": "Paused."}\n```')
    assert payload is not None
    assert payload["action"] == "pause"


def test_set_mode_alias_becomes_blend() -> None:
    """A 3B reply that says set_mode still changes the blend."""
    command = normalize_command({"action": "set_mode", "mode": "classic"})
    assert command is not None
    assert command["action"] == "set_blend"
    assert command["mode"] == "classic"


def test_chat_skip_and_play_next() -> None:
    """Chat can skip and can pick a named queue song."""
    player = _player()
    skipped = handle_chat(player, "skip")
    assert skipped["action"] == "skip"
    chosen = handle_chat(player, "play Gori Nache next")
    assert chosen["action"] == "play_next"
    assert "Gori Nache" in str(chosen["reply"])


def test_chat_uses_model_when_keywords_are_unsure() -> None:
    """An unclear sentence is sent to the model, then applied."""
    player = _player()

    def _ask(_messages: list[dict[str, str]]) -> str:
        return '{"action": "set_blend", "mode": "classic", "reply": "Classic moves on."}'

    result = handle_chat(player, "switch the mixer style please", ask=_ask)
    assert result["action"] == "confirm"
    assert result["source"] == "model"
    assert player.planner.simple_mode is True
    done = confirm_chat(player, str(result["pending"]), True)
    assert done["action"] == "set_blend"
    assert player.planner.simple_mode is False


def test_cancelled_model_action_changes_nothing() -> None:
    """Declining a proposed action leaves the player as it was."""
    player = _player()

    def _ask(_messages: list[dict[str, str]]) -> str:
        """Propose classic mode."""
        return '{"action": "set_blend", "mode": "classic", "reply": "Classic on."}'

    result = handle_chat(player, "switch the mixer style please", ask=_ask)
    confirm_chat(player, str(result["pending"]), False)
    assert player.planner.simple_mode is True


def test_code_change_is_only_described() -> None:
    """A request to edit code gets a description and no command."""

    def _ask(_messages: list[dict[str, str]]) -> str:
        """Suggest a change."""
        return '{"reply": "You could raise the limit. Do you want to?"}'

    result = handle_chat(_player(), "change the code for energy", ask=_ask)
    assert result["intent"] == "code"
    assert "cannot change its code" in str(result["reply"])


def test_chat_route_picks_model_or_keywords() -> None:
    """The chosen route decides whether the model is asked."""
    player = _player()
    asked: list[str] = []

    def _ask(messages: list[dict[str, str]]) -> str:
        """Answer with an explanation and remember the call."""
        asked.append(messages[-1]["content"])
        return '{"action": "explain", "reply": "A relaxed set."}'

    forced = handle_chat(player, "keep it calmer", ask=_ask, route="model")
    assert forced["source"] == "model"
    assert str(forced["reply"]).startswith("A relaxed set.")
    assert forced["action"] == "explain"
    quick = handle_chat(player, "how does this feel", ask=_ask, route="keywords")
    assert quick["source"] == "keywords"
    assert quick["route"] == "keywords"
    assert asked == ["keep it calmer"]
    assert chat_history()[-1]["route"] == "keywords"


def test_model_does_not_rate_a_question() -> None:
    """A question stays a reply even when the model picks rate."""
    player = _player()

    def _ask(_messages: list[dict[str, str]]) -> str:
        """Return a rating the listener never gave."""
        return '{"action": "rate", "rating": 4, "reply": "It fits well."}'

    result = handle_chat(player, "what do you think of this track", ask=_ask)
    assert result["action"] == "answer"
    assert result["reply"] == "It fits well."


def test_questions_never_run_commands() -> None:
    """Questions are answered and leave the player alone."""
    player = _player()
    before = player.snapshot()["energy"]

    def _ask(messages: list[dict[str, str]]) -> str:
        """Return a command the question path must ignore."""
        assert "action" not in messages[0]["content"]
        return '{"action": "skip", "reply": "Fine."}'

    for text in ("what is next song ?", "is this a party song?", "what is classic mode?"):
        result = handle_chat(player, text, ask=_ask)
        assert result["intent"] == "question"
        assert result["action"] == "answer"
        assert not result["error"]
    assert player.snapshot()["energy"] == before
    assert player.planner.simple_mode is True


def test_polite_request_is_still_a_command() -> None:
    """A polite request runs the command it names."""
    result = handle_chat(_player(), "can you pause?")
    assert result["intent"] == "command"
    assert result["action"] == "pause"


def test_broken_command_keeps_the_model_text() -> None:
    """An incomplete command shows the model's words and changes nothing."""

    def _ask(_messages: list[dict[str, str]]) -> str:
        """Return play_next without a song."""
        return '{"action": "play_next", "reply": "Up next is alpha."}'

    result = handle_chat(_player(), "hello there", ask=_ask)
    assert result["action"] == "reply"
    assert str(result["reply"]).startswith("Up next is alpha.")
    assert result["error"] == "play_next needs a song name"


def test_chat_endpoint_and_status() -> None:
    """The page can ask chat status and send a skip."""
    player = _player()
    client = TestClient(create_app(player))
    status = client.get("/chat/status")
    assert status.status_code == 200
    assert "available" in status.json()
    reply = client.post("/chat", json={"message": "pause"})
    assert reply.status_code == 200
    assert reply.json()["action"] == "pause"
    assert reply.json()["reply"]
    assert reply.json()["source"] == "keywords"
    assert reply.json()["state"]["paused"] is True
    history = client.get("/chat/history")
    assert history.status_code == 200
    assert history.json()["history"][-1]["message"] == "pause"
    assert chat_history()[-1]["reply"]
