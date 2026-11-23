"""Queue diffs, the stem switch, and the button acknowledgement."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from aidj.api.server import create_app
from aidj.api.updates import diff_update
from aidj.live.player import LivePlayer
from aidj.schemas import SongProfile
from aidj.session.stem_queue import StemQueue
from tests.test_api import _player


def test_a_later_update_omits_queue_rows_that_did_not_change() -> None:
    """Seventy unchanged songs stay out of the next message."""
    queue = [
        {"song_id": f"song-{index}", "title": f"song {index}", "status": "ready_fast"}
        for index in range(70)
    ]
    first = {"position": 0.0, "queue": queue}
    second = {"position": 1.0, "queue": list(queue)}
    second["queue"][3] = {"song_id": "song-3", "title": "song 3", "status": "ready_full"}
    message = diff_update(first, second)
    assert message["full"] is False
    assert message["position"] == 1.0
    assert "queue" not in message
    assert message["queue_upserts"] == [second["queue"][3]]
    gone = diff_update(second, {"position": 1.0, "queue": second["queue"][:3]})
    assert gone["queue_removed"] == [f"song-{index}" for index in range(3, 70)]


def test_the_socket_sends_the_queue_once() -> None:
    """The first socket message has the queue. The next one does not repeat it."""
    player = _player()
    with TestClient(create_app(player)) as client:
        with client.websocket_connect("/ws") as socket:
            first = socket.receive_json()
            second = socket.receive_json()
    assert first["full"] is True
    assert len(first["queue"]) == 2
    assert second["full"] is False
    assert "queue" not in second
    assert "queue_upserts" not in second


def test_the_stem_switch_is_on_the_page_and_the_player() -> None:
    """Running, paused, and off change the stem job. The page names the acknowledgement."""
    player = _player()
    player.stem_queue = StemQueue([], separate=lambda song: song, workers=1)
    page = Path("ui/index.html").read_text(encoding="utf-8")
    post = page.split("async function post", maxsplit=1)[1]
    assert post.index("working...") < post.index("await fetch")
    assert "Look-ahead" in page
    with TestClient(create_app(player)) as client:
        paused = client.post("/stems", json={"mode": "paused"})
        assert paused.status_code == 200
        assert paused.json()["stem_mode"] == "paused"
        assert client.post("/stems", json={"mode": "off"}).json()["stem_mode"] == "off"
        assert client.post("/stems", json={"mode": "running"}).json()["stem_mode"] == "running"
        assert client.post("/stems", json={"mode": "later"}).status_code == 422


def test_auto_stems_wait_while_a_song_is_playing() -> None:
    """The default runs when the set is idle and waits while it is playing."""
    song = SongProfile(song_id="wait", file_path="wait.wav", file_hash="wait")
    activity = {"state": "playing"}
    seen: list[str] = []
    queue = StemQueue(
        [song],
        separate=lambda item: seen.append(item.song_id),
        activity=lambda: activity["state"],
        workers=1,
    )
    queue.start()
    try:
        assert queue._stop.wait(0.4) is False
        assert seen == []
        assert queue.effective_mode() == "paused"
        activity["state"] = "paused"
        assert queue._stop.wait(1.5) is False
        assert seen == ["wait"]
        queue.set_mode("off")
        assert queue.effective_mode() == "off"
    finally:
        queue.stop()


def test_player_snapshot_has_the_performance_fields() -> None:
    """Look-ahead, CPU, stem mode, and the last join time are on the page state."""
    player: LivePlayer = _player()
    state = player.snapshot()
    assert "look_ahead" in state
    assert "cpu_load" in state
    assert state["last_join_seconds"] == 0.0
    assert state["stem_mode"] == "off"
