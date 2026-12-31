"""Every control endpoint and the live state socket."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from aidj.api.server import create_app
from aidj.live.player import LivePlayer
from aidj.schemas import SongProfile, TimeSpan


def _song(index: int) -> SongProfile:
    """A short ready song the page can name."""
    return SongProfile(
        song_id=f"api-{index}",
        file_path=f"api-{index}.wav",
        file_hash=f"api-hash-{index}",
        duration=70.0,
        bpm=120.0,
        grid_bpm=120.0,
        downbeat_times=[step * 2.0 for step in range(34)],
        phrase_boundaries=[0.0, 16.0, 32.0, 48.0],
        grid_reliable_regions=[TimeSpan(start=0.0, end=70.0, local_bpm=120.0)],
        embedding=[1.0 if slot == index else 0.0 for slot in range(8)],
        status="ready_fast",
    )


def _player() -> LivePlayer:
    """Two songs and silent waveforms, so the test never opens a speaker."""
    songs = [_song(0), _song(1)]
    tone = np.zeros(70 * 8000, dtype=np.float32)
    return LivePlayer(
        songs,
        seed=1,
        sample_rate=8000,
        audio_for={song.song_id: tone for song in songs},
    )


def test_controls_and_the_page(tmp_path: Path) -> None:
    """Play, pause, skip, stop, loop, mood, rate, and a missing song all answer."""
    player = _player()
    client = TestClient(create_app(player))
    page = client.get("/")
    assert page.status_code == 200
    assert "Now playing" in page.text
    assert "Up next" in page.text
    assert "Add Tracks" in page.text
    assert "Add Songs" in page.text
    assert "playlist-input" not in page.text
    assert "System health" in page.text
    assert "Save Rating" in page.text
    assert "By move" in page.text
    assert "10—15s" in page.text
    assert "Search in queue" in page.text
    assert "Last mix" in page.text
    assert "Mix samples" in page.text
    assert "Chat" in page.text
    assert "Waiting for the reply" in page.text or "chat-log" in page.text
    assert "notice_id" in page.text
    assert "seenNoticeId" in page.text

    started = client.post("/play")
    assert started.status_code == 200
    assert started.json()["playing"] is True
    seen = started.json()
    for _ in range(40):
        if seen.get("now"):
            break
        time.sleep(0.05)
        seen = client.get("/state").json()
    assert seen["now"]["title"] == "api-0.wav"

    assert client.post("/pause").json()["paused"] is True
    assert client.post("/play").json()["paused"] is False
    assert client.post("/mute", json={"enabled": True}).json()["muted"] is True
    assert client.post("/mute", json={"enabled": False}).json()["muted"] is False
    assert client.get("/state").json()["muted"] is False
    for _ in range(40):
        if client.get("/state").json().get("look_ahead", 0) >= 1.0:
            break
        time.sleep(0.05)
    jumped = client.post("/seek", json={"position": 5.0})
    assert jumped.status_code == 200
    assert jumped.json()["position"] >= 4.5
    stepped = client.post("/seek", json={"delta": 10.0})
    assert stepped.status_code == 200
    assert stepped.json()["position"] >= 14.0
    assert client.post("/seek", json={}).status_code == 422
    early = client.post("/rate", json={"rating": 4, "tags": ["smooth_beats"]})
    assert early.status_code == 200
    assert early.json()["warnings"]
    assert "Not saved yet" in early.json()["notice"]
    assert client.post("/skip").status_code == 200
    assert client.post("/loop", json={"enabled": False}).json()["loop"] is False
    assert client.post("/mood", json={"energy": 0.2}).json()["energy"] == 0.2
    assert client.get("/state").json()["join_policy"] == "by_move"
    switched = client.post("/join-policy", json={"policy": "by_move"})
    assert switched.status_code == 200
    assert switched.json()["join_policy"] == "by_move"
    assert client.post("/join-policy", json={"policy": "nope"}).status_code == 422

    missing = tmp_path / "no-such.wav"
    added = client.post("/songs", json={"path": str(missing)})
    assert added.status_code == 200
    assert any(item["status"] == "failed" for item in added.json()["queue"])

    drop = tmp_path / "drops"
    drop.mkdir()
    player.playlist_path = str(drop)
    uploaded = client.post(
        "/songs/upload",
        files=[("files", ("browse-me.wav", b"RIFF....WAVE", "audio/wav"))],
    )
    assert uploaded.status_code == 200
    assert (drop / "browse-me.wav").is_file()
    assert any(
        "browse-me.wav" in str(item.get("title", "")) or item.get("status") == "analyzing"
        for item in uploaded.json()["queue"]
    )

    stopped = client.post("/stop")
    assert stopped.json()["stopped"] is True
    continued = client.post("/play")
    assert continued.json()["stopped"] is False
    assert continued.json()["playing"] is True

    with client.websocket_connect("/ws") as socket:
        payload = socket.receive_json()
        assert "now" in payload
        assert "queue" in payload


def test_subfolder_songs_join_only_after_add(tmp_path: Path) -> None:
    """A nested song stays out of the set until the page adds it for this session."""
    import soundfile

    folder = tmp_path / "playlist"
    nested = folder / "haryanvi"
    nested.mkdir(parents=True)
    top = folder / "top.wav"
    inner = nested / "inner.wav"
    soundfile.write(top, np.zeros(800, dtype=np.float32), 8000)
    soundfile.write(inner, np.ones(800, dtype=np.float32), 8000)
    player = _player()
    player.playlist_path = str(folder)
    client = TestClient(create_app(player))
    listed = client.get("/library/subfolders").json()
    assert listed["folders"] == ["haryanvi"]
    assert listed["songs"][0]["title"] == "inner.wav"
    assert listed["songs"][0]["in_session"] is False
    before = {item.get("title") for item in client.get("/state").json()["queue"]}
    assert "inner.wav" not in before
    added = client.post("/songs/add-session", json={"paths": [str(inner)]})
    assert added.status_code == 200
    titles = {item.get("title") for item in added.json()["queue"]}
    assert "inner.wav" in titles or any(
        item.get("status") == "analyzing" and "inner.wav" in str(item.get("title", ""))
        for item in added.json()["queue"]
    )


def _write_song(path: Path, level: float) -> Path:
    """A tiny distinct audio file."""
    import soundfile

    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(path, np.full(800, level, dtype=np.float32), 8000)
    return path


def test_loading_a_playlist_replaces_the_queue(tmp_path: Path, monkeypatch) -> None:
    """The chosen folder becomes the whole queue and supplies the next song."""
    from aidj.api import picker
    from aidj.ingest.loader import compute_file_hash
    from aidj.live import player as player_module

    folder = tmp_path / "fresh"
    first = _write_song(folder / "one.wav", 0.1)
    second = _write_song(folder / "two.wav", 0.2)
    _write_song(folder / "three.wav", 0.3)
    known = {}
    for index, path in ((4, first), (5, second)):
        digest = compute_file_hash(path)
        known[digest] = _song(index).model_copy(
            update={"file_path": str(path), "file_hash": digest}
        )
    monkeypatch.setattr(player_module, "get_profile_by_hash", known.get)
    monkeypatch.setattr(picker, "pick", lambda kind, start="": [str(folder)])

    player = _player()
    player.playlist_path = str(tmp_path)
    player._current = player.planner.next_play()
    player._upcoming = player.planner.next_play()
    playing = player._current.song_id
    client = TestClient(create_app(player))

    state = client.post("/playlist/pick", json={"kind": "folder"}).json()
    assert state["playlist"] == str(folder)
    assert {item["title"] for item in state["queue"]} == {"one.wav", "two.wav", "three.wav"}
    assert player._current.song_id == playing
    assert playing in player.library
    assert player._upcoming is not None
    assert player._upcoming.song_id in {"api-4", "api-5"}
    assert {song.song_id for song in player.planner.library} == {"api-4", "api-5"}
    for _ in range(6):
        assert player.planner.next_play().song_id in {"api-4", "api-5"}

    player.note_ready(_song(6).model_copy(update={"file_path": str(first)}))
    assert "api-6" not in {item["song_id"] for item in player.snapshot()["queue"]}


def test_empty_or_cancelled_playlist_keeps_the_queue(tmp_path: Path, monkeypatch) -> None:
    """An empty folder or a cancelled dialog leaves the current list alone."""
    from aidj.api import picker

    player = _player()
    player.playlist_path = "before"
    client = TestClient(create_app(player))
    monkeypatch.setattr(picker, "pick", lambda kind, start="": [])
    assert client.post("/playlist/pick", json={"kind": "folder"}).json()["playlist"] == "before"
    empty = tmp_path / "empty"
    empty.mkdir()
    state = client.post("/playlist", json={"path": str(empty)}).json()
    assert state["playlist"] == "before"
    assert len(state["queue"]) == 2


def test_add_songs_takes_files_from_any_folder(tmp_path: Path, monkeypatch) -> None:
    """Songs picked outside the playlist folder join the queue in place."""
    from aidj.api import picker

    folder = tmp_path / "playlist"
    folder.mkdir()
    elsewhere = _write_song(tmp_path / "other" / "far.wav", 0.4)
    monkeypatch.setattr(picker, "pick", lambda kind, start="": [str(elsewhere)])
    player = _player()
    player.playlist_path = str(folder)
    client = TestClient(create_app(player))
    state = client.post("/songs/pick").json()
    titles = {item["title"] for item in state["queue"]}
    assert {"api-0.wav", "api-1.wav", "far.wav"} <= titles
    assert not list(folder.iterdir())
