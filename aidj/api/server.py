"""The control API. It runs in the same process as the live player."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from aidj.api.updates import diff_update
from aidj.config import project_root
from aidj.live.player import LivePlayer
from aidj.session.playlist import load_playlist


class PathBody(BaseModel):
    """A playlist or a song on disk."""

    path: str


class JoinPolicyBody(BaseModel):
    """Which join lengths the next plan should use."""

    policy: Literal["fixed_10_15", "by_move"]


class MoodBody(BaseModel):
    """How energetic the next songs should feel, from 0 to 1."""

    energy: float = Field(ge=0.0, le=1.0)


class LoopBody(BaseModel):
    """Whether the set keeps starting new rounds."""

    enabled: bool | None = None


class SongIdBody(BaseModel):
    """The song the listener wants to mix in now."""

    song_id: str


class StemBody(BaseModel):
    """Whether the stem job should run, wait, or stay off."""

    mode: Literal["auto", "running", "paused", "off"]


class RateBody(BaseModel):
    """A score and tags for the transition that just played."""

    rating: int = Field(ge=1, le=5)
    tags: list[str] = Field(default_factory=list)


def create_app(player: LivePlayer) -> FastAPI:
    """Routes that read and steer ``player``. The audio callback stays untouched."""
    app = FastAPI(title="AI Live DJ")
    page = project_root() / "ui" / "index.html"

    @app.get("/")
    def home() -> FileResponse:
        """The control page."""
        return FileResponse(page)

    @app.get("/state")
    def state() -> dict[str, object]:
        """Now playing, the next song, and the queue."""
        return player.snapshot()

    @app.post("/play")
    def play() -> dict[str, object]:
        """Start the set, or resume after a pause."""
        player.ensure_started()
        return player.snapshot()

    @app.post("/pause")
    def pause() -> dict[str, object]:
        """Hold the playhead. The buffer stays where it is."""
        player.controls.pause()
        _emit("user.action", action="pause")
        return player.snapshot()

    @app.post("/play-next")
    def play_next_now(body: SongIdBody) -> dict[str, object]:
        """Mix this song in at the playhead."""
        player.play_now(body.song_id)
        return player.snapshot()

    @app.post("/skip")
    def skip() -> dict[str, object]:
        """Jump toward the next song."""
        player.controls.request_skip()
        _emit("user.action", action="skip")
        return player.snapshot()

    @app.post("/stop")
    def stop() -> dict[str, object]:
        """Fade out."""
        player.controls.request_stop()
        _emit("user.action", action="stop")
        return player.snapshot()

    @app.post("/loop")
    def loop(body: LoopBody | None = None) -> dict[str, object]:
        """Turn looping on or off. With no body, the current value flips."""
        if body is None or body.enabled is None:
            enabled = not player.controls.loop
        else:
            enabled = body.enabled
        player.controls.set_loop(enabled)
        _emit("user.action", action="loop", enabled=enabled)
        return player.snapshot()

    @app.post("/join-policy")
    def join_policy(body: JoinPolicyBody) -> dict[str, object]:
        """Use this length policy on the next planned join."""
        player.set_join_policy(body.policy)
        return player.snapshot()

    @app.post("/mood")
    def mood(body: MoodBody) -> dict[str, object]:
        """Aim the next choices at this energy."""
        player.planner.set_energy(body.energy)
        _emit("user.action", action="mood", energy=body.energy)
        return player.snapshot()

    @app.post("/playlist")
    def playlist(body: PathBody) -> dict[str, object]:
        """Load a folder or a list, and keep songs that are already ready."""
        player.playlist_path = body.path
        source = Path(body.path)
        if not source.exists():
            player._warn(f"playlist not found: {body.path}")
            return player.snapshot()
        for path in load_playlist(source):
            player.accept_file(path)
        return player.snapshot()

    @app.post("/songs")
    def songs(body: PathBody) -> dict[str, object]:
        """Add one file. A ready song mixes next. A new file is analyzed first."""
        player.accept_file(Path(body.path))
        _emit("user.action", action="add_song", path=body.path)
        return player.snapshot()

    @app.post("/stems")
    def stems(body: StemBody) -> dict[str, object]:
        """Set the stem job to running, paused, off, or the automatic default."""
        if player.stem_queue is None:
            player._warn("stem job is not running")
            return player.snapshot()
        old = player.stem_queue.mode
        player.stem_queue.set_mode(body.mode)
        _emit("config.changed", key="stem_mode", old=old, new=body.mode, source="page")
        return player.snapshot()

    @app.post("/rate")
    def rate(body: RateBody) -> dict[str, object]:
        """Store a 1–5 rating and any tags for the last transition."""
        player.submit_rating(body.rating, body.tags)
        return player.snapshot()

    @app.websocket("/ws")
    async def ws(socket: WebSocket) -> None:
        """Push a full snapshot, then only changes, twice a second."""
        await socket.accept()
        previous: dict[str, object] | None = None
        try:
            while True:
                current = player.snapshot()
                await socket.send_json(diff_update(previous, current))
                previous = current
                await _sleep()
        except WebSocketDisconnect:
            return

    return app


def _emit(name: str, **data: object) -> None:
    """Queue one event. A logging failure does not change the response."""
    try:
        from aidj.logs.writer import emit

        emit(name, **data)
    except Exception:
        return


async def _sleep() -> None:
    """Wait half a second between state pushes."""
    import asyncio

    await asyncio.sleep(0.5)


