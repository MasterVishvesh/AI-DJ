"""The control API. It runs in the same process as the live player."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, model_validator

from aidj.api import picker
from aidj.api.updates import diff_update
from aidj.chat import pending
from aidj.chat.history import chat_history
from aidj.chat.service import chat_status, confirm_chat, handle_chat
from aidj.config import project_root
from aidj.live.player import LivePlayer
from aidj.session.playlist import AUDIO_SUFFIXES, subfolder_songs


class PathBody(BaseModel):
    """A playlist or a song on disk."""

    path: str


class PathsBody(BaseModel):
    """One or more song files chosen from a subfolder."""

    paths: list[str]


class PlaylistPickBody(BaseModel):
    """Whether the playlist dialog should choose a folder or a playlist file."""

    kind: Literal["folder", "playlist"] = "folder"


class JoinPolicyBody(BaseModel):
    """Which join lengths the next plan should use."""

    policy: Literal["fixed_10_15", "by_move"]


class MoodBody(BaseModel):
    """How energetic the next songs should feel, from 0 to 1."""

    energy: float = Field(ge=0.0, le=1.0)


class LoopBody(BaseModel):
    """Whether the set keeps starting new rounds."""

    enabled: bool | None = None


class MuteBody(BaseModel):
    """Whether the speakers are silenced while the set keeps moving."""

    enabled: bool | None = None


class SongIdBody(BaseModel):
    """The song the listener wants to mix in now."""

    song_id: str


class StemBody(BaseModel):
    """Whether the stem job should run, wait, or stay off."""

    mode: Literal["auto", "running", "paused", "off"]


class BlendModeBody(BaseModel):
    """Simple blends or the classic multi-move planner."""

    mode: Literal["simple", "classic"]


class RateBody(BaseModel):
    """A score and tags for the transition that just played."""

    rating: int = Field(ge=1, le=5)
    tags: list[str] = Field(default_factory=list)
    note: str = ""


class ChatBody(BaseModel):
    """One listener sentence for the local chat model."""

    message: str
    route: Literal["auto", "model", "keywords"] = "auto"


class ConfirmBody(BaseModel):
    """The listener's answer to an action the model proposed."""

    id: str
    approve: bool


class SeekBody(BaseModel):
    """Scrub inside the song under the playhead."""

    position: float | None = Field(default=None, ge=0.0)
    delta: float | None = None

    @model_validator(mode="after")
    def need_one_target(self) -> SeekBody:
        """Require an absolute time or a relative jump."""
        if self.position is None and self.delta is None:
            raise ValueError("provide position or delta")
        return self


def create_app(player: LivePlayer) -> FastAPI:
    """Routes that read and steer ``player``. The audio callback stays untouched."""
    app = FastAPI(title="AI Live DJ")
    page = project_root() / "ui" / "index.html"

    @app.get("/")
    def home() -> FileResponse:
        """The control page."""
        return FileResponse(page, headers={"Cache-Control": "no-cache"})

    @app.get("/mix-samples")
    def mix_samples() -> dict[str, object]:
        """Listening clips for the mixes the logs used."""
        from aidj.session.mix_samples import list_samples

        return {"samples": list_samples()}

    @app.get("/mix-samples/{sample_id}")
    def mix_sample_audio(sample_id: str) -> FileResponse:
        """One mix sample as a wav file."""
        from aidj.session.mix_samples import list_samples, sample_dir

        match = next((row for row in list_samples() if row["id"] == sample_id), None)
        if match is None:
            from fastapi import HTTPException

            raise HTTPException(status_code=404, detail="sample not found")
        return FileResponse(sample_dir() / match["file"], media_type="audio/wav")

    @app.get("/state")
    def state() -> dict[str, object]:
        """Now playing, the next song, and the queue."""
        return player.snapshot()

    @app.get("/library/subfolders")
    def library_subfolders() -> dict[str, object]:
        """Songs in playlist subfolders. These stay out until the page adds them."""
        source = Path(player.playlist_path) if player.playlist_path else Path()
        songs = subfolder_songs(source) if source.is_dir() else []
        active = {song.song_id for song in player.library.values()} - player._retired
        pending_paths = {str(item.get("path", "")).casefold() for item in player.pending}
        rows = []
        for song in songs:
            rows.append(
                {
                    **song,
                    "in_session": song["song_id"] in active
                    or song["path"].casefold() in pending_paths,
                }
            )
        folders = sorted({str(item["folder"]) for item in rows})
        return {"folders": folders, "songs": rows}

    @app.post("/songs/add-session")
    def songs_add_session(body: PathsBody) -> dict[str, object]:
        """Add chosen subfolder songs to this running session only."""
        root = Path(player.playlist_path) if player.playlist_path else None
        if root is None or not root.is_dir():
            player._warn("open a playlist folder before adding subfolder songs")
            return player.snapshot()
        added = 0
        for raw in body.paths:
            path = Path(raw)
            if not _inside_folder(path, root):
                player._warn(f"skipped {path.name}: not inside the playlist folder")
                continue
            player.accept_file(path)
            added += 1
        if added:
            _emit("user.action", action="add_session_songs", count=added)
        elif not body.paths:
            player._warn("no subfolder song was selected")
        return player.snapshot()

    @app.get("/devices")
    def devices() -> dict[str, object]:
        """Output devices the sound library can open on this machine."""
        return {"devices": _output_devices()}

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

    @app.post("/seek")
    def seek(body: SeekBody) -> dict[str, object]:
        """Scrub inside the current song window, or jump by a few seconds."""
        if body.position is not None:
            player.seek_to(body.position)
            _emit("user.action", action="seek", position=body.position)
        else:
            player.seek_by(float(body.delta or 0.0))
            _emit("user.action", action="seek", delta=body.delta)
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

    @app.post("/mute")
    def mute(body: MuteBody | None = None) -> dict[str, object]:
        """Silence the speakers, or unmute. The set still advances.

        Flushes the device buffer so already-queued audio does not keep playing.
        """
        if body is None or body.enabled is None:
            enabled = not player.controls.muted
        else:
            enabled = body.enabled
        player.set_mute(enabled)
        _emit("user.action", action="mute", enabled=enabled)
        # Keep the response small so the page does not rebuild the whole queue.
        return {"muted": enabled}

    @app.post("/join-policy")
    def join_policy(body: JoinPolicyBody) -> dict[str, object]:
        """Use this length policy on the next planned join."""
        player.set_join_policy(body.policy)
        return player.snapshot()

    @app.post("/blend-mode")
    def blend_mode(body: BlendModeBody) -> dict[str, object]:
        """Use simple blends or classic moves on the next planned join."""
        old = player.planner.simple_mode
        player.planner.simple_mode = body.mode == "simple"
        if old != player.planner.simple_mode:
            _emit(
                "config.changed",
                key="simple_mode",
                old=old,
                new=player.planner.simple_mode,
                source="page",
            )
        return player.snapshot()

    @app.post("/mood")
    def mood(body: MoodBody) -> dict[str, object]:
        """Aim the next choices at this energy."""
        player.planner.set_energy(body.energy)
        _emit("user.action", action="mood", energy=body.energy)
        return player.snapshot()

    @app.post("/playlist")
    def playlist(body: PathBody) -> dict[str, object]:
        """Replace the queue with the songs in a folder or a list."""
        old = player.playlist_path
        replaced = player.replace_playlist(body.path)
        _emit("user.action", action="playlist", path=body.path, old=old, replaced=replaced)
        return player.snapshot()

    @app.post("/playlist/pick")
    def playlist_pick(body: PlaylistPickBody | None = None) -> dict[str, object]:
        """Choose a playlist in a system dialog and replace the queue with it."""
        kind = "folder" if body is None else body.kind
        chosen = _choose(player, kind)
        if not chosen:
            return player.snapshot()
        return playlist(PathBody(path=chosen[0]))

    @app.post("/songs/pick")
    def songs_pick() -> dict[str, object]:
        """Choose songs from anywhere on this computer and add them to the queue."""
        chosen = _choose(player, "songs")
        if not chosen:
            return player.snapshot()
        return songs_add(PathsBody(paths=chosen))

    @app.post("/songs/add")
    def songs_add(body: PathsBody) -> dict[str, object]:
        """Add song files from any folder to this session without copying them."""
        added = 0
        for raw in body.paths:
            path = Path(raw)
            if path.suffix.lower() not in AUDIO_SUFFIXES:
                player._warn(f"skipped {path.name}: not an audio file")
                continue
            player.accept_file(path)
            _emit("user.action", action="add_song", path=str(path))
            added += 1
        if added:
            player._notify(f"Added {added} song{'s' if added != 1 else ''}.")
        return player.snapshot()

    @app.post("/songs")
    def songs(body: PathBody) -> dict[str, object]:
        """Add one file. A ready song mixes next. A new file is analyzed first."""
        player.accept_file(Path(body.path))
        _emit("user.action", action="add_song", path=body.path)
        return player.snapshot()

    @app.post("/songs/upload")
    async def songs_upload(files: list[UploadFile] = File(...)) -> dict[str, object]:
        """Save browsed audio into the playlist folder, then mix each song next."""
        folder = _drop_folder(player)
        folder.mkdir(parents=True, exist_ok=True)
        saved = 0
        for upload in files:
            name = _safe_audio_name(upload.filename or "")
            if not name:
                player._warn(f"skipped {upload.filename or 'unnamed'}: not an audio file")
                continue
            target = _unique_path(folder / name)
            data = await upload.read()
            if not data:
                player._warn(f"skipped {name}: empty file")
                continue
            target.write_bytes(data)
            player.accept_file(target)
            _emit("user.action", action="add_song", path=str(target))
            saved += 1
        if saved == 0:
            player._warn("no audio file was added")
        return player.snapshot()

    @app.post("/songs/remove")
    def songs_remove(body: SongIdBody) -> dict[str, object]:
        """Drop a song from the set. The song already playing is left alone."""
        player.remove_song(body.song_id)
        _emit("user.action", action="remove_song", song=body.song_id[:8])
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
        player.submit_rating(body.rating, body.tags, note=body.note)
        return player.snapshot()

    @app.get("/chat/status")
    def chat_model_status() -> dict[str, object]:
        """Whether the local Ollama chat model is ready."""
        return chat_status()

    @app.get("/chat/history")
    def chat_log() -> dict[str, object]:
        """Chat turns from this running set."""
        return {"history": chat_history(), "pending": pending.current()}

    @app.post("/chat/confirm")
    def chat_confirm(body: ConfirmBody) -> dict[str, object]:
        """Run or drop the action the model proposed."""
        return confirm_chat(player, body.id, body.approve)

    @app.post("/chat")
    def chat(body: ChatBody) -> dict[str, object]:
        """Turn one sentence into a player command. Playback stays local."""
        return handle_chat(player, body.message, route=body.route)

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


def _output_devices() -> list[dict[str, object]]:
    """Named speaker devices, plus a default row for the system choice."""
    rows: list[dict[str, object]] = [{"id": None, "name": "Default Audio Device"}]
    try:
        import sounddevice
    except Exception:
        return rows
    try:
        devices = list(sounddevice.query_devices())
        default = sounddevice.default.device[1]
    except Exception:
        return rows
    for index, item in enumerate(devices):
        channels = int(item.get("max_output_channels", 0) or 0)
        if channels <= 0:
            continue
        name = str(item.get("name") or f"Device {index}")
        if index == default:
            name = f"{name} (default)"
        rows.append({"id": index, "name": name})
    return rows


def _inside_folder(path: Path, root: Path) -> bool:
    """True when ``path`` is a file inside ``root``."""
    try:
        resolved = path.resolve()
        folder = root.resolve()
    except OSError:
        return False
    return resolved.is_file() and (resolved == folder or folder in resolved.parents)


def _choose(player: LivePlayer, kind: str) -> list[str]:
    """Open the system file dialog. Errors are reported on the page."""
    try:
        chosen = picker.pick(kind, player.playlist_path)
    except picker.PickerBusy:
        player._notify("A file dialog is already open.")
        return []
    except Exception as exc:
        player._warn(f"file dialog failed: {exc}")
        player._notify("Could not open the file dialog.")
        return []
    if not chosen:
        _emit("user.action", action="pick_cancelled", kind=kind)
    return chosen


def _drop_folder(player: LivePlayer) -> Path:
    """Where browsed songs are saved. Prefer the live playlist folder."""
    if player.playlist_path:
        path = Path(player.playlist_path)
        if path.is_dir():
            return path
    folder = project_root() / "data" / "new songe"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _safe_audio_name(name: str) -> str:
    """Keep only a plain audio file name. Paths and odd characters are stripped."""
    raw = Path(name).name.strip()
    if not raw or raw in {".", ".."}:
        return ""
    suffix = Path(raw).suffix.lower()
    if suffix not in AUDIO_SUFFIXES:
        return ""
    stem = Path(raw).stem
    clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", stem).strip(" .")
    if not clean:
        return ""
    return f"{clean}{suffix}"


def _unique_path(path: Path) -> Path:
    """Avoid overwriting an existing file when the same name is uploaded again."""
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    index = 2
    while True:
        candidate = path.with_name(f"{stem} ({index}){suffix}")
        if not candidate.exists():
            return candidate
        index += 1


async def _sleep() -> None:
    """Wait half a second between state pushes."""
    import asyncio

    await asyncio.sleep(0.5)


