"""Lag numbers for the page, Play next, Skip, and a clocked live run.

Nothing here changes a mix. The live section is real time, so a 10-minute
measurement takes about 10 minutes of wall clock.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from pathlib import Path

import numpy as np

from aidj.api.server import create_app
from aidj.decision.rules_v0 import _ready
from aidj.live.player import LivePlayer
from aidj.schemas import SongProfile
from aidj.store.database import list_songs
from aidj.timing import process_cpu_seconds

logger = logging.getLogger(__name__)


def queue_payload(player: LivePlayer) -> dict[str, float | int]:
    """Bytes in one state message, and how fast the socket actually sends them."""
    payload = player.snapshot()
    encoded = json.dumps(payload).encode("utf-8")
    from fastapi.testclient import TestClient

    stamps: list[float] = []
    sizes: list[int] = []
    with TestClient(create_app(player)) as client:
        with client.websocket_connect("/ws") as socket:
            for _ in range(4):
                message = socket.receive_text()
                stamps.append(time.perf_counter())
                sizes.append(len(message.encode("utf-8")))
    elapsed = max(stamps[-1] - stamps[0], 1e-6)
    rate = (len(stamps) - 1) / elapsed
    return {
        "songs": len(payload.get("queue", [])),
        "bytes": len(encoded),
        "socket_bytes": int(sum(sizes) / len(sizes)),
        "messages_per_second": round(rate, 2),
        "bytes_per_second": round((sum(sizes) / len(sizes)) * rate, 1),
    }


def control_latency(player: LivePlayer, song_id: str) -> dict[str, float]:
    """Seconds from Play next and from Skip to the state change and the buffer change."""
    _wait_ready(player)
    play_next = _time_play_next(player, song_id)
    time.sleep(1.1)
    _wait_ready(player)
    skip = _time_skip(player)
    player.close()
    return {**play_next, **skip}


def live_load(player: LivePlayer, path: Path, seconds: float) -> dict[str, float]:
    """CPU and look-ahead for a clocked null run. The stem queue is whatever was started."""
    cpu_started = process_cpu_seconds()
    wall_started = time.perf_counter()
    player.run_null(path, seconds=seconds, realtime=True)
    wall = max(time.perf_counter() - wall_started, 1e-6)
    cpu = max(0.0, process_cpu_seconds() - cpu_started)
    ahead = player.ahead_samples or [0.0]
    return {
        "wall_seconds": round(wall, 1),
        "cpu_load": round(cpu / wall, 2),
        "ahead_min": round(min(ahead), 2),
        "ahead_median": round(float(np.median(ahead)), 2),
        "underruns": float(player.timeline.underruns),
        "fallbacks": float(player.fallbacks),
    }


def format_table(rows: list[tuple[str, str]]) -> str:
    """A two-column text table."""
    width = max(len(label) for label, _value in rows)
    return "\n".join(f"{label:<{width}}  {value}" for label, value in rows)


def _time_play_next(player: LivePlayer, song_id: str) -> dict[str, float]:
    """Play next: the next-song field, then the timeline buffer."""
    before_next = _song_id(player.snapshot().get("next"))
    before = _buffer(player)
    started = time.perf_counter()
    player.play_now(song_id)
    state = _wait_until(
        lambda: _song_id(player.snapshot().get("next")) != before_next
        or _song_id(player.snapshot().get("now")) == song_id,
        started,
    )
    audio = _wait_until(lambda: not np.array_equal(_buffer(player), before), started)
    return {"play_next_state_ms": _ms(state, started), "play_next_audio_ms": _ms(audio, started)}


def _time_skip(player: LivePlayer) -> dict[str, float]:
    """Skip: the skipping flag, then the timeline buffer."""
    before = _buffer(player)
    started = time.perf_counter()
    player.controls.request_skip()
    state = _wait_until(lambda: bool(player.snapshot().get("skipping")), started)
    audio = _wait_until(lambda: not np.array_equal(_buffer(player), before), started)
    return {"skip_state_ms": _ms(state, started), "skip_audio_ms": _ms(audio, started)}


def _wait_ready(player: LivePlayer) -> None:
    """Start the producer and wait until a few seconds are buffered."""
    if not player._producer_started:
        player._start_producer()
    deadline = time.perf_counter() + 60.0
    while player.timeline.seconds_ahead() < 2.0 and time.perf_counter() < deadline:
        time.sleep(0.05)


def _wait_until(test, started: float, limit: float = 20.0) -> float | None:
    """Seconds from ``started`` until ``test`` is true, or None."""
    while time.perf_counter() - started < limit:
        if test():
            return time.perf_counter()
        time.sleep(0.01)
    return None


def _buffer(player: LivePlayer) -> np.ndarray:
    """A copy of the timeline, so a later mix can be seen."""
    with player.timeline._lock:
        return np.array(player.timeline._buffer, copy=True)


def _song_id(view: object) -> str:
    """The song id on a now or next view."""
    if isinstance(view, dict):
        return str(view.get("song_id", ""))
    return ""


def _ms(moment: float | None, started: float) -> float:
    """Milliseconds, or -1 when the wait expired."""
    if moment is None:
        return -1.0
    return round((moment - started) * 1000.0, 1)


def _ready_library() -> list[SongProfile]:
    """Songs the planner is allowed to choose."""
    return [song for song in list_songs() if _ready(song)]


def _start_stems(player: LivePlayer) -> object:
    """The background stem queue, started, so a live run can be measured with it on."""
    from aidj.session.stem_queue import StemQueue

    queue = StemQueue(
        list(player.library.values()),
        status=player.stem_status,
        activity=player.stem_activity,
        rank=player.stem_rank,
        on_done=player.note_stems,
    )
    queue.set_mode("running")
    player.stem_queue = queue
    queue.start()
    return queue


def _watch_page(player: LivePlayer, stop: threading.Event) -> None:
    """Read the same diffs the page would, twice a second, until ``stop`` is set."""
    from aidj.api.updates import diff_update

    previous = None
    while not stop.is_set():
        current = player.snapshot()
        diff_update(previous, current)
        previous = current
        stop.wait(0.5)


def main() -> int:
    """Print the lag table. ``--live-seconds 0`` skips the clocked run."""
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Measure page and playback lag")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--live-seconds", type=float, default=0.0)
    parser.add_argument("--stems", action="store_true")
    parser.add_argument("--out", default="data/output/diagnostics/lag_audit.txt")
    parser.add_argument("--wav-name", default="")
    args = parser.parse_args()
    library = _ready_library()
    if len(library) < 3:
        logger.error("not enough ready songs")
        return 1
    probe = LivePlayer(library, seed=args.seed)
    payload = queue_payload(probe)
    if not probe._producer_started:
        probe._start_producer()
    deadline = time.perf_counter() + 60.0
    while probe._current is None and time.perf_counter() < deadline:
        time.sleep(0.05)
    busy = {probe._current.song_id} if probe._current is not None else set()
    if probe._upcoming is not None:
        busy.add(probe._upcoming.song_id)
    target = next(song.song_id for song in library if song.song_id not in busy)
    timing = control_latency(probe, target)
    rows = [
        ("queue songs", str(payload["songs"])),
        ("state bytes", str(payload["bytes"])),
        ("socket bytes", str(payload["socket_bytes"])),
        ("messages per second", str(payload["messages_per_second"])),
        ("bytes per second", str(payload["bytes_per_second"])),
        ("play next state ms", str(timing["play_next_state_ms"])),
        ("play next audio ms", str(timing["play_next_audio_ms"])),
        ("skip state ms", str(timing["skip_state_ms"])),
        ("skip audio ms", str(timing["skip_audio_ms"])),
    ]
    if args.live_seconds > 0:
        live = LivePlayer(library, seed=args.seed)
        queue = _start_stems(live) if args.stems else None
        label = "stems on" if args.stems else "stems off"
        stop_page = threading.Event()
        page = threading.Thread(target=_watch_page, args=(live, stop_page), daemon=True)
        page.start()
        try:
            name = args.wav_name or ("live_stems_on.wav" if args.stems else "live_stems_off.wav")
            measured = live_load(
                live,
                Path("data/output/diagnostics") / name,
                args.live_seconds,
            )
        finally:
            stop_page.set()
            page.join(timeout=2.0)
            if queue is not None:
                queue.stop(timeout=1.0)
        rows.extend(
            [
                (f"{label} wall s", str(measured["wall_seconds"])),
                (f"{label} cpu load", str(measured["cpu_load"])),
                (f"{label} ahead min s", str(measured["ahead_min"])),
                (f"{label} ahead median s", str(measured["ahead_median"])),
                (f"{label} underruns", str(int(measured["underruns"]))),
                (f"{label} fallbacks", str(int(measured["fallbacks"]))),
            ]
        )
    text = format_table(rows)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = path.read_text(encoding="utf-8") if path.is_file() else ""
    path.write_text((previous + "\n" + text).strip() + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
