"""Start the live set and the control page together."""

from __future__ import annotations

import argparse
import logging
import threading
import time
import webbrowser

import uvicorn

from aidj.api.server import create_app
from aidj.live.player import LivePlayer
from aidj.session.dryrun import library_from_playlist
from aidj.session.queue import AnalysisQueue
from aidj.session.stem_queue import StemQueue
from aidj.store.cleanup import purge_missing_playlist_songs, refresh_playlist_paths

logger = logging.getLogger(__name__)


def main() -> None:
    """Play ``--playlist`` and open the page on ``--port``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from aidj.analyzer.stems import raise_process_priority

    raise_process_priority()
    parser = argparse.ArgumentParser(description="AI Live DJ")
    parser.add_argument("--playlist", required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="planner seed; omit for a fresh random set each launch",
    )
    parser.add_argument("--join-policy", default="by_move", choices=["fixed_10_15", "by_move"])
    parser.add_argument("--device", type=int, default=None)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--no-stems", action="store_true")
    parser.add_argument("--classic", action="store_true", help="use the older multi-move planner")
    args = parser.parse_args()
    import secrets

    seed = args.seed if args.seed is not None else secrets.randbelow(2_147_483_647)
    dropped = purge_missing_playlist_songs(args.playlist)
    if dropped:
        logger.info("removed stored data for %s missing playlist songs", len(dropped))
    refresh_playlist_paths(args.playlist)
    library = library_from_playlist(args.playlist)
    player = LivePlayer(library, seed=seed)
    player.planner.simple_mode = not args.classic
    player.set_join_policy(args.join_policy)
    player.playlist_path = args.playlist
    from aidj.logs.writer import emit, finish_run, start_run

    counts: dict[str, int] = {}
    for song in library:
        key = song.status or "unknown"
        counts[key] = counts.get(key, 0) + 1
    logger.info("set seed %s%s", seed, "" if args.seed is not None else " (random)")
    run = start_run(
        "live",
        seed=seed,
        playlist=args.playlist,
        song_counts=counts,
        mix_time=lambda: player.consumed_samples / player.sample_rate,
    )
    emit("playlist.loaded", path=args.playlist, count=len(library), skipped=[])
    _attach_run_log(run)
    player.analysis_queue = AnalysisQueue(on_ready=player.note_ready)
    player.analysis_queue.start()
    from aidj.session.playlist import profiles_in_file_order
    from aidj.session.stem_queue import demo_playlist_path, demo_stem_line, songs_for_stems

    stem_songs, stem_priority = songs_for_stems(library)
    logger.info(
        "%s",
        demo_stem_line(profiles_in_file_order(demo_playlist_path()), stem_songs),
    )
    player.stem_queue = StemQueue(
        stem_songs,
        status=player.stem_status,
        activity=player.stem_activity,
        rank=player.stem_rank,
        on_done=player.note_stems,
        priority=stem_priority,
    )
    if args.no_stems:
        player.stem_queue.set_mode("off")
    else:
        player.stem_queue.set_mode("paused")
        logger.info("stem job paused")
    player.stem_queue.start()
    app = create_app(player)
    url = f"http://127.0.0.1:{args.port}"
    threading.Thread(
        target=player.play_device,
        args=(args.device,),
        name="speakers",
        daemon=True,
    ).start()
    if not args.no_browser:
        threading.Thread(target=_open, args=(url,), daemon=True).start()
    logger.info("control page %s", url)
    try:
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    finally:
        root = None if run is None else run.root
        finish_run("stopped")
        if root is not None:
            from aidj.logs.report import write_report

            write_report(root)


def _attach_run_log(run: object | None) -> None:
    """Copy process logs into the open run folder as ``app.log``."""
    root = getattr(run, "root", None)
    if root is None:
        return
    handler = logging.FileHandler(root / "app.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logging.getLogger().addHandler(handler)
    logger.info("process log %s", root / "app.log")


def _open(url: str) -> None:
    """Give the server a moment, then open the page."""
    time.sleep(0.8)
    webbrowser.open(url)


if __name__ == "__main__":
    main()
