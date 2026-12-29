"""Background fast-tier analysis. A song is never analyzed twice for the same hash."""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from aidj.ingest.loader import compute_file_hash
from aidj.pipeline import analyze_song, fast_tier_seconds
from aidj.store.database import get_profile_by_hash, list_songs, save_profile

logger = logging.getLogger(__name__)

READY = {"ready_fast", "ready_full"}


class AnalysisQueue:
    """Analyze newly added songs one at a time. The process priority stays as it is."""

    def __init__(self, on_ready: Callable[[object], None] | None = None) -> None:
        """Start idle. Call ``start`` before ``enqueue``. ``on_ready`` hears each finished song."""
        self._on_ready = on_ready
        self._paths: list[Path] = []
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Run the worker until ``stop``."""
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="analysis-queue", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Ask the worker to finish the current song and exit."""
        self._stop.set()
        self._wake.set()

    def waiting(self) -> int:
        """How many files are still waiting for the fast tier."""
        with self._lock:
            return len(self._paths)

    def enqueue(self, path: str | Path) -> str:
        """Queue ``path`` unless that hash is already ready or already queued."""
        source = Path(path)
        try:
            digest = compute_file_hash(source)
        except OSError as exc:
            logger.warning("could not hash %s: %s", source, exc)
            return "failed"
        existing = get_profile_by_hash(digest)
        if existing is not None and existing.status in READY:
            return existing.status
        if existing is not None and existing.embedding and existing.status not in {"failed"}:
            if not existing.status:
                updated = existing.model_copy(update={"status": "ready_fast"})
                save_profile(updated)
            return "ready_fast"
        with self._lock:
            if source not in self._paths:
                self._paths.append(source)
        self._wake.set()
        return "queued"

    def clear(self) -> None:
        """Forget files still waiting. The song being analyzed finishes."""
        with self._lock:
            self._paths.clear()

    def _run(self) -> None:
        """Pull one path at a time. Retry a stalled song once."""
        while not self._stop.is_set():
            path = self._next()
            if path is None:
                self._wake.wait(1.0)
                self._wake.clear()
                continue
            self._analyze(path)

    def _next(self) -> Path | None:
        """The next path, or None when the queue is empty."""
        with self._lock:
            if not self._paths:
                return None
            return self._paths.pop(0)

    def _analyze(self, path: Path) -> None:
        """Run the fast tier. A run slower than five medians is retried once."""
        median = _median_fast()
        for attempt in (1, 2):
            started = time.perf_counter()
            try:
                profile = analyze_song(path, stems=False)
            except Exception as exc:
                logger.warning("analysis failed for %s: %s", path, exc)
                _emit(
                    "song.status",
                    song=path.name,
                    status="failed",
                    seconds=round(time.perf_counter() - started, 3),
                    error=str(exc),
                )
                if attempt == 2:
                    return
                continue
            elapsed = time.perf_counter() - started
            _emit(
                "analysis.stage",
                song=path.name,
                stage="fast",
                seconds=round(elapsed, 3),
                retry=attempt,
            )
            if median > 0 and elapsed > 5.0 * median and attempt == 1:
                logger.warning(
                    "analysis of %s took %.0fs, more than 5x the %.0fs median; retrying",
                    path.name,
                    elapsed,
                    median,
                )
                continue
            status = "ready_full" if profile.stem_paths else "ready_fast"
            ready = profile.model_copy(update={"status": status})
            save_profile(ready)
            logger.info("ready %s as %s in %.0fs", ready.song_id[:8], status, elapsed)
            _emit(
                "song.status",
                song=(ready.file_hash or ready.song_id)[:8],
                status=status,
                seconds=round(elapsed, 3),
            )
            if self._on_ready is not None:
                self._on_ready(ready)
            return


def _emit(name: str, **data: object) -> None:
    """Queue one analysis event. A failure here does not stop the queue."""
    try:
        from aidj.logs.writer import emit

        emit(name, **data)
    except Exception:
        return


def wants_stems_only(argv: list[str] | None = None) -> bool:
    """True when the process was started to separate stems and not to play."""
    parser = argparse.ArgumentParser(description="Background song work")
    parser.add_argument("--stems-only", action="store_true")
    args, _unknown = parser.parse_known_args(argv)
    return bool(args.stems_only)


def main(argv: list[str] | None = None) -> int:
    """Separate stems on all 4 cores. Playback is not started.

    ``--playlist`` limits the job to that list, in file order, and the process
    exits when every song in it has stems.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Background song work")
    parser.add_argument("--stems-only", action="store_true")
    parser.add_argument("--playlist", default="")
    args = parser.parse_args(argv)
    if not args.stems_only:
        logger.error("pass --stems-only to run the stem job without playback")
        return 2
    from aidj.session.playlist import profiles_in_file_order
    from aidj.session.stem_queue import (
        StemQueue,
        demo_playlist_path,
        demo_stem_line,
        songs_for_stems,
    )

    playlist = Path(args.playlist) if args.playlist else None
    songs, priority = songs_for_stems(playlist=playlist)
    if playlist is None:
        logger.info("%s", demo_stem_line(profiles_in_file_order(demo_playlist_path()), songs))
    else:
        logger.info("stem job playlist %s, %s songs, 4 cores", playlist, len(songs))
    queue = StemQueue(songs, priority=priority)
    queue.apply_budget(playing=False)
    queue.start()
    try:
        while not queue._stop.is_set():
            progress = queue.progress()
            logger.info(
                "stems %s of %s, about %.1f hours and %.1f GB left",
                progress["done"],
                progress["total"],
                progress["hours"],
                progress["gigabytes"],
            )
            if int(progress["done"]) >= int(progress["total"]):
                break
            time.sleep(30.0)
    except KeyboardInterrupt:
        logger.info("stem job stopping")
    finally:
        queue.stop()
    return 0


def _median_fast() -> float:
    """Median stored fast-tier time. Zero when no song has been timed yet."""
    times = sorted(
        fast_tier_seconds(song) for song in list_songs() if fast_tier_seconds(song) > 0
    )
    if not times:
        return 0.0
    return float(times[len(times) // 2])


if __name__ == "__main__":
    sys.exit(main())
