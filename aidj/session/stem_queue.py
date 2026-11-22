"""Separate stems for the library while a set is playing.

Two workers share the Demucs thread budget. A song that already has vocals,
drums, bass, and other on disk is skipped, so a restart continues the rest.
The queue waits while the live render is slower than 3x or the buffer is
under 5 seconds, then continues.
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path

from aidj.analyzer.stems import (
    STEM_NAMES,
    _cached_stems,
    analyze_stems,
    lower_process_priority,
)
from aidj.config import settings
from aidj.schemas import SongProfile
from aidj.store.database import save_profile

logger = logging.getLogger(__name__)


def _emit(name: str, **data: object) -> None:
    """Queue one stem event. A failure here does not stop separation."""
    try:
        from aidj.logs.writer import emit

        emit(name, **data)
    except Exception:
        return


SAFE_RENDER_SPEED = 3.0
SAFE_AHEAD_SECONDS = 5.0
STEM_MODES = ("auto", "running", "paused", "off")
_MINUTES_PER_SONG = 4.5
_FLAC_OF_WAV = 0.4

StatusFn = Callable[[], tuple[float, float]]
ActivityFn = Callable[[], str]
RankFn = Callable[[], list[str]]
HasStemsFn = Callable[[SongProfile], bool]
SeparateFn = Callable[[SongProfile], SongProfile | None]


class StemQueue:
    """A resumable, below-normal stem queue. Playback never waits for it."""

    def __init__(
        self,
        songs: list[SongProfile],
        *,
        separate: SeparateFn | None = None,
        status: StatusFn | None = None,
        activity: ActivityFn | None = None,
        rank: RankFn | None = None,
        has_stems: HasStemsFn | None = None,
        on_done: Callable[[SongProfile], None] | None = None,
        workers: int = 2,
        priority: list[str] | None = None,
    ) -> None:
        """``separate`` defaults to Demucs. Tests pass a function that records the song.

        ``priority`` is a list of song ids to separate first, in that order.
        The demo playlist is the usual list. Everything else follows ``rank``.
        """
        self.songs = list(songs)
        self.priority = list(priority or [])
        self.workers = workers
        self._separate = separate or _separate_song
        self._status = status or (lambda: (SAFE_RENDER_SPEED, SAFE_AHEAD_SECONDS))
        self._activity = activity or (lambda: "idle")
        self._rank = rank or (lambda: [])
        self.mode = "auto"
        self._has_stems = has_stems or stems_ready
        self._on_done = on_done
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self.paused = False
        self.current = ""
        self.failed: set[str] = set()
        self._attempts: dict[str, int] = {}
        self._claimed: set[str] = set()
        self.done = {song.song_id for song in self.songs if self._has_stems(song)}
        self.threads_per_worker = 1
        self.below_normal = False
        self._budget_playing: bool | None = None
        self._estimate_at = 0.0
        self._estimate: dict[str, float] = {}
        self._warned_disk = False

    def start(self) -> None:
        """Start the workers and log how much separation is left."""
        summary = library_estimate(self.songs)
        logger.info(
            "stem job: %s songs left, about %.1f hours and %.1f GB",
            int(summary["missing"]),
            summary["hours"],
            summary["gigabytes"],
        )
        self.apply_budget(self._activity() == "playing")
        self._stop.clear()
        self._threads = [
            threading.Thread(target=self._worker, name=f"stems-{index}", daemon=True)
            for index in range(self.workers)
        ]
        for thread in self._threads:
            thread.start()
        _emit("stems.job", state="started", song="", seconds=0.0, reason="workers started")

    def set_mode(self, mode: str) -> None:
        """``auto`` waits during playback. ``running``, ``paused``, and ``off`` are manual."""
        if mode not in STEM_MODES:
            raise ValueError(f"unknown stem mode: {mode}")
        self.mode = mode
        if mode in {"paused", "off"}:
            self.paused = True

    def apply_budget(self, playing: bool) -> None:
        """Four cores while idle. Two threads, below normal, while a song is playing."""
        if self._budget_playing is playing:
            return
        self._budget_playing = playing
        self.below_normal = playing
        cores = 2 if playing else 4
        self.threads_per_worker = max(1, cores // max(1, self.workers))
        if self._separate is not _separate_song:
            return
        from aidj.analyzer.stems import set_demucs_budget

        set_demucs_budget(self.threads_per_worker, below_normal=playing)
        logger.info(
            "stem job %s cores, %s",
            cores,
            "below normal" if playing else "normal priority",
        )

    def effective_mode(self) -> str:
        """The mode the workers follow. Auto pauses while a song is playing."""
        if self.mode == "auto":
            return "paused" if self._activity() == "playing" else "running"
        return self.mode

    def stop(self, timeout: float = 2.0) -> None:
        """Ask the workers to leave and wait for the current song to finish."""
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout)

    def progress(self) -> dict[str, object]:
        """Done, time left, disk use, and whether the queue is waiting."""
        estimate = self._cached_estimate()
        free = free_gigabytes()
        warning = free < 15.0
        self._note_disk(free, warning)
        with self._lock:
            return {
                "done": len(self.done),
                "total": len(self.songs),
                "paused": self.paused or self.effective_mode() != "running",
                "mode": self.mode,
                "effective": self.effective_mode(),
                "current": self.current,
                "hours": round(float(estimate["hours"]), 2),
                "gigabytes": round(float(estimate["gigabytes"]), 2),
                "disk_free_gb": round(free, 1),
                "disk_warning": warning,
            }

    def _worker(self) -> None:
        """Separate one song at a time, in priority order, when the player is safe."""
        lower_process_priority()
        while not self._stop.is_set():
            if not self._allows_work():
                if not self.paused:
                    self.paused = True
                    logger.info("stem queue paused")
                    _emit(
                        "stems.job",
                        state="paused",
                        song="",
                        seconds=0.0,
                        reason="player or mode",
                    )
                self._stop.wait(0.2)
                continue
            if self.paused:
                self.paused = False
                logger.info("stem queue resumed")
                _emit(
                    "stems.job",
                    state="resumed",
                    song="",
                    seconds=0.0,
                    reason="player can spare it",
                )
            song = self._claim()
            if song is None:
                self._stop.wait(0.5)
                continue
            with self._lock:
                self.current = song.song_id
            try:
                updated = self._separate(song)
            except Exception:
                logger.exception("stem separation failed for %s", song.song_id)
                self._fail(song.song_id)
                self._stop.wait(1.0)
                continue
            finally:
                with self._lock:
                    self._claimed.discard(song.song_id)
                    if self.current == song.song_id:
                        self.current = ""
            with self._lock:
                self.done.add(song.song_id)
                done = len(self.done)
                total = len(self.songs)
            logger.info("stems %s of %s: %s", done, total, Path(song.file_path).name)
            _emit(
                "stems.job",
                state="finished",
                song=(song.file_hash or song.song_id)[:8],
                seconds=0.0,
                reason=f"{done} of {total}",
            )
            if updated is not None and self._on_done is not None:
                self._on_done(updated)

    def _allows_work(self) -> bool:
        """True when this mode should separate a song and the player can spare it."""
        if self.effective_mode() != "running":
            return False
        return self._safe()

    def _cached_estimate(self) -> dict[str, float]:
        """Hours and gigabytes, refreshed every few seconds."""
        now = time.perf_counter()
        if self._estimate and now - self._estimate_at < 5.0:
            return self._estimate
        self._estimate = library_estimate(self.songs)
        self._estimate_at = now
        return self._estimate

    def _note_disk(self, free: float, warning: bool) -> None:
        """Log once when free space drops under 15 GB, and again if it recovers."""
        if warning and not self._warned_disk:
            logger.warning("free disk %.1f GB is under 15 GB", free)
        self._warned_disk = warning

    def _safe(self) -> bool:
        """True when render speed and look-ahead are both inside their limits."""
        speed, ahead = self._status()
        return speed >= SAFE_RENDER_SPEED and ahead >= SAFE_AHEAD_SECONDS

    def _claim(self) -> SongProfile | None:
        """The next song that still needs stems, soonest to play first."""
        with self._lock:
            pending = [
                song
                for song in self.songs
                if song.song_id not in self.done
                and song.song_id not in self.failed
                and song.song_id not in self._claimed
            ]
            if not pending:
                return None
            order = self._rank()
            rank = {song_id: index for index, song_id in enumerate(order)}
            first = {song_id: index for index, song_id in enumerate(self.priority)}
            pending.sort(
                key=lambda song: (
                    first.get(song.song_id, len(self.priority) + 1),
                    rank.get(song.song_id, len(order) + 1),
                    song.song_id,
                )
            )
            chosen = pending[0]
            self._claimed.add(chosen.song_id)
            return chosen

    def _fail(self, song_id: str) -> None:
        """Retry a failed song once, then leave it for the next launch."""
        with self._lock:
            self._attempts[song_id] = self._attempts.get(song_id, 0) + 1
            if self._attempts[song_id] >= 2:
                self.failed.add(song_id)


def stems_to_keep() -> tuple[str, ...]:
    """Stems that planning or a mix still opens. None of these files are deleted.

    Vocals feed the vocal check. Drums and bass feed the drum-plus-bass energy
    used to choose a solo end, and the offline renderer mixes drums, bass, and
    other into the instrumental. The instrumental file is the no-vocal mix.
    """
    return ("vocals", "drums", "bass", "other", "instrumental")


def stems_safe_to_drop() -> tuple[str, ...]:
    """Stem names no remaining code reads. Empty means keep every file on disk."""
    return ()


def free_gigabytes() -> float:
    """Free space, in GB, on the disk that holds the stem folder."""
    folder = settings.stems_dir if settings.stems_dir.exists() else settings.stems_dir.parent
    return shutil.disk_usage(folder).free / 1e9


def stems_ready(song: SongProfile) -> bool:
    """True when the four stems are already stored for this song."""
    vocal = song.stem_paths.get("vocals")
    if vocal:
        parent = Path(vocal).parent
        if _cached_stems(parent) is not None:
            return True
    return _cached_stems(settings.stems_dir / song.song_id) is not None or _cached_stems(
        settings.stems_dir / song.file_hash
    ) is not None


def demo_playlist_path() -> Path:
    """The curated demo list, next to the other output files."""
    return settings.data_dir / "output" / "demo.m3u"


def songs_for_stems(
    playing: list[SongProfile] | None = None,
    *,
    playlist: Path | None = None,
) -> tuple[list[SongProfile], list[str]]:
    """Songs for the stem job, and the ids that should run first.

    With ``playlist``, only that list is returned, in file order. Otherwise
    the demo list comes first and every other ready song follows.
    """
    from aidj.decision.rules_v0 import _ready
    from aidj.session.playlist import profiles_in_file_order
    from aidj.store.database import list_songs

    if playlist is not None:
        ordered = profiles_in_file_order(playlist)
        return ordered, [song.song_id for song in ordered]
    demo = profiles_in_file_order(demo_playlist_path())
    by_id = {song.song_id: song for song in list_songs() if _ready(song)}
    for song in list(playing or []) + demo:
        by_id.setdefault(song.song_id, song)
    priority = [song.song_id for song in demo if song.song_id in by_id]
    ordered = [by_id.pop(song_id) for song_id in priority]
    ordered.extend(song for _song_id, song in sorted(by_id.items()))
    return ordered, priority


def idle_wall_hours(
    count: int,
    minutes_each: float,
    *,
    workers: int = 2,
    threads_each: int = 2,
    measured_threads: int = 1,
) -> float:
    """Wall-clock hours for ``count`` songs on 4 cores.

    ``minutes_each`` is how long one song takes at ``measured_threads``.
    Idle mode runs two songs at once, with two threads on each.
    """
    if count <= 0 or minutes_each <= 0 or workers <= 0 or threads_each <= 0:
        return 0.0
    song_minutes = minutes_each * measured_threads / threads_each
    return (count / workers) * song_minutes / 60.0


def demo_stem_line(
    demo: list[SongProfile],
    library: list[SongProfile],
    *,
    has_stems: Callable[[SongProfile], bool] | None = None,
) -> str:
    """How many demo songs already have stems, and the idle time for the rest."""
    ready_stem = has_stems or stems_ready
    have = sum(1 for song in demo if ready_stem(song))
    missing = [song for song in library if not ready_stem(song)]
    hours = idle_wall_hours(len(missing), _minutes_per_song(library))
    return (
        f"{have} of {len(demo)} demo songs have stems. "
        f"{len(missing)} songs still need stems, about {hours:.1f} hours in idle mode (4 cores)."
    )


def library_estimate(songs: list[SongProfile]) -> dict[str, float]:
    """Hours and FLAC gigabytes still to separate. Finished songs are not included."""
    missing = [song for song in songs if not stems_ready(song)]
    gigabytes = _missing_gigabytes(missing)
    hours = len(missing) * _minutes_per_song(songs) / 60.0
    return {
        "songs": float(len(songs)),
        "ready": float(len(songs) - len(missing)),
        "missing": float(len(missing)),
        "hours": hours,
        "gigabytes": gigabytes,
    }


def _separate_song(song: SongProfile) -> SongProfile:
    """Run Demucs on the cached mix, store FLAC stems, and save the profile."""
    cache = settings.cache_dir / f"{song.file_hash}.wav"
    source: str | Path = cache if cache.is_file() else song.file_path
    updated = analyze_stems(song, source, settings.sample_rate)
    updated = updated.model_copy(update={"status": "ready_full", "vocal_estimated": False})
    save_profile(updated)
    return updated


def _minutes_per_song(songs: list[SongProfile]) -> float:
    """Median measured stem time, or the 4.5 minutes this PC usually takes."""
    samples = [
        value / 60.0
        for song in songs
        for key, value in song.stage_times.items()
        if "stem" in key.lower() and value > 30.0
    ]
    if len(samples) < 3:
        return _MINUTES_PER_SONG
    samples.sort()
    return samples[len(samples) // 2]


def _missing_gigabytes(missing: list[SongProfile]) -> float:
    """Estimate FLAC size from stems already on disk, or from duration."""
    wav_bytes = 0
    flac_bytes = 0
    directories = 0
    if settings.stems_dir.is_dir():
        for child in settings.stems_dir.iterdir():
            if not child.is_dir() or _cached_stems(child) is None:
                continue
            directories += 1
            for name in (*STEM_NAMES, "instrumental"):
                wav = child / f"{name}.wav"
                flac = child / f"{name}.flac"
                if wav.is_file():
                    wav_bytes += wav.stat().st_size
                if flac.is_file():
                    flac_bytes += flac.stat().st_size
    if directories and wav_bytes:
        average = (wav_bytes * _FLAC_OF_WAV) / directories
        return average * len(missing) / 1e9
    if directories and flac_bytes:
        return (flac_bytes / directories) * len(missing) / 1e9
    seconds = sum(song.duration for song in missing)
    return seconds * 5 * settings.sample_rate * 4 * _FLAC_OF_WAV / 1e9
