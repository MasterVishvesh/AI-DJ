"""Live playback. The sound-card callback only copies samples that are already rendered."""

from __future__ import annotations

import argparse
import logging
import math
import statistics
import threading
import time
from pathlib import Path

import numpy as np

from aidj.config import settings
from aidj.decision.moves import meeting_point
from aidj.decision.rules_v0 import RulesV0
from aidj.engine.beat_lock import (
    LOCK_LIMIT_MS,
    BeatLock,
    beat_lock_error,
    correct_planned,
    immediate_join,
    song_beats,
)
from aidj.engine.layout import apply_ramps, as_audio, collapse_mono, join_time, n_samples, take
from aidj.engine.mixer import ducked_blend, fade_vocal_band, lowpass
from aidj.engine.moves import BEATMATCHED_MOVES, render_prepared_move
from aidj.engine.time_map import (
    MappedWindow,
    TempoMap,
    curve_for_stretches,
    glide_seconds,
    log_curve,
    map_window,
    snap_ratio,
)
from aidj.engine.time_stretch import glide_stretch
from aidj.ingest.loader import compute_file_hash
from aidj.live.controls import Controls, keyboard_loop
from aidj.live.timeline import Timeline
from aidj.schemas import Play, SongProfile, TransitionType
from aidj.session.dryrun import library_from_playlist
from aidj.session.planner import SetPlanner, _mix_seconds
from aidj.session.playlist import watch
from aidj.session.render import load_song_audio, write_wav
from aidj.session.stem_queue import SAFE_AHEAD_SECONDS, SAFE_RENDER_SPEED
from aidj.store.cleanup import hash_still_in_playlist, profile_for_path, purge_song, same_path
from aidj.store.database import get_profile_by_hash
from aidj.store.transition_log import save_rating
from aidj.timing import process_cpu_seconds, stage

logger = logging.getLogger(__name__)


class LivePlayer:
    """Plans one song ahead and keeps at least 30 seconds rendered."""

    def __init__(
        self,
        library: list[SongProfile],
        *,
        seed: int = 8,
        sample_rate: int | None = None,
        audio_for: dict[str, np.ndarray] | None = None,
        render_delay: float = 0.0,
    ) -> None:
        """``audio_for`` supplies waveforms in tests so the player does not read the library."""
        self.sample_rate = settings.sample_rate if sample_rate is None else sample_rate
        self.library = {song.song_id: song for song in library}
        self.audio_for = audio_for or {}
        self.planner = SetPlanner(library, RulesV0(), seed)
        self.timeline = Timeline(self.sample_rate)
        self.controls = Controls()
        self.render_delay = render_delay
        self.played: list[Play] = []
        self.fallbacks = 0
        self.playlist_path = ""
        self.warnings: list[str] = []
        self.notice = ""
        self.notice_id = 0
        self.pending: list[dict[str, str]] = []
        self.analysis_queue = None
        self.stem_queue = None
        self.render_speed = SAFE_RENDER_SPEED
        self._render_checked_at = 0.0
        self.consumed_samples = 0
        self.rendered_seconds = 0.0
        self._spans: list[tuple[float, float, Play, TempoMap | None, float]] = []
        self._tempo: TempoMap | None = None
        self._tempo_origin = 0.0
        self._exit_samples = 0
        self._upcoming: Play | None = None
        self._force_next: SongProfile | None = None
        self._mix_now = False
        self._plan_lock = threading.Lock()
        self._watching = False
        self._producer_started = False
        self._stop = threading.Event()
        self._current: Play | None = None
        self._lock = threading.Lock()
        self.ahead_samples: list[float] = []
        self.skipping = False
        self._skip_mix_at = 0.0
        self._skip_accepted_at = 0.0
        self._rendering = False
        self._skip_again = False
        self.beat_lock_ms: float | None = None
        self.beat_lock_median_ms: float | None = None
        self.last_join_seconds = 0.0
        self._cpu_load = 0.0
        self._cpu_wall = 0.0
        self._cpu_seconds = 0.0
        self._perf_at = 0.0
        self._seen_underruns = 0
        self._seen_status = 0
        self._device_status = 0
        self._device_flags: list[str] = []
        self._status_lock = threading.Lock()
        self._ahead_window: list[float] = []
        self._stop_silenced = False
        self._flush_output = threading.Event()
        self._purge_after: dict[str, SongProfile] = {}
        self._seen_hashes: dict[str, str] = {}
        self._session_paths: set[str] = set()
        self._retired: set[str] = set()
        self._playlist_lock = threading.Lock()
        self._watch_stop = threading.Event()
        self._rewatching = False
        self._wanted: set[str] | None = None

    def play_device(self, device: int | None = None) -> None:
        """Play through speakers until stop or quit."""
        import sounddevice

        self._watch_playlist()
        self._start_producer()
        keys = threading.Thread(
            target=keyboard_loop, args=(self.controls, self._stop), daemon=True
        )
        keys.start()
        block = 1024
        # Keep latency low so mute/unmute is not stuck behind a long device buffer.
        latency = 0.08
        logger.info("sound feed blocking, block %s samples, latency %.2fs", block, latency)
        with sounddevice.OutputStream(
            samplerate=self.sample_rate,
            channels=2,
            dtype="float32",
            blocksize=block,
            device=device,
            latency=latency,
        ) as stream:
            self._feed_speakers(stream, block)
        self.close()

    def run_null(
        self,
        path: Path,
        *,
        seconds: float,
        realtime: bool = False,
    ) -> np.ndarray:
        """Pull ``seconds`` of audio into ``path``. Realtime paces the clock."""
        self._watch_playlist()
        if realtime:
            return self._run_null_clock(path, seconds)
        self._start_producer()
        frames = 2048
        pieces: list[np.ndarray] = []
        target = int(seconds * self.sample_rate)
        written = 0
        started = time.perf_counter()
        while self.timeline.seconds_ahead() < 0.5 and time.perf_counter() - started < 30:
            time.sleep(0.01)
        while written < target and not self.controls.stopped:
            if self.timeline.seconds_ahead() < 0.2:
                if time.perf_counter() - started > seconds + 60:
                    break
                time.sleep(0.01)
                continue
            block = self._output_block(min(frames, target - written))
            pieces.append(block)
            written += block.shape[-1]
        audio = join_time(pieces) if pieces else np.zeros(0, dtype=np.float32)
        write_wav(path, audio, self.sample_rate)
        self.close()
        return audio

    def _run_null_clock(self, path: Path, seconds: float) -> np.ndarray:
        """Pull on the wall clock. A late buffer is silence and an underrun, not a pause."""
        self._start_producer()
        frames = 2048
        pieces: list[np.ndarray] = []
        target = int(seconds * self.sample_rate)
        written = 0
        preroll = time.perf_counter()
        while self.timeline.seconds_ahead() < 0.5 and time.perf_counter() - preroll < 30:
            time.sleep(0.01)
        cpu_started = process_cpu_seconds()
        wall_started = time.perf_counter()
        next_tick = wall_started
        while written < target and not self.controls.stopped:
            now = time.perf_counter()
            if now + 0.002 < next_tick:
                self.ahead_samples.append(self.timeline.seconds_ahead())
                time.sleep(min(0.05, next_tick - now))
                continue
            count = min(frames, target - written)
            self.ahead_samples.append(self.timeline.seconds_ahead())
            block = self._output_block(count)
            pieces.append(block)
            written += count
            step = count / self.sample_rate
            next_tick += step
            if next_tick < time.perf_counter():
                next_tick = time.perf_counter() + step
        audio = join_time(pieces) if pieces else np.zeros(0, dtype=np.float32)
        write_wav(path, audio, self.sample_rate)
        wall = max(time.perf_counter() - wall_started, 1e-6)
        cpu = max(0.0, process_cpu_seconds() - cpu_started)
        ahead = self.ahead_samples or [0.0]
        longest, outside, gaps = _silent_runs(audio, self.sample_rate)
        logger.info(
            "live wall %.1fs cpu %.1fs load %.2f underruns %s fallbacks %s "
            "ahead_min %.2f ahead_median %.2f silence %.3fs outside_dip %.3fs gaps %s",
            wall,
            cpu,
            cpu / wall,
            self.timeline.underruns,
            self.fallbacks,
            min(ahead),
            statistics.median(ahead),
            longest,
            outside,
            gaps,
        )
        if self.warnings:
            logger.info("live warnings %s", " | ".join(self.warnings[-12:]))
        self.close()
        if self.analysis_queue is not None:
            self.analysis_queue.stop()
        return audio

    def close(self) -> None:
        """Stop the producer and flush the run log."""
        self._flush_purged_songs()
        self._stop.set()
        self._watch_stop.set()
        try:
            from aidj.logs.writer import finish_run

            finish_run("stopped")
        except Exception:
            logger.exception("could not finish the run log")

    def ensure_started(self) -> None:
        """Start the producer once, and resume after pause or stop."""
        paused = self.controls.paused
        stopped = self.controls.stopped
        started = self._producer_started
        self.controls.resume()
        self._stop_silenced = False
        if started and (paused or stopped):
            _emit("user.action", action="resume" if paused and not stopped else "continue")
        elif not started:
            _emit("user.action", action="play")
        if self._producer_started:
            return
        self._producer_started = True
        self._start_producer()

    def snapshot(self) -> dict[str, object]:
        """The state the web page draws: now, next, queue, and the playhead."""
        position = self.consumed_samples / self.sample_rate
        current = self._current
        elapsed = 0.0
        for start, _end, play, *_rest in self._spans:
            if start <= position:
                current = play
                elapsed = position - start
        duration = 0.0
        if current is not None:
            duration = max(0.0, current.window_end - current.window_start)
        upcoming = self._upcoming
        energy = self.planner._energy_target
        return {
            "playing": self._producer_started and not self.controls.stopped,
            "paused": self.controls.paused,
            "muted": self.controls.muted,
            "stopped": self.controls.stopped,
            "loop": self.controls.loop,
            "round": 1 if current is None else current.round_index,
            "seed": self.planner.seed,
            "energy": 0.5 if energy is None else energy,
            "join_policy": self.planner.join_policy,
            "playlist": self.playlist_path,
            "position": round(elapsed, 2),
            "now": _play_view(self, current, duration, elapsed),
            "next": _play_view(self, upcoming, 0.0, 0.0),
            "simple_mode": self.planner.simple_mode,
            "queue": self._queue_rows(current),
            "warnings": list(self.warnings[-6:]),
            "notice": self.notice,
            "notice_id": self.notice_id,
            "skipping": self._skip_waiting(),
            "beat_lock_ms": self.beat_lock_ms,
            "beat_lock_median_ms": self.beat_lock_median_ms,
            "look_ahead": round(self.timeline.seconds_ahead(), 2),
            "cpu_load": round(self.cpu_load(), 2),
            "last_join_seconds": round(self.last_join_seconds, 2),
            "underruns": self.timeline.underruns,
            "device_status": self._device_status,
            "stem_mode": "off" if self.stem_queue is None else self.stem_queue.mode,
            "stems": None if self.stem_queue is None else self.stem_queue.progress(),
        }

    def set_join_policy(self, policy: str) -> None:
        """Use ``policy`` on the next plan. The join already rendering is left alone."""
        old = self.planner.join_policy
        self.planner.set_join_policy(policy)
        if old != policy:
            _emit("config.changed", key="join_policy", old=old, new=policy, source="page")

    def _remember_device_status(self, status: object) -> None:
        """Record which sound-card flag the callback saw. The callback does not log."""
        names = (
            "output_underflow",
            "output_overflow",
            "input_underflow",
            "input_overflow",
            "priming_output",
        )
        found = [name for name in names if getattr(status, name, False)]
        flag = ",".join(found) if found else str(status)
        with self._status_lock:
            self._device_status += 1
            self._device_flags.append(flag)

    def _note_perf(self) -> None:
        """Log look-ahead and underruns from the producer. The callback only counts."""
        self._ahead_window.append(self.timeline.seconds_ahead())
        underruns = self.timeline.underruns
        if underruns > self._seen_underruns:
            _emit(
                "player.underrun",
                duration=underruns - self._seen_underruns,
                underruns=underruns,
            )
            self._seen_underruns = underruns
        with self._status_lock:
            flags = self._device_flags
            self._device_flags = []
            status = self._device_status
        if status > self._seen_status or flags:
            for flag in flags or ["unspecified"]:
                _emit(
                    "warn.audio",
                    message=f"the sound device reported {flag}",
                    exception="",
                    traceback="",
                    component="device",
                    flag=flag,
                    count=status,
                )
            self._seen_status = status
        now = time.perf_counter()
        if now - self._perf_at < 5.0:
            return
        self._perf_at = now
        ahead = self._ahead_window or [self.timeline.seconds_ahead()]
        self._ahead_window = []
        stem_state = "off"
        if self.stem_queue is not None:
            stem_state = str(self.stem_queue.effective_mode())
        waiting = 0
        if self.analysis_queue is not None:
            waiting = self.analysis_queue.waiting()
        try:
            from aidj.logs.writer import active
            from aidj.timing import working_set
        except Exception:
            return
        if active() is None:
            return
        memory = working_set()[0] / (1024 * 1024)
        active().perf(
            {
                "mix_t": f"{self.consumed_samples / self.sample_rate:.3f}",
                "look_ahead": f"{self.timeline.seconds_ahead():.3f}",
                "cpu_load": f"{self.cpu_load():.3f}",
                "memory_mb": f"{memory:.1f}",
                "underruns": underruns,
                "stem_state": stem_state,
                "analysis_queue": waiting,
                "last_join_seconds": f"{self.last_join_seconds:.3f}",
            }
        )
        _emit(
            "player.lookahead",
            minimum=round(min(ahead), 3),
            median=round(statistics.median(ahead), 3),
        )

    def _note_placed(self, play: Play, mix_start: float, mix_end: float) -> None:
        """Record the play on the master timeline."""
        try:
            from aidj.logs.record import note_placed
        except Exception:
            return
        index = self._play_index(play)
        previous = self._spans[-2][2] if len(self._spans) > 1 else None
        solo = 0.0
        audible = 0.0
        if previous is not None:
            solo = max(0.0, previous.planned_end - previous.main_start)
            audible = max(0.0, previous.planned_end - previous.window_start)
        note_placed(
            index,
            mix_start,
            mix_end,
            previous_index=None if previous is None else self._play_index(previous),
            solo_seconds=solo,
            audible_seconds=audible,
        )

    def _note_rendered(
        self,
        play: Play,
        mixed: np.ndarray,
        overlap: int,
        render_seconds: float,
    ) -> None:
        """Record the overlap that was just mixed."""
        try:
            from aidj.logs.record import note_rendered
        except Exception:
            return
        index = self._play_index(play)
        start = self._spans[-1][0] if self._spans else 0.0
        note_rendered(
            index,
            f"j{index:04d}",
            mix_start=max(0.0, start),
            overlap_seconds=overlap / self.sample_rate,
            render_seconds=render_seconds,
            audio=mixed,
            sample_rate=self.sample_rate,
            lock_max_ms=self.beat_lock_ms,
            lock_median_ms=self.beat_lock_median_ms,
        )

    def _play_index(self, play: Play) -> int:
        """Where this play sits in the plan, counting from 1."""
        matches = [
            index
            for index, item in enumerate(self.planner.history, start=1)
            if item.song_id == play.song_id and item.round_index == play.round_index
        ]
        return matches[-1] if matches else max(1, len(self.played))

    def _note_stem_budget(self) -> None:
        """Give Demucs four cores while the set is quiet, and two while it plays."""
        if self.stem_queue is None:
            return
        self.stem_queue.apply_budget(self.stem_activity() == "playing")

    def stem_activity(self) -> str:
        """Playing, paused, stopped, or idle. Auto stem mode waits while playing."""
        if not self._producer_started:
            return "idle"
        if self.controls.stopped:
            return "stopped"
        if self.controls.paused:
            return "paused"
        return "playing"

    def cpu_load(self) -> float:
        """Recent process CPU seconds divided by wall seconds."""
        now = time.perf_counter()
        cpu = process_cpu_seconds()
        if self._cpu_wall <= 0.0:
            self._cpu_wall = now
            self._cpu_seconds = cpu
            return self._cpu_load
        wall = now - self._cpu_wall
        if wall < 0.4:
            return self._cpu_load
        self._cpu_load = max(0.0, (cpu - self._cpu_seconds) / wall)
        self._cpu_wall = now
        self._cpu_seconds = cpu
        return self._cpu_load

    def stem_status(self) -> tuple[float, float]:
        """Render speed and buffered seconds for the stem queue.

        A slow render pauses stems. Once the buffer is healthy and nothing is
        rendering, the speed is treated as recovered so the queue continues.
        """
        ahead = self.timeline.seconds_ahead()
        speed = self.render_speed
        idle = time.perf_counter() - self._render_checked_at
        if speed < SAFE_RENDER_SPEED and ahead >= SAFE_AHEAD_SECONDS and idle >= 2.0:
            speed = SAFE_RENDER_SPEED
        return speed, ahead

    def stem_rank(self) -> list[str]:
        """Songs most likely to play next, soonest first."""
        ids: list[str] = []
        if self._upcoming is not None:
            ids.append(self._upcoming.song_id)
        if self._current is not None:
            ids.append(self._current.song_id)
        ids.extend(self.planner._unplayed)
        return ids

    def note_stems(self, profile: SongProfile) -> None:
        """A background stem job finished. Keep the song where it is in the set."""
        if profile.song_id in self.library:
            self.library[profile.song_id] = profile
        for index, song in enumerate(self.planner.library):
            if song.song_id == profile.song_id:
                self.planner.library[index] = profile
                break
        logger.info("stems ready for %s", _title(profile))

    def note_ready(self, profile: SongProfile) -> None:
        """Analysis finished. Mix this song in next."""
        if profile.file_path and not Path(profile.file_path).is_file():
            purge_song(profile.song_id, profile.file_hash)
            return
        if self._wanted is not None:
            digest = profile.file_hash or profile.song_id
            if digest not in self._wanted:
                logger.info("%s finished analysis after its playlist was replaced", _title(profile))
                return
        self.play_next(profile)

    def play_next(self, profile: SongProfile) -> None:
        """Put ``profile`` ahead of the song that was going to play next."""
        if not profile.status:
            profile = profile.model_copy(update={"status": "ready_fast"})
        self.library[profile.song_id] = profile
        self._retired.discard(profile.song_id)
        self.pending = [
            item
            for item in self.pending
            if not (profile.file_path and same_path(item.get("path", ""), profile.file_path))
        ]
        with self._plan_lock:
            playing = self._current.song_id if self._current is not None else ""
            if self._current is None or playing == profile.song_id:
                self.planner.add_song(profile)
                return
            if self._upcoming is not None and self._upcoming.song_id == profile.song_id:
                return
            if self._upcoming is not None:
                self.planner.release_last(self._upcoming.song_id)
                planned = self.planner.plan_specific(profile)
                self._upcoming = planned or self.planner.next_play()
                logger.info("next song is now %s", _title(profile))
                return
            self._force_next = profile
            self.planner.add_song(profile)
            logger.info("next song is now %s", _title(profile))

    def play_now(self, song_id: str) -> None:
        """Start the smooth mix into ``song_id`` at the playhead, not at the planned exit."""
        profile = None if song_id in self._retired else self.library.get(song_id)
        if profile is None:
            self._warn("that song is not ready to mix")
            return
        if profile.status in {"queued", "analyzing", "failed"}:
            self._warn(f"{_title(profile)} is still {profile.status}")
            return
        if self._current is not None and self._current.song_id == song_id:
            return
        _emit("user.action", action="play_next", song=song_id[:8])
        self.play_next(profile)
        with self._plan_lock:
            self._mix_now = self._upcoming is not None or self._force_next is not None
        if self.controls.paused:
            self.controls.resume()

    def accept_file(self, path: Path) -> None:
        """Take a file from the playlist. A ready song mixes next. A new file is analyzed first."""
        if not path.is_file():
            self._warn(f"song not found: {path}")
            self._remember_pending(path, "failed")
            return
        try:
            digest = compute_file_hash(path)
        except OSError as exc:
            self._warn(f"could not read {path.name}: {exc}")
            self._remember_pending(path, "failed")
            return
        if self._wanted is not None:
            self._wanted.add(digest)
        profile = get_profile_by_hash(digest)
        if profile is None:
            self._remember_session_path(path)
            self._remember_pending(path, "analyzing")
            if self.analysis_queue is not None:
                self.analysis_queue.enqueue(path)
            self._warn(f"analyzing {path.name}; it will mix in next")
            return
        if not same_path(profile.file_path, path):
            profile = profile.model_copy(update={"file_path": str(path)})
        self._remember_session_path(path)
        self.play_next(profile)

    def replace_playlist(self, source: str | Path) -> bool:
        """Swap the queue for the songs in ``source``. The playing song finishes first."""
        from aidj.decision.rules_v0 import _ready
        from aidj.session.playlist import load_playlist_hashes

        with self._playlist_lock:
            folder = Path(source)
            if not folder.exists():
                self._warn(f"playlist not found: {source}")
                self._notify(f"Playlist not found: {source}")
                return False
            files = load_playlist_hashes(folder)
            if not files:
                self._warn(f"no songs found in {source}")
                self._notify(f"No songs found in {folder.name}. The current list stays.")
                return False
            ready: list[SongProfile] = []
            waiting: list[Path] = []
            wanted: set[str] = set()
            for path, digest in files:
                wanted.add(digest)
                profile = get_profile_by_hash(digest)
                if profile is None or not _ready(profile):
                    waiting.append(path)
                    continue
                if not same_path(profile.file_path, path):
                    profile = profile.model_copy(update={"file_path": str(path)})
                if not profile.status:
                    profile = profile.model_copy(update={"status": "ready_fast"})
                ready.append(profile)
            was_watching = self._watching or self._rewatching
            self._watch_stop.set()
            self._watching = False
            self.playlist_path = str(folder)
            self._session_paths.clear()
            self._wanted = wanted
            if self.analysis_queue is not None:
                self.analysis_queue.clear()
            keep = {song.song_id for song in ready}
            with self._plan_lock:
                self._retired = {song_id for song_id in self.library if song_id not in keep}
                for song in ready:
                    self.library[song.song_id] = song
                self.pending = []
                self._force_next = None
                self._mix_now = False
                had_upcoming = self._upcoming is not None
                if self._upcoming is not None:
                    self.planner.release_last(self._upcoming.song_id)
                    self._upcoming = None
                self.planner.replace_library(ready)
                if had_upcoming:
                    self._upcoming = self.planner.next_play()
            for path in waiting:
                self._remember_pending(path, "analyzing")
                if self.analysis_queue is not None:
                    self.analysis_queue.enqueue(path)
            self._drop_retired_audio()
            logger.info(
                "playlist replaced with %s: %s ready, %s analyzing",
                folder,
                len(ready),
                len(waiting),
            )
            message = f"Loaded {folder.name}: {len(ready) + len(waiting)} songs."
            if waiting:
                message += f" {len(waiting)} are being analyzed."
            self._notify(message)
            if was_watching:
                self._rewatching = True
                threading.Thread(
                    target=self._rewatch, args=(str(folder),), name="playlist-rewatch", daemon=True
                ).start()
            return True

    def _rewatch(self, source: str) -> None:
        """Start watching a newly loaded playlist without holding up the page."""
        with self._playlist_lock:
            if self.playlist_path == source and not self._stop.is_set():
                self._watch_playlist()
                self._rewatching = False

    def _queue_rows(self, current: Play | None) -> list[dict[str, object]]:
        """Queue rows with this round's remaining songs first, best match at the top."""
        profile = None if current is None else self.library.get(current.song_id)
        upcoming_id = "" if self._upcoming is None else self._upcoming.song_id
        rows: list[dict[str, object]] = []
        for song in list(self.library.values()):
            if song.song_id in self._retired:
                continue
            score = None
            if profile is not None and song.song_id != profile.song_id:
                score = self.planner._adjusted(profile, song)
            waiting = song.song_id in self.planner._unplayed or song.song_id == upcoming_id
            rows.append(
                {
                    "title": _title(song),
                    "status": song.status or "ready_fast",
                    "song_id": song.song_id,
                    "start_label": _start_label(song),
                    "duration": round(float(song.duration or 0.0), 2),
                    "score": None if score is None else round(float(score), 3),
                    "waiting": waiting,
                }
            )
        rows.sort(
            key=lambda row: (
                0 if row["waiting"] else 1,
                -(row["score"] or 0.0),
                str(row["title"]),
            )
        )
        return rows + list(self.pending)

    def _still_listed(self, play: Play | None) -> Play | None:
        """Replace a follower planned before the playlist was swapped. Hold ``_plan_lock``."""
        if play is None or play.song_id not in self._retired:
            return play
        self.planner.release_last(play.song_id)
        return self.planner.next_play()

    def _drop_retired_audio(self) -> None:
        """Free decoded audio of songs that left the playlist and are not in use."""
        live = {play.song_id for play in (self._current, self._upcoming) if play is not None}
        live.update(span[2].song_id for span in self._spans[-3:])
        for song_id in list(self._retired):
            if song_id not in live:
                self.audio_for.pop(song_id, None)

    def on_playlist_change(self, added: list[Path], removed: list[Path]) -> None:
        """Files dropped into the playlist join next. Missing files lose their stored data."""
        if added or removed:
            _emit(
                "playlist.changed",
                added=[path.name for path in added],
                removed=[path.name for path in removed],
            )
        for path in added:
            self.accept_file(path)
        for path in removed:
            self.forget_file(path)

    def forget_file(self, path: Path) -> None:
        """Drop a file that left the playlist and delete its stored data when unused."""
        self.pending = [
            item for item in self.pending if not same_path(str(item.get("path", "")), path)
        ]
        self._session_paths = {
            item for item in self._session_paths if not same_path(item, path)
        }
        match = self._song_for_missing_path(path)
        if match is None:
            return
        if hash_still_in_playlist(match.file_hash, self.playlist_path):
            if self._current is None or self._current.song_id != match.song_id:
                self.remove_song(match.song_id)
            return
        if self._current is not None and self._current.song_id == match.song_id:
            self._purge_after[match.song_id] = match
            self.planner.remove_song(match.song_id)
            self.controls.request_skip()
            self._warn(f"{path.name} was deleted; mixing next")
            return
        self.remove_song(match.song_id)
        purge_song(match.song_id, match.file_hash)

    def remove_song(self, song_id: str) -> None:
        """Stop choosing ``song_id``. The window already playing still finishes."""
        if not song_id:
            return
        if self._current is not None and self._current.song_id == song_id:
            self._warn("that song is playing; skip it, or wait for the mix")
            return
        self.pending = [item for item in self.pending if item.get("song_id") != song_id]
        self.library.pop(song_id, None)
        self.audio_for.pop(song_id, None)
        with self._plan_lock:
            if self._upcoming is not None and self._upcoming.song_id == song_id:
                self.planner.release_last(song_id)
                self._upcoming = self.planner.next_play()
            self.planner.remove_song(song_id)

    def _flush_purged_songs(self) -> None:
        """Delete stored data after a missing song is no longer playing or mixing."""
        if not self._purge_after:
            return
        live = {
            play.song_id
            for play in (self._current, self._upcoming)
            if play is not None
        }
        finished = [song_id for song_id in self._purge_after if song_id not in live]
        for song_id in finished:
            profile = self._purge_after.pop(song_id)
            self.library.pop(song_id, None)
            self.audio_for.pop(song_id, None)
            purge_song(profile.song_id, profile.file_hash)

    def _song_for_missing_path(self, path: Path) -> SongProfile | None:
        """Find the song that lived at ``path``, using the hash remembered while it existed."""
        keys = {str(path).casefold()}
        try:
            keys.add(str(path.resolve()).casefold())
        except OSError:
            pass
        digest = next((self._seen_hashes[key] for key in keys if key in self._seen_hashes), "")
        if digest:
            found = self.library.get(digest) or get_profile_by_hash(digest)
            if found is not None:
                return found
        return profile_for_path(path, list(self.library.values())) or profile_for_path(path)

    def _remember_playlist_files(self) -> None:
        """Remember the hash of every playlist file that is present now."""
        from aidj.session.playlist import load_playlist

        remembered: dict[str, str] = {}
        files: list[Path] = []
        if self.playlist_path:
            files.extend(load_playlist(self.playlist_path))
        files.extend(self.session_files())
        for item in files:
            try:
                digest = compute_file_hash(item)
            except OSError:
                continue
            remembered[str(item).casefold()] = digest
            try:
                remembered[str(item.resolve()).casefold()] = digest
            except OSError:
                pass
        self._seen_hashes = remembered

    def session_files(self) -> list[Path]:
        """Subfolder songs added for this running session."""
        return [Path(item) for item in sorted(self._session_paths)]

    def _remember_session_path(self, path: Path) -> None:
        """Keep a subfolder song in the session watch list."""
        root = Path(self.playlist_path) if self.playlist_path else None
        if root is None or not root.is_dir():
            return
        try:
            resolved = path.resolve()
            folder = root.resolve()
        except OSError:
            return
        if resolved.parent == folder:
            return
        if folder not in resolved.parents:
            return
        self._session_paths.add(str(resolved))

    def _remember_pending(self, path: Path, status: str) -> None:
        """Show one queue row for a file that is not ready yet."""
        key = str(path)
        self.pending = [item for item in self.pending if item.get("path") != key]
        self.pending.append({"title": path.name, "status": status, "song_id": "", "path": key})

    def _watch_playlist(self) -> None:
        """Notice files added to the playlist folder while the set is playing."""
        if self._watching or not self.playlist_path:
            return
        self._watching = True
        self._remember_playlist_files()
        flag = threading.Event()
        self._watch_stop = flag

        def _changed(added: list[Path], removed: list[Path]) -> None:
            """Ignore a poll that finished after this playlist was replaced."""
            with self._playlist_lock:
                if flag.is_set():
                    return
                self._on_watched_playlist(added, removed)

        watch(
            self.playlist_path,
            _changed,
            stop=flag,
            extra_paths=self.session_files,
        )

    def _on_watched_playlist(self, added: list[Path], removed: list[Path]) -> None:
        """Handle one playlist poll, then remember the files that remain."""
        self.on_playlist_change(added, removed)
        self._remember_playlist_files()

    def set_mute(self, enabled: bool) -> None:
        """Mute or unmute immediately, flushing audio already queued to the device."""
        self.controls.set_mute(enabled)

    def seek_by(self, delta: float) -> None:
        """Skip ``delta`` seconds inside the song under the playhead."""
        _play, _span_start, elapsed, _duration, _span_end = self._playhead_window()
        self.seek_to(elapsed + float(delta))

    def seek_to(self, position: float) -> None:
        """Jump inside the current song window. ``position`` is seconds from its start.

        Forward seeks drop prepared samples when the buffer already holds that
        stretch. Near the exit, hand off to the normal skip mix so the blend
        stays intact. Backward seeks rebuild the rest of the window.
        """
        play, span_start, elapsed, duration, span_end = self._playhead_window()
        if play is None or duration <= 0.0:
            self._warn("nothing is playing to seek in")
            return
        target = min(max(0.0, float(position)), max(0.0, duration - 0.15))
        delta = target - elapsed
        if abs(delta) < 0.04:
            return
        _emit(
            "user.action",
            action="seek",
            position=round(target, 2),
            delta=round(delta, 2),
            song=play.song_id[:8],
        )
        handoff = _mix_handoff_seconds(play, self._upcoming)
        if delta > 0.0 and duration - target <= handoff:
            if self._ride_into_buffered_mix(span_start, duration, span_end):
                return
            self._notify("Near the end — mixing next")
            self.controls.request_skip()
            return
        if delta > 0.0:
            master = self.consumed_samples / self.sample_rate
            span_left = max(0.0, span_end - master - 0.05)
            droppable = max(0.0, min(self.timeline.seconds_ahead() - 0.25, span_left))
            if delta <= droppable + 1e-6:
                self.timeline.drop(delta)
                self.consumed_samples += int(round(delta * self.sample_rate))
                self._notify(_seek_notice(target))
                return
            if droppable >= 0.04 and target > elapsed + droppable:
                # Take the buffered jump first, then rebuild the rest.
                self.timeline.drop(droppable)
                self.consumed_samples += int(round(droppable * self.sample_rate))
                elapsed = elapsed + droppable
        if self._current is not None and self._current.song_id != play.song_id:
            self._warn("seek past the buffered part is not available near a mix")
            return
        self._rebuild_from(play, span_start, target)

    def _ride_into_buffered_mix(
        self,
        span_start: float,
        duration: float,
        span_end: float,
    ) -> bool:
        """If the planned join is already rendered, drop into it instead of rebuilding."""
        master = self.consumed_samples / self.sample_rate
        song_tail = span_start + duration
        if span_end <= song_tail + 1.0:
            return False
        drop_to = min(span_end - 0.5, max(master, song_tail - 2.0))
        drop_by = drop_to - master
        if drop_by < 0.04:
            return False
        self.timeline.drop(drop_by)
        self.consumed_samples += int(round(drop_by * self.sample_rate))
        self._notify("Into the mix")
        return True

    def _playhead_window(
        self,
    ) -> tuple[Play | None, float, float, float, float]:
        """The song under the playhead, its span start, elapsed, duration, and span end."""
        master = self.consumed_samples / self.sample_rate
        play = self._current
        span_start = master
        span_end = master
        elapsed = 0.0
        for start, end, item, *_rest in self._spans:
            if start <= master:
                play = item
                span_start = start
                span_end = end
                elapsed = master - start
        duration = 0.0 if play is None else max(0.0, play.window_end - play.window_start)
        return play, span_start, elapsed, duration, span_end

    def _rebuild_from(self, play: Play, span_start: float, target: float) -> None:
        """Replace the waiting buffer with this song from ``target`` onward."""
        if play.song_id not in self.library and play.song_id not in self.audio_for:
            self._warn("could not seek there")
            return
        song_time = play.window_start + target
        if song_time >= play.window_end - 0.05:
            self._warn("already at the end of this window")
            return
        remaining = play.model_copy(update={"window_start": song_time})
        try:
            mapped = self._mapped(remaining, None, fade_in=0.0)
        except Exception as exc:
            self._warn(f"could not seek there: {exc}")
            return
        if mapped.audio.size == 0:
            self._warn("could not seek there")
            return
        with self._plan_lock:
            self.timeline.replace_buffer(mapped.audio)
            new_master = span_start + target
            self.consumed_samples = int(round(new_master * self.sample_rate))
            kept = [item for item in self._spans if item[0] < span_start - 1e-9]
            end = new_master + mapped.audio.shape[-1] / self.sample_rate
            kept.append((span_start, end, play, mapped.curve, span_start))
            self._spans = kept
            self.rendered_seconds = end
            self._tempo = mapped.curve
            self._tempo_origin = span_start
            self._exit_samples = mapped.exit_samples
            # The wiped join must be planned again from this song.
            if self._current is None or self._current.song_id == play.song_id:
                self._current = play
                if self._upcoming is None and self.controls.loop:
                    self._upcoming = self.planner.next_play()
        self._notify(_seek_notice(target))

    def submit_rating(self, score: int, tags: list[str], note: str = "") -> None:
        """Save a rating for the latest transition and surface a warning if it is too early."""
        if len(self.played) < 2:
            self._notify("Not saved yet. Let two songs play, then rate the mix.")
            self._warn("Rate a transition after two songs have played.")
            return
        previous, current = self.played[-2], self.played[-1]
        save_rating(
            {"from_song": previous.song_id, "to_song": current.song_id, "move": current.move},
            tags=tags,
            rating=score,
            note=note,
        )
        names = ", ".join(tag.replace("_", " ") for tag in tags) or "no tags"
        self._notify(f"Saved. Rating {score} ({names}).")
        _emit("user.rating", rating=score, tags=tags, note=note)

    def _notify(self, message: str) -> None:
        """A short confirmation the page can show once."""
        self.notice_id += 1
        self.notice = message

    def _warn(self, message: str) -> None:
        """Remember a short warning for the page."""
        logger.warning(message)
        self.warnings.append(message)
        _emit("warn.player", message=message, exception="", traceback="", component="player")

    def _start_producer(self) -> None:
        """Fill the timeline on a background thread."""
        self._producer_started = True
        threading.Thread(target=self._produce, name="live-producer", daemon=True).start()

    def _prefetch(self, play: Play | None) -> None:
        """Read the next song into memory while the current one is already buffered.

        Doing this read early keeps the speakers from repeating a beat later,
        when the program would otherwise be busy in the middle of the song.
        """
        if play is None or play.song_id in self.audio_for:
            return
        profile = self.library.get(play.song_id)
        if profile is None:
            return
        self.audio_for[play.song_id] = load_song_audio(profile, self.sample_rate)

    def _produce(self) -> None:
        """Render the next window whenever the lead drops under 30 seconds."""
        try:
            first = self.planner.next_play()
            if first is None:
                logger.error("no ready song")
                self._stop.set()
                return
            self._current = first
            self.played.append(first)
            with self._plan_lock:
                self._upcoming = self.planner.next_play()
            opening = self._mapped(first, self._upcoming, fade_in=1.5)
            self.timeline.write(opening.audio)
            self._place(first, opening.audio, 0, opening, 0.0)
            self._prefetch(self._upcoming)
            while not self._stop.is_set() and self.controls.loop:
                self._note_stem_budget()
                self._note_perf()
                self._save_rating()
                if self.controls.paused or self.controls.stopped:
                    self._flush_purged_songs()
                    time.sleep(0.05)
                    continue
                self._flush_purged_songs()
                if self._consider_skip():
                    self._begin_skip()
                    continue
                if self._mix_now:
                    self._mix_now = False
                    with self._plan_lock:
                        chosen = self._upcoming or (
                            None
                            if self._force_next is None
                            else self.planner.plan_specific(self._force_next)
                        )
                        self._upcoming = None
                        self._force_next = None
                    if chosen is not None:
                        with self._plan_lock:
                            follower = self.planner.next_play() if self.controls.loop else None
                        chosen = self._mix_immediately(chosen, follower)
                        self._current = chosen
                        self.played.append(chosen)
                        with self._plan_lock:
                            self._upcoming = self._still_listed(follower)
                        self._flush_purged_songs()
                        continue
                if self.timeline.seconds_ahead() >= 30.0:
                    time.sleep(0.02)
                    continue
                with self._plan_lock:
                    nxt = self._upcoming
                    self._upcoming = None
                    if nxt is None and self._force_next is not None:
                        nxt = self.planner.plan_specific(self._force_next)
                        self._force_next = None
                    elif nxt is None:
                        nxt = self.planner.next_play()
                if nxt is None:
                    self.fallbacks += 1
                    _emit(
                        "player.fallback",
                        reason="nothing ready",
                        action="hold the current song",
                    )
                    self._warn("nothing ready, holding the current song")
                    self.timeline.write(self._hold())
                    continue
                if self._late():
                    continue
                with self._plan_lock:
                    forced = self._force_next
                    self._force_next = None
                    if not self.controls.loop:
                        follower = None
                    elif forced is not None:
                        follower = self.planner.plan_specific(forced)
                    else:
                        follower = self.planner.next_play()
                    self._upcoming = follower
                nxt = self._join(nxt, follower)
                self._current = nxt
                self.played.append(nxt)
                self._prefetch(follower)
                self._flush_purged_songs()
        except Exception:
            logger.exception("producer failed; holding the current song")
            self.fallbacks += 1
            self.timeline.write(self._hold())

    def _late(self) -> bool:
        """Hold the current song when the next window is not ready in time."""
        if self.render_delay:
            time.sleep(self.render_delay)
        if self.timeline.seconds_ahead() >= 5.0:
            return False
        self.fallbacks += 1
        self._warn("render was late, holding the current song")
        self.timeline.write(self._hold())
        return True

    def _mix_immediately(
        self,
        play: Play,
        following: Play | None = None,
        *,
        soon: float | None = None,
    ) -> Play:
        """Mix from the next downbeat, on a whole number of bars, then swap it in.

        The planned join already starts both songs on a downbeat. Play next was
        starting at the playhead, so the two grids landed on different beats.
        When the outgoing tempo has to move, the lead glides there before the mix.
        """
        started = self.consumed_samples
        current, song_time, start_rate = self._at_playhead()
        outgoing = self.library.get(current.song_id) if current is not None else None
        incoming = self.library.get(play.song_id)
        kind = _kind(play.move)
        out_bpm = _bpm_at(outgoing, song_time)
        in_bpm = _bpm_at(incoming, play.window_start)
        stretch_a, _stretch_b, _move_bpm = _beat_stretch(kind, out_bpm, in_bpm)
        if soon is None:
            downbeat = self._downbeat_after_glide(
                outgoing, song_time, out_bpm, start_rate, stretch_a
            )
        else:
            downbeat = _skip_target(outgoing, song_time, soon)
        entry = _entry_downbeat(incoming, play.window_start)
        out_bpm = _bpm_at(outgoing, downbeat)
        in_bpm = _bpm_at(incoming, entry)
        stretch_a, stretch_b, move_bpm = _beat_stretch(kind, out_bpm, in_bpm)
        exit_rate = snap_ratio(1.0 + stretch_a)
        entry_rate = snap_ratio(1.0 + stretch_b)
        if soon is None:
            downbeat = self._downbeat_after_glide(
                outgoing, song_time, out_bpm, start_rate, exit_rate - 1.0
            )
        else:
            downbeat = _skip_target(outgoing, song_time, soon)
        lead = max(0.0, downbeat - song_time)
        planned = play.transition_seconds
        seconds = planned if planned > 0.05 else _mix_seconds(move_bpm)
        play, entry, kind = self._lock_immediate(
            play,
            following,
            outgoing,
            incoming,
            downbeat=downbeat,
            entry=entry,
            seconds=seconds,
            exit_rate=exit_rate,
            entry_rate=entry_rate,
            out_bpm=out_bpm,
            in_bpm=in_bpm,
            kind=kind,
        )
        if play.simple:
            exit_rate = snap_ratio(1.0 + play.stretch_outgoing)
            entry_rate = snap_ratio(1.0 + play.stretch_incoming)
        lead_audio = self._lead(current, song_time, lead, start_rate, exit_rate)
        if current is None:
            outgoing_clip = lead_audio
        else:
            outgoing_clip = self._slice(current, downbeat, seconds)
        incoming_clip = self._slice(play, entry, seconds + (play.window_end - entry))
        exit_stretch = 0.0 if following is None else following.stretch_outgoing
        exit_overlap = 0.0 if following is None else following.transition_seconds
        mapped = map_window(
            incoming_clip,
            self.sample_rate,
            curve_for_stretches(
                incoming_clip.shape[-1] / self.sample_rate,
                in_bpm,
                entry_rate - 1.0,
                exit_stretch,
                seconds,
                exit_overlap,
            ),
        )
        overlap = min(outgoing_clip.shape[-1], max(mapped.entry_samples, 1))
        if overlap < self.sample_rate // 5 or mapped.audio.size == 0:
            audio = join_time([lead_audio, mapped.audio]) if n_samples(lead_audio) else mapped.audio
            mixed_len = 0
            entry_samples = 0
        else:
            head = take(mapped.audio, 0, mapped.entry_samples or overlap)
            outgoing_piece = take(outgoing_clip, 0, overlap)
            if play.simple:
                mixed = ducked_blend(outgoing_piece, head, self.sample_rate)
            else:
                mixed = render_prepared_move(
                    kind,
                    outgoing_piece,
                    head,
                    self.sample_rate,
                    bpm=move_bpm,
                    stretch_outgoing=exit_rate - 1.0,
                    stretch_incoming=0.0,
                ).audio
            mixed = collapse_mono(mixed)
            body = take(mapped.audio, mapped.entry_samples or overlap)
            audio = join_time([lead_audio, mixed, body])
            mixed_len = mixed.shape[-1]
            entry_samples = mapped.entry_samples or overlap
        played = max(0, self.consumed_samples - started)
        if played < n_samples(audio):
            audio = take(audio, played)
        self.timeline.replace_buffer(audio)
        at = self.consumed_samples / self.sample_rate
        origin = started / self.sample_rate + lead_audio.shape[-1] / self.sample_rate
        if entry_samples:
            origin += mixed_len / self.sample_rate - entry_samples / self.sample_rate
        end = at + audio.shape[-1] / self.sample_rate
        self._spans.append((at, end, play, mapped.curve, origin))
        self._tempo = mapped.curve
        self._tempo_origin = origin
        self._exit_samples = mapped.exit_samples
        if soon is not None:
            played_lead = max(0, lead_audio.shape[-1] - played)
            self._skip_mix_at = at + played_lead / self.sample_rate
            self.skipping = True
        log_curve(_title(incoming), mapped.curve)
        logger.info(
            "mixing now into %s on the downbeat at %.2fs",
            _title(incoming),
            downbeat,
        )
        return play

    def _lock_immediate(
        self,
        play: Play,
        following: Play | None,
        outgoing: SongProfile | None,
        incoming: SongProfile | None,
        *,
        downbeat: float,
        entry: float,
        seconds: float,
        exit_rate: float,
        entry_rate: float,
        out_bpm: float,
        in_bpm: float,
        kind: TransitionType,
    ) -> tuple[Play, float, TransitionType]:
        """Measure the mix, shift the incoming start once, and remember the gap."""
        if outgoing is None or incoming is None:
            return play, entry, kind
        tail = play.window_end - entry
        clip = seconds + tail if tail > 0.0 else seconds
        exit_stretch = 0.0 if following is None else following.stretch_outgoing
        exit_overlap = 0.0 if following is None else following.transition_seconds

        def built(at: float, move: str) -> BeatLock:
            return beat_lock_error(
                immediate_join(
                    outgoing_beats=song_beats(outgoing),
                    incoming_beats=song_beats(incoming),
                    downbeat=downbeat,
                    entry=at,
                    seconds=seconds,
                    exit_rate=exit_rate,
                    entry_rate=entry_rate,
                    outgoing_bpm=out_bpm,
                    incoming_bpm=in_bpm,
                    move=move,
                    incoming_duration=clip,
                    exit_stretch=exit_stretch,
                    exit_overlap=exit_overlap,
                )
            )

        guard_lock = built(entry, kind.value)
        if guard_lock.maximum_ms > LOCK_LIMIT_MS and guard_lock.count:
            entry = max(0.0, entry + guard_lock.shift_source_seconds)
            if incoming.duration > 0:
                entry = min(entry, max(0.0, incoming.duration - 0.5))
            if entry < play.window_start:
                play = play.model_copy(update={"window_start": max(0.0, entry)})
        final = built(entry, kind.value)
        if final.maximum_ms > LOCK_LIMIT_MS and kind in BEATMATCHED_MOVES:
            previous_move = kind.value
            if play.simple:
                kind = TransitionType.long_crossfade
                play = play.model_copy(
                    update={
                        "move": kind.value,
                        "outgoing_lowpass": False,
                        "stretch_incoming": 0.0,
                        "stretch_outgoing": 0.0,
                    }
                )
            else:
                kind = TransitionType.echo_cut_drop
                play = play.model_copy(update={"move": kind.value})
            logger.warning(
                "beat lock %.1f ms after one shift, using %s",
                final.maximum_ms,
                kind.value,
            )
            _emit(
                "join.downgraded",
                **{
                    "from": previous_move,
                    "to": kind.value,
                    "reason": "beat lock",
                },
            )
        elif final.count:
            logger.info(
                "beat lock max %.1f ms median %.1f ms",
                final.maximum_ms,
                final.median_ms,
            )
        if final.count or final.maximum_ms > LOCK_LIMIT_MS:
            self._remember_lock(final)
        return play, entry, kind

    def _remember_lock(self, lock: BeatLock) -> None:
        """Keep the latest overlap gap for the page."""
        self.beat_lock_ms = round(lock.maximum_ms, 1)
        self.beat_lock_median_ms = round(lock.median_ms, 1)

    def _join(self, play: Play, following: Play | None = None) -> Play:
        """Mix ``play`` onto the tail that is already buffered."""
        started = time.perf_counter()
        current = self._current
        if (
            current is not None
            and play.transition_seconds > 0.05
            and current.song_id in self.library
            and play.song_id in self.library
        ):
            play, lock = correct_planned(
                current,
                play,
                self.library[current.song_id],
                self.library[play.song_id],
            )
            self._remember_lock(lock)
        mapped = self._mapped(play, following, fade_in=0.0)
        window = mapped.audio
        ready = int(self.timeline.seconds_ahead() * self.sample_rate)
        overlap = min(self._exit_samples, mapped.entry_samples, window.shape[-1] // 2, ready)
        if overlap < self.sample_rate // 5:
            self.timeline.write(window)
            self._place(play, window, 0, mapped, self.rendered_seconds)
            self._note_render_speed(window, started)
            _emit("player.fallback", reason="overlap too short", action="write the window")
            return play
        current = self._current
        bpm = 120.0
        if current and current.song_id in self.library:
            bpm = _bpm(self.library[current.song_id])
        outgoing_audio = self.timeline.peek_tail(overlap)
        incoming_audio = take(window, 0, overlap)
        if play.simple:
            mixed = ducked_blend(outgoing_audio, incoming_audio, self.sample_rate)
            logger.info(
                "plain overlap into %s, no filter",
                _title(self.library.get(play.song_id)),
            )
        else:
            if play.outgoing_lowpass:
                outgoing_audio = lowpass(outgoing_audio, self.sample_rate, settings.move_lowcut_hz)
            if play.vocal_mode == "estimate" or play.fade_outgoing_vocals:
                outgoing_audio = fade_vocal_band(outgoing_audio, self.sample_rate)
            mixed = render_prepared_move(
                _kind(play.move),
                outgoing_audio,
                incoming_audio,
                self.sample_rate,
                bpm=bpm,
                stretch_outgoing=0.0,
                stretch_incoming=0.0,
            ).audio
        mixed = collapse_mono(mixed)
        body = take(window, overlap)
        joined = join_time([mixed, body])
        self.timeline.replace_tail(joined, overlap)
        origin = self.rendered_seconds - overlap / self.sample_rate
        origin += mixed.shape[-1] / self.sample_rate - overlap / self.sample_rate
        self._place(play, joined, overlap, mapped, origin)
        self._note_render_speed(window, started)
        self._note_rendered(play, mixed, overlap, time.perf_counter() - started)
        return play

    def _note_render_speed(self, window: np.ndarray, started: float) -> None:
        """Remember how fast the last window rendered, in multiples of realtime."""
        elapsed = time.perf_counter() - started
        music = window.shape[-1] / self.sample_rate
        if elapsed <= 0:
            return
        self.render_speed = music / elapsed
        self.last_join_seconds = elapsed
        self._render_checked_at = time.perf_counter()
        if self.render_speed < SAFE_RENDER_SPEED:
            logger.warning("render speed %.2fx is below 3x realtime", self.render_speed)
            _emit(
                "warn.render",
                message=f"render speed {self.render_speed:.2f}x is below 3x realtime",
                exception="",
                traceback="",
                component="player",
            )

    def _playing(self) -> tuple[Play | None, float]:
        """The song under the playhead, and the time inside that song."""
        play, song_time, _rate = self._at_playhead()
        return play, song_time

    def _at_playhead(self) -> tuple[Play | None, float, float]:
        """The song, its source time, and the stretch the listener is hearing."""
        position = self.consumed_samples / self.sample_rate
        current = self._current
        song_time = 0.0 if current is None else current.window_start
        curve: TempoMap | None = None
        origin = 0.0
        for start, _end, play, *extra in self._spans:
            if start <= position:
                current = play
                song_time = play.window_start + (position - start)
                curve = extra[0] if extra else None
                origin = float(extra[1]) if len(extra) > 1 else start
        if curve is not None and current is not None:
            output_time = position - origin
            song_time = current.window_start + curve.source_at_output(output_time)
            return current, song_time, curve.rate_at_output(output_time)
        return current, song_time, 1.0

    def _skip_waiting(self) -> bool:
        """True until the playhead reaches the downbeat the skip is mixing on."""
        if not self.skipping:
            return False
        if self._skip_mix_at <= 0.0:
            return True
        return self.consumed_samples / self.sample_rate + 0.02 < self._skip_mix_at

    def _consider_skip(self) -> bool:
        """Accept one skip. A press within one second, or during a render, does not start a mix."""
        if not self.controls.skip_requested:
            return False
        pressed = self.controls.skip_at
        if pressed - self._skip_accepted_at < 1.0:
            self.controls.take_skip()
            logger.info("skip ignored")
            return False
        self.controls.take_skip()
        self._skip_accepted_at = pressed
        self.skipping = True
        if self._rendering:
            self._skip_again = True
            logger.info("skip during join")
            return False
        return True

    def _begin_skip(self) -> None:
        """Mix the planned next song at the next downbeat. Waiting audio stays in the buffer."""
        with self._plan_lock:
            chosen = self._upcoming or (
                None if self._force_next is None else self.planner.plan_specific(self._force_next)
            )
            self._upcoming = None
            self._force_next = None
        if chosen is None:
            self.skipping = False
            self._warn("nothing ready to skip to")
            return
        self._rendering = True
        try:
            with self._plan_lock:
                follower = self.planner.next_play() if self.controls.loop else None
            chosen = self._mix_immediately(chosen, follower, soon=4.0)
            self._current = chosen
            self.played.append(chosen)
            with self._plan_lock:
                self._upcoming = self._still_listed(follower)
            self._flush_purged_songs()
        finally:
            self._rendering = False
        if self._skip_again or self._queued_during_join():
            self._skip_again = False
            self._begin_skip()

    def _queued_during_join(self) -> bool:
        """One skip that arrived while the join was rendering, and not within the one-second gap."""
        pressed = self.controls.skip_at if self.controls.skip_requested else 0.0
        if pressed <= 0.0:
            return False
        if pressed - self._skip_accepted_at < 1.0:
            self.controls.take_skip()
            logger.info("skip ignored")
            return False
        self.controls.take_skip()
        self._skip_accepted_at = pressed
        self.skipping = True
        return True

    def _downbeat_after_glide(
        self,
        profile: SongProfile | None,
        song_time: float,
        bpm: float,
        start_rate: float,
        stretch: float,
    ) -> float:
        """The next downbeat, delayed when the tempo still has to glide there."""
        glide = glide_seconds(bpm, start_rate, snap_ratio(1.0 + stretch))
        if glide <= 0.0:
            return _next_downbeat(profile, song_time)
        bar = 240.0 / bpm if bpm else 2.0
        downbeat = _next_downbeat(profile, song_time + glide)
        if downbeat < song_time + glide - 0.05:
            downbeat += bar
        return downbeat

    def _lead(
        self,
        play: Play | None,
        song_time: float,
        lead: float,
        start_rate: float,
        exit_rate: float,
    ) -> np.ndarray:
        """The audio up to the mix. A real tempo change glides instead of stepping."""
        count = int(round(lead * self.sample_rate))
        if play is None or abs(start_rate - exit_rate) <= 1e-4:
            return take(self.timeline.copy_front(count), 0, count)
        raw = self._slice(play, song_time, lead)
        if n_samples(raw) < 2:
            return raw
        with stage("time_stretch"):
            glided = glide_stretch(raw, self.sample_rate, start_rate, exit_rate)
        return collapse_mono(glided)

    def _mapped(self, play: Play, following: Play | None, *, fade_in: float) -> MappedWindow:
        """The play's window on its curve. The exit ratio comes from the next play."""
        window = self._window(play, fade_in=0.0)
        profile = self.library[play.song_id]
        exit_stretch = 0.0 if following is None else following.stretch_outgoing
        exit_overlap = 0.0 if following is None else following.transition_seconds
        curve = curve_for_stretches(
            window.shape[-1] / self.sample_rate,
            _bpm(profile),
            play.stretch_incoming,
            exit_stretch,
            play.transition_seconds,
            exit_overlap,
        )
        mapped = map_window(window, self.sample_rate, curve)
        if fade_in > 0 and mapped.audio.size:
            audio = apply_ramps(mapped.audio, self.sample_rate, fade_in=fade_in)
            mapped = MappedWindow(audio, mapped.entry_samples, mapped.exit_samples, curve)
        log_curve(_title(profile), curve)
        return mapped

    def _slice(self, play: Play, start: float, seconds: float) -> np.ndarray:
        """Audio from ``start`` in the song, for ``seconds``, inside its window."""
        window = self._window(play, fade_in=0.0)
        origin = play.window_start
        begin = int(round((start - origin) * self.sample_rate))
        count = max(1, int(round(seconds * self.sample_rate)))
        begin = min(max(begin, 0), n_samples(window))
        end = min(n_samples(window), begin + count)
        if end <= begin:
            return np.zeros(0, dtype=np.float32)
        return np.array(take(window, begin, end), dtype=np.float32, copy=True)

    def _window(self, play: Play, *, fade_in: float) -> np.ndarray:
        """One planned window from the supplied audio or the cache."""
        profile = self.library[play.song_id]
        if play.song_id in self.audio_for:
            audio = as_audio(self.audio_for[play.song_id])
        else:
            audio = load_song_audio(profile, self.sample_rate)
        start = max(0, int(play.window_start * self.sample_rate))
        end = min(n_samples(audio), max(start + 1, int(play.window_end * self.sample_rate)))
        window = np.array(take(audio, start, end), dtype=np.float32, copy=True)
        if fade_in > 0:
            window = apply_ramps(window, self.sample_rate, fade_in=fade_in)
        return window

    def _hold(self) -> np.ndarray:
        """A few seconds of the song already playing, so the buffer does not run dry."""
        if self._current is None or self._current.song_id not in self.library:
            return np.zeros(self.sample_rate, dtype=np.float32)
        return take(self._window(self._current, fade_in=0.0), 0, self.sample_rate * 4)

    def _feed_speakers(self, stream: object, block: int) -> None:
        """Hand the sound card one small block, then wait until it needs more.

        A callback has to wake Python on the card's deadline. This wait happens
        inside the sound library, so a short pause in the rest of the program
        does not repeat a slice of the beat.
        """
        write = getattr(stream, "write")
        while not self._stop.is_set() and not self.controls.quit:
            if self.controls.output_flush.is_set() or self._flush_output.is_set():
                self.controls.output_flush.clear()
                self._flush_output.clear()
                self._flush_device(stream)
            write(self._speaker_frame(block))

    def _flush_device(self, stream: object) -> None:
        """Drop audio already sitting in the device buffer (used for mute)."""
        try:
            abort = getattr(stream, "abort", None)
            start = getattr(stream, "start", None)
            if callable(abort) and callable(start):
                abort()
                start()
                return
            stop = getattr(stream, "stop", None)
            if callable(stop) and callable(start):
                stop()
                start()
        except Exception:
            logger.exception("could not flush the output stream for mute")

    def _speaker_frame(self, frames: int) -> np.ndarray:
        """One stereo block in the layout the sound card expects."""
        audio = self._output_block(frames)
        if audio.shape[-1] != frames:
            audio = self.timeline.silence(frames)
        stereo = np.empty((frames, 2), dtype=np.float32)
        if audio.ndim == 1:
            stereo[:, 0] = audio
            stereo[:, 1] = audio
        else:
            count = min(2, audio.shape[0])
            for index in range(count):
                stereo[:, index] = audio[index]
            if count < 2:
                stereo[:, count:] = 0
        # Mute after the playhead advances so silence is instant and unmute
        # continues from the current song time (no rebuild, no pause).
        if self.controls.muted:
            stereo.fill(0.0)
        return stereo

    def _output_block(self, frames: int) -> np.ndarray:
        """Copy prepared samples. Pause and stop keep the speaker thread alive."""
        if self.controls.paused and not self.controls.stopped:
            return self.timeline.silence(frames)
        if self.controls.stopped:
            if self._stop_silenced:
                return self.timeline.silence(frames)
            audio = self.timeline.read(frames)
            self.consumed_samples += frames
            fade = np.linspace(1.0, 0.0, frames, dtype=np.float32)
            self._stop_silenced = True
            return audio * fade
        audio = self.timeline.read(frames)
        self.consumed_samples += frames
        return audio

    def _save_rating(self) -> None:
        """Store a 1–5 rating against the transition that just played."""
        rating = self.controls.take_rating()
        if rating is None or len(self.played) < 2:
            return
        previous, current = self.played[-2], self.played[-1]
        try:
            save_rating(
                {"from_song": previous.song_id, "to_song": current.song_id},
                tags=[rating[1]] if rating[1] else [],
                rating=rating[0],
            )
        except Exception as exc:
            logger.warning("could not save rating: %s", exc)

    def _place(
        self,
        play: Play,
        audio: np.ndarray,
        overlap: int,
        mapped: MappedWindow | None = None,
        origin: float | None = None,
    ) -> None:
        """Remember where this play sits on the master timeline."""
        length = audio.shape[-1] / self.sample_rate
        if overlap > 0:
            start = max(0.0, self.rendered_seconds - overlap / self.sample_rate)
        else:
            start = self.rendered_seconds
        self.rendered_seconds = start + length
        curve = None if mapped is None else mapped.curve
        curve_origin = start if origin is None else origin
        self._spans.append((start, self.rendered_seconds, play, curve, curve_origin))
        if mapped is not None:
            self._tempo = mapped.curve
            self._tempo_origin = curve_origin
            self._exit_samples = mapped.exit_samples
        self._note_placed(play, start, self.rendered_seconds)


def _play_view(
    player: LivePlayer,
    play: Play | None,
    duration: float,
    elapsed: float,
) -> dict[str, object] | None:
    """One song, as the page shows it."""
    if play is None:
        return None
    remaining = max(0.0, duration - elapsed) if duration else 0.0
    return {
        "song_id": play.song_id,
        "title": _title(player.library.get(play.song_id)),
        "move": play.move,
        "entry": play.entry_type,
        "window_start": round(play.window_start, 2),
        "window_end": round(play.window_end, 2),
        "duration": round(duration, 2),
        "countdown": round(remaining, 2),
        "transition_seconds": round(play.transition_seconds, 2),
    }


def _start_label(profile: SongProfile) -> str:
    """The queue note for a song that skips talk at the start."""
    from aidj.decision.simple import clock, offset_seconds

    offset = offset_seconds(profile)
    if offset <= 0.05:
        return ""
    return f"starts at {clock(offset)}"


def _title(profile: SongProfile | None) -> str:
    """The file name, or a blank title when the profile is missing."""
    if profile is None:
        return ""
    return Path(profile.file_path).name


def _kind(name: str) -> TransitionType:
    """The move named on the play."""
    try:
        return TransitionType(name)
    except ValueError:
        return TransitionType.long_crossfade


def _seek_notice(position: float) -> str:
    """A short confirmation for a scrub inside the current window."""
    minutes = int(position // 60)
    seconds = int(position % 60)
    return f"Seek {minutes:02d}:{seconds:02d}"


def _mix_handoff_seconds(play: Play, upcoming: Play | None) -> float:
    """How close to the window end a seek should become a normal mix."""
    handoff = 22.0
    for item in (play, upcoming):
        if item is None:
            continue
        seconds = float(item.transition_seconds or 0.0)
        if seconds > 0.0:
            handoff = max(handoff, seconds + 6.0)
    return handoff


def _bpm(profile: SongProfile) -> float:
    """Grid tempo, then the display tempo."""
    if profile.grid_bpm:
        return float(profile.grid_bpm)
    if profile.bpm:
        return float(profile.bpm)
    return 120.0


def _bpm_at(profile: SongProfile | None, song_time: float) -> float:
    """Local tempo at ``song_time``, then the grid tempo."""
    if profile is None:
        return 120.0
    for segment in profile.local_tempo_map:
        if segment.start - 1e-3 <= song_time <= segment.end + 1e-3:
            return float(segment.local_bpm)
    return _bpm(profile)


def _skip_target(profile: SongProfile | None, song_time: float, limit: float = 4.0) -> float:
    """The next downbeat when it is within ``limit`` seconds, else the next bar, else the cap."""
    if profile is None:
        return song_time
    downbeat = _next_downbeat(profile, song_time + 0.05)
    if downbeat <= song_time + 0.05:
        downbeat = song_time + (240.0 / _bpm(profile) if _bpm(profile) else 2.0)
    if downbeat - song_time <= limit + 1e-6:
        return float(downbeat)
    bar = 240.0 / _bpm(profile) if _bpm(profile) else 2.0
    offset = 0.0 if profile.grid_offset is None else float(profile.grid_offset)
    steps = math.ceil((song_time - offset + 1e-3) / bar)
    bar_line = offset + max(steps, 0) * bar
    if bar_line <= song_time + 0.05:
        bar_line += bar
    if bar_line - song_time <= limit + 1e-6:
        return float(bar_line)
    return float(song_time + limit)


def _next_downbeat(profile: SongProfile | None, song_time: float) -> float:
    """The downbeat at the playhead, or the next one. Never more than one bar away."""
    if profile is None:
        return song_time
    bpm = _bpm(profile)
    bar = 240.0 / bpm if bpm else 2.0
    marks = list(profile.downbeat_times)
    if not marks and profile.beat_times:
        marks = list(profile.beat_times[::4])
    later = [mark for mark in marks if mark >= song_time - 0.03]
    if later and later[0] - song_time <= bar + 0.05:
        return float(later[0])
    offset = 0.0 if profile.grid_offset is None else float(profile.grid_offset)
    steps = math.ceil((song_time - offset) / bar - 1e-6)
    return float(offset + max(steps, 0) * bar)


def _entry_downbeat(profile: SongProfile | None, start: float) -> float:
    """The incoming window start, moved onto its downbeat when that is within one bar."""
    if profile is None:
        return start
    mark = _next_downbeat(profile, start)
    bar = 240.0 / _bpm(profile)
    if mark - start <= bar + 0.05:
        return mark
    return start


def _beat_stretch(
    kind: TransitionType,
    outgoing_bpm: float,
    incoming_bpm: float,
) -> tuple[float, float, float]:
    """Stretch toward the shared tempo, and only for a move that locks the beats.

    The bar length returned with the stretches is the tempo the move should
    count, so its bar line lands on both songs.
    """
    _target, stretch_a, stretch_b, ok = meeting_point(outgoing_bpm, incoming_bpm)
    if kind not in BEATMATCHED_MOVES or not ok:
        return 0.0, 0.0, outgoing_bpm
    return stretch_a, stretch_b, _target


def _silent_runs(audio: np.ndarray, sample_rate: int) -> tuple[float, float, int]:
    """Longest silence, the longest one outside a 100–200 ms dip, and gaps over 250 ms."""
    if audio.size == 0:
        return 0.0, 0.0, 0
    shaped = as_audio(audio)
    level = shaped if shaped.ndim == 1 else np.max(np.abs(shaped), axis=0)
    silent = level < 1e-4
    if not bool(np.any(silent)):
        return 0.0, 0.0, 0
    padded = np.concatenate((np.array([False]), silent, np.array([False])))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    longest = 0
    outside = 0
    gaps = 0
    for start, end in zip(starts, ends, strict=True):
        length = int(end - start)
        seconds = length / sample_rate
        longest = max(longest, length)
        if 0.08 <= seconds <= 0.22:
            continue
        outside = max(outside, length)
        if seconds > 0.25:
            gaps += 1
    return longest / sample_rate, outside / sample_rate, gaps


def _emit(name: str, **data: object) -> None:
    """Queue one event. A logging failure does not stop playback."""
    try:
        from aidj.logs.writer import emit

        emit(name, **data)
    except Exception:
        return


def list_devices() -> None:
    """Print the output devices sounddevice can open."""
    import sounddevice

    print(sounddevice.query_devices())


def main() -> None:
    """Play a playlist, or render it to a wav with ``--null-output``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from aidj.analyzer.stems import raise_process_priority

    raise_process_priority()
    parser = argparse.ArgumentParser(description="Play a planned set")
    parser.add_argument("--playlist", default="")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="planner seed; omit for a fresh random set each launch",
    )
    parser.add_argument("--join-policy", default="by_move", choices=["fixed_10_15", "by_move"])
    parser.add_argument("--device", type=int, default=None)
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--null-output", default="")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.list_devices:
        list_devices()
        return
    if not args.playlist:
        parser.error("--playlist is required")
    import secrets

    seed = args.seed if args.seed is not None else secrets.randbelow(2_147_483_647)
    library = library_from_playlist(args.playlist)
    player = LivePlayer(library, seed=seed)
    player.set_join_policy(args.join_policy)
    player.playlist_path = args.playlist
    from aidj.logs.writer import emit, finish_run, start_run
    from aidj.session.queue import AnalysisQueue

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
    player.analysis_queue = AnalysisQueue(on_ready=player.note_ready)
    player.analysis_queue.start()
    if args.once:
        player.controls.loop = False
    try:
        if args.null_output:
            player.run_null(Path(args.null_output), seconds=args.seconds, realtime=True)
            return
        player.play_device(args.device)
    finally:
        root = None if run is None else run.root
        finish_run("stopped")
        if root is not None:
            from aidj.logs.report import write_report

            write_report(root)


if __name__ == "__main__":
    main()
