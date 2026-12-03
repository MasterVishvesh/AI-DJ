"""Keys for the live player. The callback never handles them."""

from __future__ import annotations

import logging
import sys
import threading
import time

logger = logging.getLogger(__name__)


class Controls:
    """Pause, mute, skip, stop, loop, rate, and quit."""

    def __init__(self) -> None:
        """Start in play, with looping on."""
        self.paused = False
        self.muted = False
        self.stopped = False
        self.quit = False
        self.loop = True
        self.skip_requested = False
        self.skip_at = 0.0
        self.pending_rating: tuple[int, str] | None = None
        self.output_flush = threading.Event()
        self._lock = threading.Lock()

    def handle(self, key: str) -> None:
        """Apply one key. ``r`` waits for a digit on the next key."""
        with self._lock:
            if key == "p":
                self.paused = not self.paused
                logger.info("paused" if self.paused else "playing")
            elif key == "m":
                self.muted = not self.muted
                self.output_flush.set()
                logger.info("muted" if self.muted else "unmuted")
            elif key == "n":
                self._mark_skip()
                logger.info("skip")
            elif key == "s":
                self.stopped = True
                logger.info("stop")
            elif key == "l":
                self.loop = not self.loop
                logger.info("loop %s", self.loop)
            elif key == "q":
                self.quit = True
            elif key in "12345":
                self.pending_rating = (int(key), "")
                logger.info("rating %s", key)

    def take_skip(self) -> bool:
        """True once after skip was pressed."""
        with self._lock:
            if not self.skip_requested:
                return False
            self.skip_requested = False
            return True

    def pause(self) -> None:
        """Hold the playhead."""
        with self._lock:
            self.paused = True

    def resume(self) -> None:
        """Continue after a pause or a stop."""
        with self._lock:
            self.paused = False
            self.stopped = False

    def request_skip(self) -> None:
        """Ask the producer to mix into the next song."""
        with self._lock:
            self._mark_skip()

    def _mark_skip(self) -> None:
        """Remember one skip. A second press replaces the time, it does not queue another."""
        self.skip_requested = True
        self.skip_at = time.monotonic()

    def request_stop(self) -> None:
        """Ask playback to fade out."""
        with self._lock:
            self.stopped = True

    def set_loop(self, enabled: bool) -> None:
        """Keep starting new rounds when ``enabled`` is true."""
        with self._lock:
            self.loop = enabled

    def set_mute(self, enabled: bool) -> None:
        """Silence the speakers while the set keeps advancing.

        Also asks the audio thread to flush the device buffer so mute is not
        stuck behind already-queued sound.
        """
        self.muted = bool(enabled)
        self.output_flush.set()

    def toggle_mute(self) -> bool:
        """Flip mute and return the new state."""
        enabled = not self.muted
        self.set_mute(enabled)
        return enabled

    def rate(self, score: int, tag: str = "") -> None:
        """Queue a 1–5 rating for the transition that just played."""
        with self._lock:
            self.pending_rating = (score, tag)

    def take_rating(self) -> tuple[int, str] | None:
        """The rating waiting to be saved, if the listener pressed a digit."""
        with self._lock:
            rating = self.pending_rating
            self.pending_rating = None
            return rating


def keyboard_loop(controls: Controls, stop: threading.Event) -> None:
    """Read keys until ``stop`` is set. Windows uses msvcrt. Other systems wait."""
    if sys.platform != "win32":
        stop.wait()
        return
    import msvcrt

    while not stop.is_set():
        if msvcrt.kbhit():
            raw = msvcrt.getwch()
            controls.handle(raw.lower())
            if controls.quit or controls.stopped:
                stop.set()
        else:
            stop.wait(0.05)
