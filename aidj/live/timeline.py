"""A master buffer the producer fills ahead of the playhead."""

from __future__ import annotations

import threading

import numpy as np
from numpy.typing import NDArray

from aidj.engine.layout import as_audio, join_time, n_samples, silence_like, take

FloatArray = NDArray[np.float32]


class Timeline:
    """Prepared samples. The callback only copies. Played audio is dropped."""

    def __init__(self, sample_rate: int, *, ahead_seconds: float = 30.0) -> None:
        """Keep about ``ahead_seconds`` of audio waiting."""
        self.sample_rate = sample_rate
        self.ahead_seconds = ahead_seconds
        self._lock = threading.Lock()
        self._buffer = np.zeros(0, dtype=np.float32)
        self.underruns = 0

    def seconds_ahead(self) -> float:
        """How much rendered audio is still waiting."""
        with self._lock:
            return self._buffer.shape[-1] / self.sample_rate

    def write(self, audio: FloatArray) -> None:
        """Append rendered audio and drop anything past twice the lead.

        The playhead is the start of the buffer, so the extra is cut from the
        far end. A window longer than that lead is kept whole: cutting its
        start would skip the intro, and cutting its end would mix at the wrong exit.
        """
        chunk = as_audio(audio)
        cap = max(int(self.ahead_seconds * 2.0 * self.sample_rate), n_samples(chunk))
        with self._lock:
            self._buffer = join_time([self._buffer, chunk]) if self._buffer.size else chunk
            if n_samples(self._buffer) > cap:
                self._buffer = take(self._buffer, 0, cap)

    def replace_tail(self, audio: FloatArray, overlap: int) -> None:
        """Replace the last ``overlap`` samples with ``audio``, which already contains the join."""
        chunk = as_audio(audio)
        with self._lock:
            if overlap > 0 and n_samples(self._buffer) >= overlap:
                kept = take(self._buffer, 0, n_samples(self._buffer) - overlap)
                self._buffer = join_time([kept, chunk])
            else:
                self._buffer = join_time([self._buffer, chunk]) if self._buffer.size else chunk

    def peek_tail(self, count: int) -> FloatArray:
        """Copy the last ``count`` samples. The buffer stays put."""
        with self._lock:
            ready = n_samples(self._buffer)
            if ready >= count:
                return np.array(take(self._buffer, ready - count), dtype=np.float32, copy=True)
            return self.silence(count)

    def copy_front(self, count: int) -> FloatArray:
        """Copy the next ``count`` samples at the playhead. The buffer stays put."""
        with self._lock:
            count = max(0, min(count, n_samples(self._buffer)))
            if count == 0:
                return self.silence(0)
            return np.array(take(self._buffer, 0, count), dtype=np.float32, copy=True)

    def replace_buffer(self, audio: FloatArray) -> None:
        """Replace everything waiting with ``audio``. Used when a mix starts now."""
        with self._lock:
            self._buffer = np.array(as_audio(audio), dtype=np.float32, copy=True)

    def drop(self, seconds: float) -> None:
        """Discard up to ``seconds`` of waiting audio. Used by skip."""
        count = int(seconds * self.sample_rate)
        with self._lock:
            self._buffer = take(self._buffer, count)

    def silence(self, frames: int) -> FloatArray:
        """Silence with the channel count already in the buffer."""
        return silence_like(self._buffer, frames)

    def read(self, frames: int) -> FloatArray:
        """Copy ``frames`` samples. A shortfall is silence and counts as an underrun."""
        with self._lock:
            ready = n_samples(self._buffer)
            if ready >= frames:
                out = np.array(take(self._buffer, 0, frames), dtype=np.float32, copy=True)
                self._buffer = take(self._buffer, frames)
                return out
            out = self.silence(frames)
            if ready:
                if out.ndim == 1:
                    out[:ready] = self._buffer
                else:
                    out[:, :ready] = self._buffer
            self._buffer = silence_like(self._buffer, 0)
            self.underruns += 1
            return out
