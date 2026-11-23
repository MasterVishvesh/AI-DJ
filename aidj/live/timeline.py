"""A master buffer the producer fills ahead of the playhead."""

from __future__ import annotations

import threading

import numpy as np
from numpy.typing import NDArray

from aidj.engine.layout import as_audio, join_time

FloatArray = NDArray[np.float32]


class _Span:
    """One contiguous block, plus the samples that have not been played yet."""

    __slots__ = ("audio", "start", "end")

    def __init__(self, audio: FloatArray) -> None:
        """Keep a private contiguous copy so later reads never copy the tail."""
        self.audio = np.array(as_audio(audio), dtype=np.float32, copy=True)
        self.start = 0
        self.end = int(self.audio.shape[-1])

    def remaining(self) -> int:
        """Samples still waiting in this block."""
        return self.end - self.start

    def copy(self) -> _Span:
        """A snapshot of the playhead. The audio array itself is not copied."""
        twin = _Span.__new__(_Span)
        twin.audio = self.audio
        twin.start = self.start
        twin.end = self.end
        return twin


class Timeline:
    """Prepared samples. The callback only copies. Played audio is dropped.

    Each block stays contiguous. The playhead is an integer offset, so reading
    the next speaker block never copies the rest of the song.
    """

    def __init__(self, sample_rate: int, *, ahead_seconds: float = 30.0) -> None:
        """Keep about ``ahead_seconds`` of audio waiting."""
        self.sample_rate = sample_rate
        self.ahead_seconds = ahead_seconds
        self._lock = threading.Lock()
        self._spans: list[_Span] = []
        self._mono = True
        self._channels = 1
        self.underruns = 0

    def seconds_ahead(self) -> float:
        """How much rendered audio is still waiting."""
        with self._lock:
            return self._queued() / self.sample_rate

    def write(self, audio: FloatArray) -> None:
        """Append rendered audio and drop anything past twice the lead.

        The playhead is the start of the buffer, so the extra is cut from the
        far end. A window longer than that lead is kept whole: cutting its
        start would skip the intro, and cutting its end would mix at the wrong exit.
        """
        if _length(audio) == 0:
            return
        span = _Span(audio)
        cap = max(int(self.ahead_seconds * 2.0 * self.sample_rate), span.remaining())
        with self._lock:
            self._remember(span.audio)
            self._spans.append(span)
            self._trim_tail(cap)

    def replace_tail(self, audio: FloatArray, overlap: int) -> None:
        """Replace the last ``overlap`` samples with ``audio``, which already contains the join."""
        span = _Span(audio) if _length(audio) else None
        with self._lock:
            if span is not None:
                self._remember(span.audio)
            if overlap > 0 and self._queued() >= overlap:
                self._drop_tail(overlap)
            if span is not None and span.remaining():
                self._spans.append(span)

    def peek_tail(self, count: int) -> FloatArray:
        """Copy the last ``count`` samples. The buffer stays put."""
        with self._lock:
            queued = self._queued()
            spans = [span.copy() for span in self._spans]
        if queued <= 0 or count <= 0:
            return self.silence(max(0, count))
        start = max(0, queued - count)
        return _copy_from(spans, start, min(count, queued))

    def copy_front(self, count: int) -> FloatArray:
        """Copy the next ``count`` samples at the playhead. The buffer stays put."""
        with self._lock:
            queued = self._queued()
            spans = [span.copy() for span in self._spans]
        count = max(0, min(count, queued))
        if count == 0:
            return self.silence(0)
        return _copy_from(spans, 0, count)

    def replace_buffer(self, audio: FloatArray) -> None:
        """Replace everything waiting with ``audio``. Used when a mix starts now."""
        span = _Span(audio) if _length(audio) else None
        with self._lock:
            if span is None:
                self._spans = []
                return
            self._remember(span.audio)
            self._spans = [span]

    def drop(self, seconds: float) -> None:
        """Discard up to ``seconds`` of waiting audio. Used by skip."""
        count = int(seconds * self.sample_rate)
        with self._lock:
            self._drop_front(count)

    def silence(self, frames: int) -> FloatArray:
        """Silence with the channel count already in the buffer."""
        if self._mono:
            return np.zeros(frames, dtype=np.float32)
        return np.zeros((self._channels, frames), dtype=np.float32)

    def read(self, frames: int) -> FloatArray:
        """Copy ``frames`` samples. A shortfall is silence and counts as an underrun."""
        frames = max(0, frames)
        with self._lock:
            taken = self._take_front(frames)
            if _length(taken) >= frames:
                return taken
            self.underruns += 1
            out = self.silence(frames)
            ready = _length(taken)
            if ready:
                if out.ndim == 1:
                    out[:ready] = taken
                else:
                    out[:, :ready] = taken if taken.ndim == 2 else taken
            return out

    def _remember(self, audio: FloatArray) -> None:
        """Remember whether later silence should be mono or stereo."""
        self._mono = audio.ndim == 1
        self._channels = 1 if self._mono else int(audio.shape[0])

    def _queued(self) -> int:
        """Samples still waiting. Call only while holding the lock."""
        return sum(span.remaining() for span in self._spans)

    def _trim_tail(self, cap: int) -> None:
        """Drop samples past ``cap``, from the far end. Call only while holding the lock."""
        extra = self._queued() - cap
        if extra > 0:
            self._drop_tail(extra)

    def _drop_front(self, count: int) -> None:
        """Discard ``count`` samples at the playhead. Call only while holding the lock."""
        left = max(0, count)
        while left > 0 and self._spans:
            span = self._spans[0]
            have = span.remaining()
            if have <= left:
                self._spans.pop(0)
                left -= have
                continue
            span.start += left
            return

    def _drop_tail(self, count: int) -> None:
        """Discard ``count`` samples at the far end. Call only while holding the lock."""
        left = max(0, count)
        while left > 0 and self._spans:
            span = self._spans[-1]
            have = span.remaining()
            if have <= left:
                self._spans.pop()
                left -= have
                continue
            span.end -= left
            return

    def _take_front(self, frames: int) -> FloatArray:
        """Remove and copy up to ``frames`` samples. Call only while holding the lock."""
        if frames <= 0 or not self._spans:
            return self.silence(0)
        parts: list[FloatArray] = []
        left = frames
        while left > 0 and self._spans:
            span = self._spans[0]
            have = span.remaining()
            if have <= 0:
                self._spans.pop(0)
                continue
            take_count = min(have, left)
            parts.append(_slice(span, take_count))
            span.start += take_count
            left -= take_count
            if span.remaining() <= 0:
                self._spans.pop(0)
        if not parts:
            return self.silence(0)
        if len(parts) == 1:
            return parts[0]
        return join_time(parts)


def _length(audio: FloatArray | np.ndarray) -> int:
    """Samples on the time axis, without copying the array."""
    if audio.ndim == 1:
        return int(audio.shape[0])
    return int(audio.shape[-1])


def _slice(span: _Span, count: int) -> FloatArray:
    """Copy ``count`` unplayed samples. The stored song is left untouched."""
    begin = span.start
    end = begin + count
    audio = span.audio
    if audio.ndim == 1:
        return np.array(audio[begin:end], dtype=np.float32, copy=True)
    return np.array(audio[:, begin:end], dtype=np.float32, copy=True)


def _copy_from(spans: list[_Span], start: int, count: int) -> FloatArray:
    """Copy ``count`` samples beginning ``start`` samples into ``spans``."""
    if count <= 0:
        return np.zeros(0, dtype=np.float32)
    skipped = 0
    parts: list[FloatArray] = []
    copied = 0
    for span in spans:
        have = span.remaining()
        if skipped + have <= start:
            skipped += have
            continue
        local = max(0, start - skipped)
        take_count = min(have - local, count - copied)
        begin = span.start + local
        audio = span.audio
        if audio.ndim == 1:
            piece = audio[begin : begin + take_count]
        else:
            piece = audio[:, begin : begin + take_count]
        parts.append(np.array(piece, dtype=np.float32, copy=True))
        copied += take_count
        if copied >= count:
            break
        skipped += have
    if not parts:
        return np.zeros(0, dtype=np.float32)
    if len(parts) == 1:
        return parts[0]
    return join_time(parts)
