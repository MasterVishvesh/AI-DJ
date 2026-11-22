"""Estimate vocal activity from a stereo file when no vocal stem exists.

The estimate is stored with ``vocal_estimated=True`` only after it matches
stem-based activity at F1 0.7 or better. Until that file says so, callers
leave the estimate unused.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from scipy import signal

from aidj.analyzer.stems import VOCAL_HOP_SECONDS, VOCAL_THRESHOLD
from aidj.config import settings
from aidj.schemas import SongProfile

logger = logging.getLogger(__name__)

ESTIMATE_F1 = 0.7
_HIGHPASS_HZ = 200.0
_SPEECH_LOW_HZ = 300.0
_SPEECH_HIGH_HZ = 3400.0
_FINE_HOP_SECONDS = 0.05
_DOMINANCE_ON = 0.6
_STRENGTH_ON = 0.35
_LOCAL_SECONDS = 1.0
_override: bool | None = None


def acceptance_path() -> Path:
    """Where the stem-vs-estimate check is saved."""
    return settings.data_dir / "output" / "vocal_estimate.json"


def set_estimate_accepted(value: bool | None) -> None:
    """Force the gate in tests. ``None`` reads the saved check again."""
    global _override
    _override = value


def estimate_is_accepted() -> bool:
    """True when the saved check cleared the F1 gate."""
    if _override is not None:
        return _override
    path = acceptance_path()
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool(payload.get("accepted"))


def save_acceptance(payload: dict[str, object]) -> None:
    """Write the stem-vs-estimate check."""
    path = acceptance_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def vocal_mode(profile: SongProfile) -> str:
    """How this song's vocals may be used: stems, estimate, or none.

    Stored activity that was measured from a stem still counts as stems when
    the file path is not on the profile. An estimate counts only after the
    F1 gate has passed.
    """
    if profile.stem_paths.get("vocals"):
        return "stems"
    if profile.vocal_activity and not profile.vocal_estimated:
        return "stems"
    if profile.vocal_estimated and profile.vocal_activity and estimate_is_accepted():
        return "estimate"
    return "none"


def estimate_vocal_activity(audio: np.ndarray, sample_rate: int) -> list[float]:
    """Vocal loudness from the center channel, on the same 0.5 s grid as stems.

    The center is high-passed near 200 Hz. A frame is vocal when its
    speech band is louder in the center than on the side, and that band is
    a large share of the local level. Gaps and bursts shorter than the vocal
    phrase gap are removed. Unvocal frames stay at 0.
    """
    center = _center(audio)
    side = _side(audio)
    if center.size == 0 or sample_rate <= 0:
        return []
    opened = _highpass(center, sample_rate, _HIGHPASS_HZ)
    speech = _speech_band(opened, sample_rate)
    side_speech = _speech_band(_highpass(side, sample_rate, _HIGHPASS_HZ), sample_rate)
    hop = max(1, int(round(sample_rate * _FINE_HOP_SECONDS)))
    speech_level = [_rms(speech[start : start + hop]) for start in range(0, speech.size, hop)]
    side_level = [
        _rms(side_speech[start : start + hop]) for start in range(0, side_speech.size, hop)
    ]
    local_level = [_rms(opened[start : start + hop]) for start in range(0, opened.size, hop)]
    local_level = _local_mean(local_level, max(1, int(round(_LOCAL_SECONDS / _FINE_HOP_SECONDS))))
    ratios: list[float] = []
    flags: list[bool] = []
    for mid, sides, level in zip(speech_level, side_level, local_level, strict=False):
        dominance = mid / (mid + sides + 1e-8)
        strength = 0.0 if level < 1e-4 else mid / level
        vocal = dominance >= _DOMINANCE_ON and strength >= _STRENGTH_ON and mid >= 1e-4
        ratios.append(dominance)
        flags.append(vocal)
    flags = apply_gap(flags, _FINE_HOP_SECONDS, settings.vocal_phrase_gap_seconds)
    pooled = _pool(ratios, flags, _FINE_HOP_SECONDS, VOCAL_HOP_SECONDS)
    return [float(min(1.0, max(0.0, value))) for value in pooled]


def apply_gap(flags: list[bool], hop: float, gap: float) -> list[bool]:
    """Drop vocal bursts shorter than ``gap``, then fill silences shorter than it."""
    without_bursts = _replace_short_runs(flags, hop, gap, target=True)
    return _replace_short_runs(without_bursts, hop, gap, target=False)


def frame_scores(
    truth: list[float],
    guess: list[float],
    threshold: float = VOCAL_THRESHOLD,
) -> dict[str, dict[str, float]]:
    """Precision, recall, and F1 for vocal on and vocal off at one threshold."""
    width = min(len(truth), len(guess))
    truth_on = [value >= threshold for value in truth[:width]]
    guess_on = [value >= threshold for value in guess[:width]]
    return {"on": _prf(truth_on, guess_on, True), "off": _prf(truth_on, guess_on, False)}


def macro_f1(scores: dict[str, dict[str, float]]) -> float:
    """Mean of the vocal-on and vocal-off F1 scores."""
    return (scores["on"]["f1"] + scores["off"]["f1"]) / 2.0


def _side(audio: np.ndarray) -> np.ndarray:
    """The stereo side signal. A mono file has no side."""
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1 or data.size == 0:
        return np.zeros(data.shape[-1] if data.ndim > 1 else data.size, dtype=np.float32)
    if data.shape[0] <= 8 and data.shape[0] < data.shape[-1]:
        if data.shape[0] < 2:
            return np.zeros(data.shape[-1], dtype=np.float32)
        return ((data[0] - data[1]) * np.float32(0.5)).astype(np.float32, copy=False)
    if data.shape[-1] < 2:
        return np.zeros(data.shape[0], dtype=np.float32)
    return ((data[:, 0] - data[:, 1]) * np.float32(0.5)).astype(np.float32, copy=False)


def _local_mean(values: list[float], radius: int) -> list[float]:
    """Mean of each value and its neighbours, ``radius`` frames to either side."""
    averaged: list[float] = []
    for index in range(len(values)):
        window = values[max(0, index - radius) : index + radius + 1]
        averaged.append(float(sum(window) / len(window)))
    return averaged


def _center(audio: np.ndarray) -> np.ndarray:
    """The mid signal. A mono file is used as it is."""
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1:
        return data
    if data.shape[0] <= 8 and (data.shape[0] < data.shape[-1] or data.ndim == 2):
        left = data[0]
        right = data[1] if data.shape[0] > 1 else data[0]
    else:
        left = data[:, 0]
        right = data[:, 1] if data.shape[1] > 1 else data[:, 0]
    return ((left + right) * np.float32(0.5)).astype(np.float32, copy=False)


def _highpass(audio: np.ndarray, sample_rate: int, cutoff: float) -> np.ndarray:
    """Remove energy below ``cutoff``. Short clips are returned unchanged."""
    if audio.size < 32 or cutoff <= 0 or cutoff >= sample_rate / 2:
        return audio
    sos = signal.butter(4, cutoff, btype="highpass", fs=sample_rate, output="sos")
    return signal.sosfiltfilt(sos, audio).astype(np.float32, copy=False)


def _speech_band(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Keep roughly 300 Hz to 3.4 kHz. A low sample rate keeps the high-pass."""
    high = min(_SPEECH_HIGH_HZ, sample_rate / 2.0 - 50.0)
    if audio.size < 32 or high <= _SPEECH_LOW_HZ + 50.0:
        return audio
    sos = signal.butter(
        4,
        [_SPEECH_LOW_HZ, high],
        btype="bandpass",
        fs=sample_rate,
        output="sos",
    )
    return signal.sosfiltfilt(sos, audio).astype(np.float32, copy=False)


def _pool(
    ratios: list[float],
    flags: list[bool],
    fine_hop: float,
    frame_hop: float,
) -> list[float]:
    """Mean speech ratio inside each output frame. A silent frame stays 0."""
    if not ratios:
        return []
    per_frame = max(1, int(round(frame_hop / fine_hop)))
    pooled: list[float] = []
    for start in range(0, len(ratios), per_frame):
        chunk_r = ratios[start : start + per_frame]
        chunk_f = flags[start : start + per_frame]
        if not any(chunk_f):
            pooled.append(0.0)
            continue
        chosen = [ratio for ratio, flag in zip(chunk_r, chunk_f, strict=True) if flag]
        pooled.append(float(sum(chosen) / len(chosen)))
    return pooled


def _replace_short_runs(flags: list[bool], hop: float, gap: float, target: bool) -> list[bool]:
    """Flip runs of ``target`` whose length is shorter than ``gap`` seconds."""
    if gap <= 0 or not flags:
        return list(flags)
    output = list(flags)
    start = 0
    while start < len(output):
        if output[start] is not target:
            start += 1
            continue
        end = start
        while end < len(output) and output[end] is target:
            end += 1
        if (end - start) * hop < gap:
            for index in range(start, end):
                output[index] = not target
        start = end
    return output


def _prf(truth: list[bool], guess: list[bool], positive: bool) -> dict[str, float]:
    """Precision, recall, and F1 for one class."""
    pairs = zip(truth, guess, strict=True)
    tp = sum(left is positive and right is positive for left, right in pairs)
    pairs = zip(truth, guess, strict=True)
    fp = sum(left is not positive and right is positive for left, right in pairs)
    pairs = zip(truth, guess, strict=True)
    fn = sum(left is positive and right is not positive for left, right in pairs)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _rms(samples: np.ndarray) -> float:
    """Root-mean-square of one frame. An empty frame is silence."""
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
