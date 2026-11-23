"""Full-band and bass energy curves. About one value per second, scaled to 0–1."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

from aidj.analyzer.beat_tracker import to_mono
from aidj.schemas import SongProfile

logger = logging.getLogger(__name__)

_BASS_HZ = 200.0


@dataclass(frozen=True)
class EnergyEstimate:
    """One full-band curve and one low-frequency curve."""

    energy_curve: list[float]
    bass_energy_curve: list[float]


def measure_energy(audio: np.ndarray, sr: int) -> EnergyEstimate:
    """Return smoothed RMS energy and the same measure below 200 Hz.

    The bass curve is for later mix decisions. ``SongProfile`` stores only
    the full-band curve, because the profile has no bass field yet.
    """
    mono = to_mono(audio)
    full = _curve(mono, sr)
    bass = _curve(_low_passed(mono, sr), sr)
    logger.info("energy curve has %s points", len(full))
    return EnergyEstimate(energy_curve=full, bass_energy_curve=bass)


def analyze_energy(audio: np.ndarray, sr: int, profile: SongProfile) -> SongProfile:
    """Copy ``profile`` with the full-band energy curve filled in."""
    estimate = measure_energy(audio, sr)
    return profile.model_copy(update={"energy_curve": estimate.energy_curve})


def _low_passed(audio: np.ndarray, sr: int) -> np.ndarray:
    """Keep energy below 200 Hz."""
    if len(audio) < 32:
        return audio
    sos = butter(4, _BASS_HZ, btype="low", fs=sr, output="sos")
    return np.asarray(sosfiltfilt(sos, audio), dtype=np.float32)


def _curve(audio: np.ndarray, sr: int) -> list[float]:
    """Smooth short-frame RMS and resample it to about one value per second."""
    if len(audio) == 0:
        return []
    frame_length = min(max(sr // 10, 16), len(audio))
    hop_length = max(frame_length // 2, 1)
    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
    smooth_count = max(1, int(round(0.5 * sr / hop_length)))
    kernel = np.ones(smooth_count, dtype=np.float64) / smooth_count
    smoothed = np.convolve(rms, kernel, mode="same")
    seconds = max(1, int(round(len(audio) / sr)))
    positions = np.linspace(0, len(smoothed) - 1, seconds)
    sampled = np.interp(positions, np.arange(len(smoothed)), smoothed)
    peak = float(np.max(sampled))
    if peak <= 1e-8:
        return [0.0] * seconds
    scaled = np.clip(sampled / peak, 0.0, 1.0)
    return [float(value) for value in scaled]
