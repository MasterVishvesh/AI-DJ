"""Musical key and Camelot code from chroma. Uses librosa only, not Essentia."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np

from aidj.analyzer.beat_tracker import to_mono
from aidj.schemas import SongProfile

logger = logging.getLogger(__name__)

# Krumhansl-Schmuckler probe-tone profiles, tonic at C (index 0).
_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)

_KEY_NAMES: dict[tuple[int, str], str] = {
    (0, "major"): "C major",
    (1, "major"): "Db major",
    (2, "major"): "D major",
    (3, "major"): "Eb major",
    (4, "major"): "E major",
    (5, "major"): "F major",
    (6, "major"): "F# major",
    (7, "major"): "G major",
    (8, "major"): "Ab major",
    (9, "major"): "A major",
    (10, "major"): "Bb major",
    (11, "major"): "B major",
    (0, "minor"): "C minor",
    (1, "minor"): "C# minor",
    (2, "minor"): "D minor",
    (3, "minor"): "Eb minor",
    (4, "minor"): "E minor",
    (5, "minor"): "F minor",
    (6, "minor"): "F# minor",
    (7, "minor"): "G minor",
    (8, "minor"): "Ab minor",
    (9, "minor"): "A minor",
    (10, "minor"): "Bb minor",
    (11, "minor"): "B minor",
}

# Mixed In Key wheel. Same number means relative major and minor.
CAMELOT_BY_KEY: dict[str, str] = {
    "Ab minor": "1A",
    "B major": "1B",
    "Eb minor": "2A",
    "F# major": "2B",
    "Bb minor": "3A",
    "Db major": "3B",
    "F minor": "4A",
    "Ab major": "4B",
    "C minor": "5A",
    "Eb major": "5B",
    "G minor": "6A",
    "Bb major": "6B",
    "D minor": "7A",
    "F major": "7B",
    "A minor": "8A",
    "C major": "8B",
    "E minor": "9A",
    "G major": "9B",
    "B minor": "10A",
    "D major": "10B",
    "F# minor": "11A",
    "A major": "11B",
    "C# minor": "12A",
    "E major": "12B",
}

_CODE_PATTERN = re.compile(r"^(\d{1,2})([ABab])$")


@dataclass(frozen=True)
class KeyEstimate:
    """Detected key name, Camelot code, and how clear the match was."""

    key: str
    camelot_code: str
    confidence: float


def detect_key(audio: np.ndarray, sr: int) -> KeyEstimate:
    """Estimate the key with chroma-CQT and the Krumhansl-Schmuckler profiles."""
    chroma = _mean_chroma(audio, sr)
    scores: list[tuple[float, int, str]] = []
    for tonic in range(12):
        scores.append((_correlate(chroma, np.roll(_MAJOR_PROFILE, tonic)), tonic, "major"))
        scores.append((_correlate(chroma, np.roll(_MINOR_PROFILE, tonic)), tonic, "minor"))
    scores.sort(key=lambda item: item[0], reverse=True)
    best, tonic, mode = scores[0]
    name = _KEY_NAMES[(tonic, mode)]
    confidence = _confidence(best, scores[1][0])
    logger.info("key %s (%s) confidence %.2f", name, CAMELOT_BY_KEY[name], confidence)
    return KeyEstimate(key=name, camelot_code=CAMELOT_BY_KEY[name], confidence=confidence)


def load_bass_other_audio(
    song_id: str,
    sample_rate: int,
    stems_dir: Path | None = None,
) -> np.ndarray | None:
    """Return bass plus other for ``song_id``, or None when those stems are missing.

    The result uses librosa layout, ``(channels, samples)``, at ``sample_rate``.
    The default key detector still reads the full mix. This mix is opt-in.
    """
    from aidj.config import settings

    folder = (stems_dir or settings.stems_dir) / song_id
    bass_path = folder / "bass.wav"
    other_path = folder / "other.wav"
    if not bass_path.is_file() or not other_path.is_file():
        return None
    bass, bass_sr = _read_stem(bass_path, sample_rate)
    other, _other_sr = _read_stem(other_path, sample_rate)
    frames = min(bass.shape[-1], other.shape[-1])
    channels = min(bass.shape[0], other.shape[0])
    mixed = bass[:channels, :frames] + other[:channels, :frames]
    logger.info("key experiment using bass+other at %s Hz from %s", bass_sr, song_id)
    return np.asarray(mixed, dtype=np.float32)


def analyze_key(audio: np.ndarray, sr: int, profile: SongProfile) -> SongProfile:
    """Copy ``profile`` with key, Camelot code, and confidence filled in."""
    estimate = detect_key(audio, sr)
    return profile.model_copy(
        update={
            "key": estimate.key,
            "camelot_code": estimate.camelot_code,
            "key_confidence": estimate.confidence,
        }
    )


def camelot_distance(code_a: str, code_b: str) -> float:
    """Return a soft compatibility score for two Camelot codes.

    The same code scores 1.0. One step around the wheel on the same letter,
    or the other letter at the same number, scores 0.8. Farther pairs score
    less. Numbers wrap, so 12 is next to 1.
    """
    number_a, letter_a = _parse_code(code_a)
    number_b, letter_b = _parse_code(code_b)
    steps = abs(number_a - number_b)
    steps = min(steps, 12 - steps)
    same_letter = letter_a == letter_b
    if steps == 0 and same_letter:
        return 1.0
    if steps == 0 or (steps == 1 and same_letter):
        return 0.8
    extra = steps if not same_letter else steps - 1
    return float(max(0.0, 0.8 - (0.15 * extra)))


def _read_stem(path: Path, sample_rate: int) -> tuple[np.ndarray, int]:
    """Load one stem as ``(channels, samples)`` and resample when needed."""
    import soundfile

    audio, file_sr = soundfile.read(path, always_2d=True)
    channels_first = np.asarray(audio, dtype=np.float32).T
    if int(file_sr) == sample_rate:
        return channels_first, sample_rate
    resampled = librosa.resample(channels_first, orig_sr=int(file_sr), target_sr=sample_rate)
    return np.asarray(resampled, dtype=np.float32), sample_rate


def _mean_chroma(audio: np.ndarray, sr: int) -> np.ndarray:
    """Average chroma-CQT over time into one 12-bin vector."""
    mono = to_mono(audio)
    chroma = librosa.feature.chroma_cqt(y=mono, sr=sr)
    averaged = np.mean(chroma, axis=1)
    total = float(np.sum(averaged))
    if total <= 1e-8 or not np.isfinite(total):
        raise ValueError("audio has no pitched content for key detection")
    return averaged / total


def _correlate(chroma: np.ndarray, profile: np.ndarray) -> float:
    """Pearson correlation between a chroma vector and one key profile."""
    score = float(np.corrcoef(chroma, profile)[0, 1])
    if not np.isfinite(score):
        return -1.0
    return score


def _confidence(best: float, second: float) -> float:
    """Map the winning correlation, and its lead, into 0–1."""
    fit = float(np.clip(best, 0.0, 1.0))
    lead = float(np.clip(best - second, 0.0, 1.0))
    return float(np.clip((0.5 * fit) + (0.5 * lead), 0.0, 1.0))


def _parse_code(code: str) -> tuple[int, str]:
    """Split a Camelot code such as ``8A`` into its number and letter."""
    match = _CODE_PATTERN.fullmatch(code.strip())
    if match is None:
        raise ValueError(f"not a Camelot code: {code}")
    number = int(match.group(1))
    if number < 1 or number > 12:
        raise ValueError(f"Camelot number must be 1 to 12: {code}")
    return number, match.group(2).upper()
