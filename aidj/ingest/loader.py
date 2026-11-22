"""Hash, decode, loudness-normalize, and register one audio file."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import pyloudnorm
import soundfile
from numpy.typing import NDArray

from aidj.config import Settings, settings
from aidj.schemas import SongProfile
from aidj.store.database import get_profile_by_hash, save_profile

logger = logging.getLogger(__name__)

_HASH_CHUNK_BYTES = 1024 * 1024
FloatArray = NDArray[np.float32]


@dataclass(frozen=True)
class IngestResult:
    """Decoded audio plus the profile written for one source file."""

    song_id: str
    audio: FloatArray
    sample_rate: int
    profile: SongProfile


def compute_file_hash(path: str | Path, chunk_size: int = _HASH_CHUNK_BYTES) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def song_id_for_hash(file_hash: str) -> str:
    """Use the file hash as the song id so the same bytes always match."""
    return file_hash


def load_audio(
    path: str | Path,
    sr: int = 44100,
    mono: bool = False,
) -> tuple[FloatArray, int]:
    """Load wav, flac, or mp3 and resample to ``sr``.

    Mono audio is a 1-D array of samples. Multi-channel audio is shaped
    ``(channels, samples)``, which is librosa's layout. mp3 decoding needs
    ffmpeg on PATH.
    """
    audio, loaded_sr = librosa.load(Path(path), sr=sr, mono=mono)
    return np.asarray(audio, dtype=np.float32), int(loaded_sr)


def measure_loudness(audio: np.ndarray, sr: int) -> float:
    """Measure integrated loudness in LUFS."""
    meter = pyloudnorm.Meter(sr)
    loudness = meter.integrated_loudness(_channels_last(audio))
    return float(loudness)


def normalize_loudness(audio: np.ndarray, sr: int, target_lufs: float) -> FloatArray:
    """Return a copy of ``audio`` scaled to ``target_lufs``.

    The input layout is preserved. Silent audio is returned unchanged.
    """
    channels_first = audio.ndim == 2
    measured = measure_loudness(audio, sr)
    if not np.isfinite(measured):
        logger.warning("loudness is not finite; leaving audio unchanged")
        return np.asarray(audio, dtype=np.float32)
    scaled = pyloudnorm.normalize.loudness(_channels_last(audio), measured, target_lufs)
    restored = _restore_layout(np.asarray(scaled), channels_first)
    return np.asarray(restored, dtype=np.float32)


def ingest(path: str | Path, config: Settings | None = None) -> IngestResult:
    """Register one file and cache its loudness-normalized audio.

    The cache file is ``<cache_dir>/<hash>.wav``. A second call with the
    same bytes returns the original song id and does not add a row.
    """
    cfg = config or settings
    source = Path(path).expanduser().resolve()
    file_hash = compute_file_hash(source)
    song_id = song_id_for_hash(file_hash)
    cache_path = cfg.cache_dir / f"{file_hash}.wav"
    existing = get_profile_by_hash(file_hash, cfg.database_path)
    if existing is not None and cache_path.is_file():
        logger.info("reusing cached song %s", song_id)
        audio, sample_rate = load_audio(cache_path, sr=cfg.sample_rate, mono=False)
        return IngestResult(
            song_id=existing.song_id,
            audio=audio,
            sample_rate=sample_rate,
            profile=existing,
        )

    audio, sample_rate = load_audio(source, sr=cfg.sample_rate, mono=False)
    normalized = normalize_loudness(audio, sample_rate, cfg.target_loudness_lufs)
    loudness = measure_loudness(normalized, sample_rate)
    _write_cache(cache_path, normalized, sample_rate)
    profile = SongProfile(
        song_id=song_id,
        file_path=str(source),
        file_hash=file_hash,
        duration=_duration_seconds(normalized, sample_rate),
        loudness_lufs=loudness,
    )
    save_profile(profile, cfg.database_path)
    logger.info("ingested %s as %s", source.name, song_id)
    return IngestResult(
        song_id=song_id,
        audio=normalized,
        sample_rate=sample_rate,
        profile=profile,
    )


def _duration_seconds(audio: np.ndarray, sr: int) -> float:
    """Return the length of ``audio`` in seconds."""
    frames = audio.shape[-1] if audio.ndim == 2 else audio.shape[0]
    return float(frames) / float(sr)


def _channels_last(audio: np.ndarray) -> np.ndarray:
    """Convert librosa layout to pyloudnorm's ``(samples, channels)`` layout."""
    if audio.ndim == 1:
        return audio
    if audio.ndim != 2:
        raise ValueError(f"audio must have 1 or 2 dimensions, got {audio.ndim}")
    return np.ascontiguousarray(np.asarray(audio).T)


def _restore_layout(audio: np.ndarray, channels_first: bool) -> np.ndarray:
    """Convert pyloudnorm layout back to the layout ``load_audio`` uses."""
    if not channels_first:
        if audio.ndim == 2 and audio.shape[1] == 1:
            return audio[:, 0]
        return audio
    return np.ascontiguousarray(audio.T)


def _write_cache(path: Path, audio: np.ndarray, sr: int) -> None:
    """Write normalized audio as a float WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    interleaved = audio.T if audio.ndim == 2 else audio
    soundfile.write(path, np.asarray(interleaved, dtype=np.float32), sr, subtype="FLOAT")
