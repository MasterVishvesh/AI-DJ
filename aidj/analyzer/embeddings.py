"""Vibe embeddings. CLAP is the real model. MFCC is the test fallback.

MERT is not implemented. Add it only if CLAP neighbours do not make musical sense.
"""

from __future__ import annotations

import logging
from typing import Protocol

import librosa
import numpy as np
from numpy.typing import NDArray

from aidj.analyzer.beat_tracker import to_mono

logger = logging.getLogger(__name__)

CLAP_CHECKPOINT = "laion/clap-htsat-unfused"
_WINDOW_SECONDS = 10.0
_model: object | None = None
_processor: object | None = None


class EmbeddingsUnavailable(RuntimeError):
    """The CLAP package or checkpoint could not be loaded."""


class EmbeddingBackend(Protocol):
    """Turn one song into one unit-length vibe vector."""

    def embed(self, audio: np.ndarray, sr: int) -> NDArray[np.float64]:
        """Return a unit-normalized embedding of ``audio``."""


class MfccBackend:
    """Average MFCC and chroma statistics. Used in tests and when CLAP is missing."""

    def embed(self, audio: np.ndarray, sr: int) -> NDArray[np.float64]:
        """Return a unit vector of mean and spread for MFCC and chroma."""
        mono = to_mono(audio)
        if mono.size == 0:
            raise ValueError("cannot embed empty audio")
        mfcc = librosa.feature.mfcc(y=mono, sr=sr, n_mfcc=20)
        chroma = librosa.feature.chroma_stft(y=mono, sr=sr)
        stats = np.concatenate(
            [
                np.mean(mfcc, axis=1),
                np.std(mfcc, axis=1),
                np.mean(chroma, axis=1),
                np.std(chroma, axis=1),
            ]
        )
        return unit_vector(stats)


class ClapBackend:
    """CLAP audio embedding. The checkpoint downloads the first time it is used."""

    def __init__(self, checkpoint: str = CLAP_CHECKPOINT) -> None:
        """Remember the checkpoint. The weights stay unloaded until ``embed``."""
        self.checkpoint = checkpoint

    def embed(self, audio: np.ndarray, sr: int) -> NDArray[np.float64]:
        """Embed the start, middle, and end of the song, then average those vectors."""
        import torch

        model, processor, sample_rate = _load_clap(self.checkpoint)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        mono = to_mono(audio)
        if sr != sample_rate:
            mono = librosa.resample(mono, orig_sr=sr, target_sr=sample_rate)
            mono = np.asarray(mono, dtype=np.float32)
        clips = _windows(mono, sample_rate)
        vectors: list[NDArray[np.float64]] = []
        for clip in clips:
            inputs = processor(audio=clip, sampling_rate=sample_rate, return_tensors="pt")
            allowed = {"input_features", "is_longer", "attention_mask"}
            inputs = {name: value.to(device) for name, value in inputs.items() if name in allowed}
            with torch.inference_mode():
                outputs = model.get_audio_features(**inputs)
            features = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs
            vectors.append(features[0].detach().cpu().numpy().astype(np.float64))
        logger.info("embedded %s CLAP windows with %s", len(vectors), self.checkpoint)
        return unit_vector(np.mean(np.stack(vectors), axis=0))


def get_embedding_backend(name: str | EmbeddingBackend = "auto") -> EmbeddingBackend:
    """Return the named backend. ``auto`` uses CLAP when transformers is installed."""
    if not isinstance(name, str):
        return name
    if name == "mfcc":
        return MfccBackend()
    if name == "clap":
        _require_transformers()
        return ClapBackend()
    if name == "auto":
        try:
            _require_transformers()
        except EmbeddingsUnavailable:
            logger.info("CLAP is unavailable. Using MFCC embeddings.")
            return MfccBackend()
        return ClapBackend()
    raise ValueError(f"unknown embedding backend: {name}")


def time_embedding(audio: np.ndarray, sr: int) -> dict[str, float]:
    """Re-run CLAP and return seconds for the load, the resample, and each window.

    The stored vector is left unchanged. This is only a timing check.
    """
    import time

    import torch

    times: dict[str, float] = {}
    started = time.perf_counter()
    model, processor, sample_rate = _load_clap(CLAP_CHECKPOINT)
    times["load"] = time.perf_counter() - started
    started = time.perf_counter()
    mono = to_mono(audio)
    if sr != sample_rate:
        mono = np.asarray(
            librosa.resample(mono, orig_sr=sr, target_sr=sample_rate), dtype=np.float32
        )
    times["resample"] = time.perf_counter() - started
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for index, clip in enumerate(_windows(mono, sample_rate)):
        started = time.perf_counter()
        inputs = processor(audio=clip, sampling_rate=sample_rate, return_tensors="pt")
        allowed = {"input_features", "is_longer", "attention_mask"}
        inputs = {name: value.to(device) for name, value in inputs.items() if name in allowed}
        with torch.inference_mode():
            model.get_audio_features(**inputs)
        times[f"window_{index}"] = time.perf_counter() - started
    return times


def embed_song(
    audio: np.ndarray,
    sr: int,
    backend: str | EmbeddingBackend = "auto",
) -> NDArray[np.float64]:
    """Embed ``audio`` with ``backend`` and return a unit-length vector."""
    return get_embedding_backend(backend).embed(audio, sr)


def unit_vector(values: np.ndarray) -> NDArray[np.float64]:
    """Return ``values`` divided by its length. A zero vector is returned unchanged."""
    vector = np.asarray(values, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:
        return vector
    return vector / norm


def _windows(mono: NDArray[np.float32], sr: int) -> list[NDArray[np.float32]]:
    """Return up to three 10-second clips: start, middle, and end."""
    window = max(1, int(round(sr * _WINDOW_SECONDS)))
    if mono.size <= window:
        return [mono]
    starts = {0, max(0, (mono.size - window) // 2), max(0, mono.size - window)}
    return [mono[start : start + window] for start in sorted(starts)]


def _require_transformers() -> None:
    """Raise install instructions when the CLAP package is missing."""
    try:
        import transformers  # noqa: F401
    except ImportError as exc:
        raise EmbeddingsUnavailable(
            "CLAP needs transformers. From the project folder, with the virtual "
            "environment active, run: python -m pip install transformers "
            "--upgrade-strategy only-if-needed"
        ) from exc


def _load_clap(checkpoint: str) -> tuple[object, object, int]:
    """Load the CLAP model once and return it with the processor and sample rate."""
    global _model, _processor
    _require_transformers()
    if _model is not None and _processor is not None:
        rate = int(_processor.feature_extractor.sampling_rate)
        return _model, _processor, rate
    try:
        import torch
        from transformers import ClapModel, ClapProcessor
    except ImportError as exc:
        raise EmbeddingsUnavailable(
            "CLAP needs transformers. From the project folder, with the virtual "
            "environment active, run: python -m pip install transformers "
            "--upgrade-strategy only-if-needed"
        ) from exc
    try:
        processor = ClapProcessor.from_pretrained(checkpoint)
        model = ClapModel.from_pretrained(checkpoint)
        model.eval()
    except Exception as exc:
        raise EmbeddingsUnavailable(f"Could not load CLAP checkpoint {checkpoint}: {exc}") from exc
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    logger.info("loading CLAP on %s from %s", device, checkpoint)
    _model = model
    _processor = processor
    rate = int(processor.feature_extractor.sampling_rate)
    return model, processor, rate
