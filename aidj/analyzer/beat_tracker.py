"""Beat, downbeat, and tempo analysis.

Beat This! is the primary tracker. Librosa is the fallback and does not
need an extra package. Madmom is intentionally not used.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import librosa
import numpy as np
from numpy.typing import NDArray

from aidj.analyzer.beat_grid import refine_beat_grid
from aidj.analyzer.local_tempo import build_local_tempo_map, reliable_regions
from aidj.config import Settings
from aidj.schemas import SongProfile, TempoCandidate

logger = logging.getLogger(__name__)

_HOP_LENGTH = 512
_MIN_BPM = 70.0
_MAX_BPM = 180.0
# Same final0 weights as the official host. That host returned HTTP 500 here.
_CHECKPOINT_MIRROR = (
    "https://huggingface.co/oulianov/beat_this/resolve/main/final0.ckpt?download=true"
)
_CHECKPOINT_BYTES = 80_000_000
FloatArray = NDArray[np.floating]


class BackendUnavailable(RuntimeError):
    """The requested beat backend is missing or failed to run."""


@dataclass(frozen=True)
class BeatResult:
    """Beats, downbeats, and tempo hypotheses for one piece of audio."""

    beat_times: list[float]
    downbeat_times: list[float]
    tempo_candidates: list[TempoCandidate]

    @property
    def bpm(self) -> float | None:
        """Return the highest-confidence tempo, already folded into 70–180."""
        if not self.tempo_candidates:
            return None
        return max(self.tempo_candidates, key=lambda item: item.confidence).bpm


class BeatBackend(Protocol):
    """One swappable beat tracker."""

    def analyze(self, audio: np.ndarray, sr: int) -> BeatResult:
        """Return beat times, downbeat times, and tempo candidates."""


class LibrosaBackend:
    """Beat tracker that uses only librosa.

    Downbeats assume 4/4. The beat phase with the strongest low-frequency
    onset energy is treated as the downbeat.
    """

    def analyze(self, audio: np.ndarray, sr: int) -> BeatResult:
        """Track beats and infer a 4/4 downbeat phase."""
        mono = to_mono(audio)
        tempo, beat_frames = librosa.beat.beat_track(
            y=mono,
            sr=sr,
            hop_length=_HOP_LENGTH,
            units="frames",
        )
        beat_times = _frames_to_times(beat_frames, sr)
        downbeat_times = _downbeats_from_phase(mono, sr, beat_frames)
        raw_bpm = _as_bpm(tempo)
        if raw_bpm is None:
            raw_bpm = bpm_from_times(beat_times)
        return make_result(beat_times, downbeat_times, raw_bpm)


class BeatThisBackend:
    """Beat This! model. The package is imported only when this backend is built."""

    def __init__(self) -> None:
        """Import Beat This! or raise BackendUnavailable with install guidance."""
        try:
            from beat_this.inference import Audio2Beats
        except Exception as exc:
            raise BackendUnavailable(
                "Beat This! is not installed. From the project folder, with the "
                "virtual environment active, run: "
                "python -m pip install torch torchaudio "
                "--index-url https://download.pytorch.org/whl/cpu "
                "&& python -m pip install beat-this"
            ) from exc
        self._audio2beats_cls = Audio2Beats
        self._tracker: object | None = None

    def analyze(self, audio: np.ndarray, sr: int) -> BeatResult:
        """Run Beat This! and convert its timestamps into a BeatResult."""
        try:
            tracker = self._model()
            beats, downbeats = tracker(to_mono(audio), sr)
        except BackendUnavailable:
            raise
        except Exception as exc:
            raise BackendUnavailable(f"Beat This! failed: {exc}") from exc
        beat_times = _as_times(beats)
        downbeat_times = _as_times(downbeats)
        return make_result(beat_times, downbeat_times, bpm_from_times(beat_times))

    def _model(self) -> object:
        """Load the checkpoint on first use. A local file is preferred."""
        if self._tracker is not None:
            return self._tracker
        device = "cuda" if _cuda_available() else "cpu"
        last_error: Exception | None = None
        for checkpoint in _checkpoint_sources():
            try:
                logger.info("loading Beat This! on %s from %s", device, checkpoint)
                self._tracker = self._audio2beats_cls(
                    checkpoint_path=checkpoint,
                    device=device,
                    dbn=False,
                )
                return self._tracker
            except Exception as exc:
                last_error = exc
                logger.warning("Beat This checkpoint %s failed: %s", checkpoint, exc)
        raise BackendUnavailable(f"Beat This! could not load a checkpoint: {last_error}")


def get_backend(name: str = "auto") -> BeatBackend:
    """Return the named backend. ``auto`` prefers Beat This! and falls back."""
    if name == "librosa":
        return LibrosaBackend()
    if name == "beat_this":
        return BeatThisBackend()
    if name == "auto":
        try:
            return BeatThisBackend()
        except BackendUnavailable as exc:
            logger.warning("Beat This! is unavailable (%s). Using librosa.", exc)
            return LibrosaBackend()
    raise ValueError(f"unknown beat backend: {name}")


def analyze_beats(
    audio: np.ndarray,
    sr: int,
    profile: SongProfile,
    backend: str = "auto",
) -> SongProfile:
    """Fill bpm, beats, downbeats, and tempo candidates on a copy of ``profile``."""
    chosen = get_backend(backend)
    try:
        result = chosen.analyze(audio, sr)
    except BackendUnavailable as exc:
        if backend != "auto":
            raise
        logger.warning("Beat This! failed (%s). Using librosa.", exc)
        result = LibrosaBackend().analyze(audio, sr)
    fit = refine_beat_grid(result.beat_times, profile.duration)
    segments = build_local_tempo_map(result.beat_times)
    return profile.model_copy(
        update={
            "bpm": result.bpm,
            "beat_times": result.beat_times,
            "downbeat_times": result.downbeat_times,
            "tempo_candidates": result.tempo_candidates,
            "grid_bpm": fit.grid_bpm,
            "grid_offset": fit.grid_offset,
            "grid_residual_ms": fit.grid_residual_ms,
            "tempo_stable": fit.tempo_stable,
            "whole_song_stable": fit.tempo_stable,
            "local_tempo_map": segments,
            "grid_reliable_regions": reliable_regions(result.beat_times, segments),
            "phrase_tempos": fit.phrases,
        }
    )


def track_file(
    path: str | Path,
    backend: str = "auto",
    config: Settings | None = None,
) -> tuple[SongProfile, np.ndarray, int]:
    """Track beats on the loudness-normalized audio the pipeline stores.

    Check scripts and the pipeline both call this, so they read the same
    samples. The returned audio is that normalized cache, not the raw file.
    """
    from aidj.ingest.loader import ingest

    result = ingest(path, config)
    profile = analyze_beats(result.audio, result.sample_rate, result.profile, backend)
    return profile, result.audio, result.sample_rate


def to_mono(audio: np.ndarray) -> FloatArray:
    """Mix librosa layout ``(channels, samples)`` down to one channel."""
    array = np.asarray(audio, dtype=np.float32)
    if array.ndim == 1:
        return array
    if array.ndim == 2:
        return np.mean(array, axis=0, dtype=np.float32)
    raise ValueError(f"audio must have 1 or 2 dimensions, got {array.ndim}")


def normalize_bpm(raw_bpm: float) -> float:
    """Fold a tempo into the 70–180 BPM range by octaves."""
    bpm = float(raw_bpm)
    if not np.isfinite(bpm) or bpm <= 0:
        raise ValueError(f"bpm must be positive, got {raw_bpm}")
    while bpm < _MIN_BPM:
        bpm *= 2.0
    while bpm > _MAX_BPM:
        bpm /= 2.0
    return bpm


def build_tempo_candidates(raw_bpm: float) -> list[TempoCandidate]:
    """Return the folded tempo plus half-time and double-time alternatives."""
    main = normalize_bpm(raw_bpm)
    return [
        TempoCandidate(bpm=main, confidence=1.0),
        TempoCandidate(bpm=main / 2.0, confidence=0.5),
        TempoCandidate(bpm=main * 2.0, confidence=0.45),
    ]


def bpm_from_times(beat_times: list[float]) -> float | None:
    """Estimate BPM from the median gap between beat times."""
    if len(beat_times) < 2:
        return None
    gaps = np.diff(np.asarray(beat_times, dtype=float))
    gaps = gaps[gaps > 0]
    if gaps.size == 0:
        return None
    return float(60.0 / np.median(gaps))


def make_result(
    beat_times: list[float],
    downbeat_times: list[float],
    raw_bpm: float | None,
) -> BeatResult:
    """Build a result, folding tempo and dropping non-positive gaps."""
    beats = _clean_times(beat_times)
    downbeats = _clean_times(downbeat_times)
    if raw_bpm is None:
        raw_bpm = bpm_from_times(beats)
    candidates = [] if raw_bpm is None else build_tempo_candidates(raw_bpm)
    return BeatResult(beat_times=beats, downbeat_times=downbeats, tempo_candidates=candidates)


def _downbeats_from_phase(mono: FloatArray, sr: int, beat_frames: np.ndarray) -> list[float]:
    """Pick the 4/4 phase whose beats have the strongest low-frequency onsets."""
    frames = np.asarray(beat_frames, dtype=int).reshape(-1)
    if frames.size == 0:
        return []
    onset = librosa.onset.onset_strength(
        y=mono,
        sr=sr,
        hop_length=_HOP_LENGTH,
        fmin=20.0,
        fmax=200.0,
        n_mels=16,
    )
    scores: list[float] = []
    for phase in range(4):
        selected = frames[phase::4]
        if selected.size == 0:
            scores.append(float("-inf"))
            continue
        indices = np.clip(selected, 0, max(len(onset) - 1, 0))
        scores.append(float(np.sum(onset[indices])) if len(onset) else 0.0)
    phase = int(np.argmax(np.asarray(scores)))
    return _frames_to_times(frames[phase::4], sr)


def _frames_to_times(frames: np.ndarray, sr: int) -> list[float]:
    """Convert beat frames to seconds using the tracker's hop length."""
    if np.asarray(frames).size == 0:
        return []
    times = librosa.frames_to_time(frames, sr=sr, hop_length=_HOP_LENGTH)
    return _clean_times(times.tolist())


def _as_bpm(tempo: object) -> float | None:
    """Read the first finite BPM from a librosa tempo value."""
    values = np.atleast_1d(np.asarray(tempo, dtype=float))
    if values.size == 0 or not np.isfinite(values[0]) or float(values[0]) <= 0:
        return None
    return float(values[0])


def _as_times(values: object) -> list[float]:
    """Flatten a Beat This! timestamp array into a list of seconds."""
    array = np.asarray(values, dtype=float).reshape(-1)
    return _clean_times(array.tolist())


def _clean_times(values: list[float] | np.ndarray) -> list[float]:
    """Sort times and drop non-finite values."""
    cleaned = [float(value) for value in values if np.isfinite(value)]
    cleaned.sort()
    return cleaned


def _checkpoint_cache() -> Path:
    """Return the local path used for the final0 weights."""
    return Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "beat_this-final0.ckpt"


def _cache_ready(path: Path) -> bool:
    """Return True when the cached checkpoint looks complete."""
    return path.is_file() and path.stat().st_size >= _CHECKPOINT_BYTES


def _download_checkpoint(dest: Path) -> None:
    """Save the public final0 mirror next to the torch hub cache."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(".partial")
    request = urllib.request.Request(_CHECKPOINT_MIRROR, headers={"User-Agent": "aidj"})
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    if not _cache_ready(partial):
        partial.unlink(missing_ok=True)
        raise RuntimeError("Beat This mirror download was incomplete")
    partial.replace(dest)


def _checkpoint_sources() -> list[str]:
    """Local weights first, then the official name, then one mirror download."""
    cached = _checkpoint_cache()
    sources: list[str] = []
    if _cache_ready(cached):
        sources.append(str(cached))
    sources.append("final0")
    if str(cached) not in sources:
        try:
            _download_checkpoint(cached)
        except Exception as exc:
            logger.warning("Beat This mirror download failed: %s", exc)
        else:
            sources.append(str(cached))
    return sources


def _cuda_available() -> bool:
    """Return True only when an NVIDIA GPU is visible to PyTorch."""
    try:
        import torch
    except Exception:
        return False
    return bool(torch.cuda.is_available())


def stored_profile(path: str | Path) -> SongProfile | None:
    """Return the saved profile when it already has beat times."""
    from aidj.ingest.loader import compute_file_hash
    from aidj.store.database import get_profile_by_hash

    profile = get_profile_by_hash(compute_file_hash(path))
    if profile is None or not profile.beat_times:
        return None
    return profile


def format_report(profile: SongProfile) -> str:
    """Format BPM, candidates, and the first eight downbeats for the CLI."""
    lines = [f"BPM: {profile.bpm if profile.bpm is not None else 'unknown'}"]
    lines.append("Candidates:")
    if not profile.tempo_candidates:
        lines.append("  none")
    for candidate in profile.tempo_candidates:
        lines.append(f"  {candidate.bpm:.2f}  confidence {candidate.confidence:.2f}")
    lines.append("Downbeats (first 8):")
    shown = profile.downbeat_times[:8]
    if not shown:
        lines.append("  none")
    for beat_time in shown:
        lines.append(f"  {beat_time:.3f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Print BPM, tempo candidates, and the first eight downbeats for one file."""
    parser = argparse.ArgumentParser(description="Analyze beats in one audio file.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--backend", default="auto", choices=("auto", "beat_this", "librosa"))
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Run the tracker on the normalized cache. The default reads stored beats.",
    )
    args = parser.parse_args(argv)
    source = args.file.expanduser().resolve()
    if args.recompute:
        profile, _, _ = track_file(source, backend=args.backend)
    else:
        profile = stored_profile(source)
        if profile is None:
            print("No stored beats. Re-run with --recompute.")
            return 1
    print(format_report(profile))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
