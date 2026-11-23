"""Split a song into vocals, drums, bass, and other, and measure vocal presence.

The full music without vocals is mixed from drums, bass, and other. Demucs is
imported only when a separation actually runs. Importing this module stays
safe when Demucs is not installed.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile
from numpy.typing import NDArray

from aidj.analyzer.beat_tracker import to_mono
from aidj.config import settings
from aidj.ingest.loader import compute_file_hash, load_audio
from aidj.schemas import SongProfile

logger = logging.getLogger(__name__)

STEM_NAMES = ("vocals", "drums", "bass", "other")
INSTRUMENTAL_NAME = "instrumental"
_INSTRUMENTAL_PARTS = ("drums", "bass", "other")
_AUDIO_SUFFIXES = {".mp3", ".wav", ".flac", ".m4a", ".ogg"}
VOCAL_HOP_SECONDS = 0.5
VOCAL_THRESHOLD = 0.2
_MODEL_NAME = "htdemucs"
_FLAC_ERROR = 1.0 / 2**20
_model: object | None = None
_thread_override: int | None = None
_BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
_NORMAL_PRIORITY_CLASS = 0x00000020
_HIGH_PRIORITY_CLASS = 0x00000080


class StemsUnavailable(RuntimeError):
    """Demucs is missing, or its model could not be loaded."""


def set_demucs_budget(threads: int, *, below_normal: bool) -> None:
    """Give Demucs ``threads`` cores. This does not change the process priority."""
    global _thread_override
    del below_normal
    _thread_override = max(1, int(threads))


def demucs_thread_count() -> int:
    """Return how many CPU threads Demucs may use. The default is 2."""
    if _thread_override is not None:
        return _thread_override
    return settings.demucs_threads


def start_stem_process(source: Path, threads: int | None = None) -> subprocess.Popen[bytes]:
    """Start stem separation in another process at below-normal priority."""
    thread_count = settings.demucs_threads if threads is None else threads
    command = [
        sys.executable,
        "-m",
        "aidj.analyzer.stems",
        str(source),
        "--low-priority",
        "--threads",
        str(thread_count),
    ]
    flags = _BELOW_NORMAL_PRIORITY_CLASS if sys.platform == "win32" else 0
    logger.info(
        "starting low-priority stem process for %s with %s threads",
        source.name,
        thread_count,
    )
    return subprocess.Popen(command, creationflags=flags)


def raise_process_priority() -> None:
    """Ask Windows to schedule this whole process at high priority.

    The class covers every thread in the process. It lasts until the process
    exits, so closing the program returns the machine to its normal schedule.
    """
    _set_process_priority(_HIGH_PRIORITY_CLASS)
    logger.info("process priority high")


def lower_process_priority() -> None:
    """Ask Windows to schedule this process below normal work."""
    _lower_process_priority()


def _lower_process_priority() -> None:
    """Ask Windows to schedule this process below normal work."""
    _set_process_priority(_BELOW_NORMAL_PRIORITY_CLASS)


def _set_process_priority(priority: int) -> None:
    """Set the Windows priority class. Other systems are left alone."""
    if sys.platform != "win32":
        return
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    kernel32.SetPriorityClass.restype = ctypes.c_int
    handle = kernel32.GetCurrentProcess()
    if not kernel32.SetPriorityClass(handle, priority):
        logger.warning("could not set process priority: %s", ctypes.get_last_error())


def separate_stems(
    audio_path_or_array: str | Path | np.ndarray,
    sr: int,
    out_dir: Path,
    start: float | None = None,
    end: float | None = None,
) -> dict[str, str]:
    """Write vocals, drums, bass, other, and the no-vocal mix. Reuse finished stems.

    A time window is saved under a folder inside ``out_dir`` and does not
    replace a full-song separation. Audio arrays use librosa layout:
    one channel, or ``(channels, samples)``.
    """
    destination = _window_dir(out_dir, start, end)
    cached = _cached_stems(destination)
    if cached is not None:
        logger.info("reusing stems in %s", destination)
        return _with_instrumental(destination, cached)

    audio = _prepare_audio(audio_path_or_array, sr, start, end)
    stems = _run_demucs(audio, sr)
    destination.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for name, stem in stems.items():
        path = destination / f"{name}.flac"
        _write_flac(path, stem, sr)
        paths[name] = str(path)
    logger.info("wrote stems to %s", destination)
    return _with_instrumental(destination, paths)


def analyze_stems(
    profile: SongProfile,
    audio_path_or_array: str | Path | np.ndarray,
    sr: int,
    out_dir: Path | None = None,
    start: float | None = None,
    end: float | None = None,
) -> SongProfile:
    """Fill ``stem_paths`` and ``vocal_activity`` on a copy of ``profile``."""
    destination = out_dir or (settings.stems_dir / profile.song_id)
    paths = separate_stems(audio_path_or_array, sr, destination, start=start, end=end)
    vocals, vocal_sr = soundfile.read(paths["vocals"], always_2d=True)
    activity = compute_vocal_activity(np.asarray(vocals).T, int(vocal_sr))
    if start is not None and start > 0:
        activity = [0.0] * int(start / VOCAL_HOP_SECONDS) + activity
    return profile.model_copy(
        update={"stem_paths": paths, "vocal_activity": activity, "vocal_estimated": False}
    )


def compute_vocal_activity(vocals_audio: np.ndarray, sr: int) -> list[float]:
    """Return vocal loudness about twice a second, scaled to 0–1."""
    mono = to_mono(vocals_audio)
    hop = max(1, int(round(sr * VOCAL_HOP_SECONDS)))
    if mono.size == 0:
        return []
    count = max(1, int(np.ceil(mono.size / hop)))
    levels = [_rms(mono[index * hop : (index + 1) * hop]) for index in range(count)]
    peak = max(levels)
    if peak <= 1e-8:
        return [0.0] * len(levels)
    return [float(min(1.0, level / peak)) for level in levels]


def vocals_active_between(
    profile: SongProfile,
    t0: float,
    t1: float,
    threshold: float = VOCAL_THRESHOLD,
) -> bool:
    """Return True when vocal activity in ``[t0, t1]`` reaches ``threshold``."""
    if t1 <= t0 or not profile.vocal_activity:
        return False
    start = max(0, int(t0 / VOCAL_HOP_SECONDS))
    end = min(len(profile.vocal_activity), int(np.ceil(t1 / VOCAL_HOP_SECONDS)))
    if start >= end:
        return False
    return max(profile.vocal_activity[start:end]) >= threshold


def _prepare_audio(
    audio_path_or_array: str | Path | np.ndarray,
    sr: int,
    start: float | None,
    end: float | None,
) -> NDArray[np.float32]:
    """Load audio into ``(channels, samples)`` and keep only the requested window."""
    if isinstance(audio_path_or_array, (str, Path)):
        audio, _loaded_sr = load_audio(audio_path_or_array, sr=sr, mono=False)
    else:
        audio = np.asarray(audio_path_or_array, dtype=np.float32)
    if audio.ndim == 1:
        audio = audio[None, :]
    if audio.ndim != 2:
        raise ValueError(f"audio must have 1 or 2 dimensions, got {audio.ndim}")
    start_frame = 0 if start is None else max(0, int(start * sr))
    end_frame = audio.shape[-1] if end is None else min(audio.shape[-1], int(end * sr))
    if end_frame <= start_frame:
        raise ValueError(f"empty stem window: {start} to {end}")
    return np.asarray(audio[:, start_frame:end_frame], dtype=np.float32)


def _run_demucs(audio: NDArray[np.float32], sr: int) -> dict[str, NDArray[np.float32]]:
    """Separate one clip. The model weights download on first use."""
    import torch
    from demucs.apply import apply_model
    from demucs.audio import convert_audio

    model = _load_model()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    threads = demucs_thread_count()
    torch.set_num_threads(threads)
    logger.info("separating stems with %s on %s using %s threads", _MODEL_NAME, device, threads)
    mixture = torch.from_numpy(np.ascontiguousarray(audio))
    mixture = convert_audio(mixture, sr, model.samplerate, model.audio_channels)
    with torch.inference_mode():
        estimates = apply_model(
            model,
            mixture[None],
            shifts=0,
            split=True,
            overlap=0.25,
            progress=False,
            device=device,
            num_workers=0,
        )
    stems = estimates[0]
    if sr != model.samplerate:
        stems = convert_audio(stems, model.samplerate, sr, stems.shape[-2])
    names = list(model.sources)
    output: dict[str, NDArray[np.float32]] = {}
    for index, name in enumerate(names):
        output[str(name)] = stems[index].detach().cpu().numpy().astype(np.float32)
    missing = [name for name in STEM_NAMES if name not in output]
    if missing:
        raise StemsUnavailable(f"Demucs did not return {', '.join(missing)}")
    return output


def _load_model() -> object:
    """Import Demucs and load htdemucs, or raise install instructions."""
    global _model
    if _model is not None:
        return _model
    try:
        from demucs.pretrained import get_model
    except ImportError as exc:
        raise StemsUnavailable(
            "Demucs is not installed. From the project folder, with the virtual "
            "environment active, run: python -m pip install demucs"
        ) from exc
    try:
        _model = get_model(_MODEL_NAME)
        _model.eval()
    except Exception as exc:
        raise StemsUnavailable(f"Could not load the Demucs model {_MODEL_NAME}: {exc}") from exc
    return _model


def instrumental_channels_swapped(instrumental: np.ndarray, mix: np.ndarray) -> bool:
    """True when the instrumental's left channel matches the mix's right channel.

    A mono file cannot be swapped. A weak match is left alone.
    """
    left = _stereo_pair(instrumental)
    right = _stereo_pair(mix)
    if left is None or right is None:
        return False
    width = min(left.shape[-1], right.shape[-1])
    if width < 1000:
        return False
    same = _corr(left[0, :width], right[0, :width]) + _corr(left[1, :width], right[1, :width])
    crossed = _corr(left[0, :width], right[1, :width]) + _corr(left[1, :width], right[0, :width])
    return crossed > same + 0.05


def _stereo_pair(audio: np.ndarray) -> NDArray[np.float32] | None:
    """``(2, samples)``, or None when the audio is not stereo."""
    array = np.asarray(audio, dtype=np.float32)
    if array.ndim == 1:
        return None
    if array.shape[0] == 2:
        return array
    if array.shape[-1] == 2:
        return np.ascontiguousarray(array.T)
    return None


def _corr(left: NDArray[np.float32], right: NDArray[np.float32]) -> float:
    """Correlation of two equal-length vectors. Zero when either is silent."""
    left64 = left.astype(np.float64, copy=False)
    right64 = right.astype(np.float64, copy=False)
    left64 = left64 - left64.mean()
    right64 = right64 - right64.mean()
    denom = float(np.linalg.norm(left64) * np.linalg.norm(right64))
    if denom <= 1e-9:
        return 0.0
    return float(np.dot(left64, right64) / denom)


def write_instrumental(directory: Path) -> Path:
    """Mix drums, bass, and other into the full song without vocals."""
    existing = _stem_file(directory, INSTRUMENTAL_NAME)
    if existing is not None:
        return existing
    parts: list[NDArray[np.float32]] = []
    sample_rate = 0
    suffix = ".flac"
    for name in _INSTRUMENTAL_PARTS:
        path = _stem_file(directory, name)
        if path is None:
            raise FileNotFoundError(directory / f"{name}.flac")
        if path.suffix.lower() == ".wav":
            suffix = ".wav"
        audio, file_sr = soundfile.read(path, always_2d=True)
        parts.append(np.asarray(audio, dtype=np.float32))
        sample_rate = int(file_sr)
    shape = parts[0].shape
    if any(part.shape != shape for part in parts):
        raise ValueError(f"stem shapes differ in {directory}")
    mixed = np.sum(np.stack(parts), axis=0)
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak > 1.0:
        mixed = mixed * np.float32(0.99 / peak)
    destination = directory / f"{INSTRUMENTAL_NAME}{suffix}"
    to_write = np.asarray(mixed, dtype=np.float32)
    if to_write.ndim == 2:
        to_write = to_write.T
    _write_audio(destination, to_write, sample_rate)
    logger.info("wrote instrumental to %s", destination)
    return destination


def place_instrumental(source: Path) -> Path | None:
    """Copy the no-vocal mix next to ``source`` when its stems already exist."""
    directory = settings.stems_dir / compute_file_hash(source)
    if not all(_stem_file(directory, name) is not None for name in _INSTRUMENTAL_PARTS):
        return None
    instrumental = write_instrumental(directory)
    target = source.with_name(f"{source.stem}.{INSTRUMENTAL_NAME}{instrumental.suffix}")
    if not target.is_file():
        shutil.copyfile(instrumental, target)
        logger.info("copied instrumental beside %s", source.name)
    return target


def export_saved_instrumentals(folder: Path | None = None) -> list[Path]:
    """Write a no-vocal mix beside every song in ``folder`` that already has stems."""
    root = folder or settings.raw_tracks_dir
    written: list[Path] = []
    for source in sorted(root.rglob("*")):
        if not source.is_file() or source.suffix.lower() not in _AUDIO_SUFFIXES:
            continue
        if source.stem.endswith(
            (".beat-check", ".grid-check", ".grid-extrapolated", f".{INSTRUMENTAL_NAME}")
        ):
            continue
        placed = place_instrumental(source)
        if placed is not None:
            written.append(placed)
    return written


def _with_instrumental(directory: Path, paths: dict[str, str]) -> dict[str, str]:
    """Add the no-vocal mix to a finished stem-path map."""
    completed = dict(paths)
    completed[INSTRUMENTAL_NAME] = str(write_instrumental(directory))
    return completed


def _cached_stems(directory: Path) -> dict[str, str] | None:
    """Return stem paths when vocals, drums, bass, and other already exist."""
    paths: dict[str, str] = {}
    for name in STEM_NAMES:
        path = _stem_file(directory, name)
        if path is None:
            return None
        paths[name] = str(path)
    return paths


def _stem_file(directory: Path, name: str) -> Path | None:
    """The FLAC stem, or the WAV while older separations are still on disk."""
    flac = directory / f"{name}.flac"
    if flac.is_file():
        return flac
    wav = directory / f"{name}.wav"
    if wav.is_file():
        return wav
    return None


def convert_wav_stems(directory: Path) -> list[Path]:
    """Verify each WAV stem, write a 24-bit FLAC, and delete the WAV.

    The FLAC is kept only when it reads back within 24-bit quantization of
    the WAV. A failed check leaves the WAV in place.
    """
    converted: list[Path] = []
    for name in (*STEM_NAMES, INSTRUMENTAL_NAME):
        wav = directory / f"{name}.wav"
        if not wav.is_file():
            continue
        audio, sample_rate = soundfile.read(wav, always_2d=True)
        audio = np.asarray(audio, dtype=np.float64)
        if audio.size == 0 or int(sample_rate) <= 0:
            raise ValueError(f"unreadable stem {wav}")
        stored = audio
        peak = float(np.max(np.abs(stored)))
        if peak > 1.0:
            stored = stored * (0.99 / peak)
        flac = directory / f"{name}.flac"
        soundfile.write(flac, stored, int(sample_rate), format="FLAC", subtype="PCM_24")
        check, check_rate = soundfile.read(flac, always_2d=True)
        check = np.asarray(check, dtype=np.float64)
        error = float(np.max(np.abs(check - stored))) if stored.size else 0.0
        shape_ok = check.shape == stored.shape and int(check_rate) == int(sample_rate)
        if not shape_ok or error > _FLAC_ERROR:
            flac.unlink(missing_ok=True)
            raise ValueError(f"flac check failed for {wav.name} (error {error:.3e})")
        wav.unlink()
        converted.append(flac)
        logger.info("converted %s to flac", wav.name)
    return converted


def _window_dir(out_dir: Path, start: float | None, end: float | None) -> Path:
    """Keep a partial separation out of the full-song cache."""
    if start is None and end is None:
        return out_dir
    start_label = "start" if start is None else f"{start:.2f}"
    end_label = "end" if end is None else f"{end:.2f}"
    return out_dir / f"window_{start_label}_{end_label}"


def _rms(samples: np.ndarray) -> float:
    """Root-mean-square of one vocal frame. An empty frame is silence."""
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def _write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    """Write a float WAV. ``audio`` is ``(channels, samples)`` or one channel."""
    _write_audio(path, audio, sr)


def _write_flac(path: Path, audio: np.ndarray, sr: int) -> None:
    """Write a 24-bit FLAC. ``audio`` is ``(channels, samples)`` or one channel."""
    _write_audio(path, audio, sr)


def _write_audio(path: Path, audio: np.ndarray, sr: int) -> None:
    """Write FLAC or float WAV. ``audio`` is ``(channels, samples)`` or one channel."""
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 2:
        data = data.T
    if path.suffix.lower() == ".flac":
        soundfile.write(path, data, sr, format="FLAC", subtype="PCM_24")
        return
    soundfile.write(path, data, sr, subtype="FLOAT")


def main(argv: list[str] | None = None) -> int:
    """Separate one file into ``data/stems/<song id>/`` and print the vocal summary."""
    parser = argparse.ArgumentParser(description="Separate one song into stems.")
    parser.add_argument("file", nargs="?", type=Path)
    parser.add_argument("--start", type=float, default=None)
    parser.add_argument("--end", type=float, default=None)
    parser.add_argument(
        "--instrumentals",
        action="store_true",
        help="Mix the no-vocal file for every song that already has stems.",
    )
    parser.add_argument(
        "--low-priority",
        action="store_true",
        help="Run this process below normal priority.",
    )
    parser.add_argument("--threads", type=int, default=None, help="CPU threads for Demucs.")
    args = parser.parse_args(argv)
    if args.low_priority:
        _lower_process_priority()
    if args.threads is not None:
        global _thread_override
        _thread_override = args.threads
    if args.instrumentals:
        written = export_saved_instrumentals()
        if not written:
            print("No finished stem folders to mix.")
            return 1
        for path in written:
            print(path)
        return 0
    if args.file is None:
        print("Give a song file, or pass --instrumentals.")
        return 1
    source = args.file.expanduser().resolve()
    file_hash = compute_file_hash(source)
    profile = SongProfile(song_id=file_hash, file_path=str(source), file_hash=file_hash)
    updated = analyze_stems(
        profile,
        source,
        settings.sample_rate,
        start=args.start,
        end=args.end,
    )
    active = sum(1 for value in updated.vocal_activity if value >= VOCAL_THRESHOLD)
    print(f"Song: {source.name}")
    for name, path in updated.stem_paths.items():
        print(f"  {name}: {path}")
    print(f"Vocal frames above {VOCAL_THRESHOLD:.2f}: {active} of {len(updated.vocal_activity)}")
    placed = place_instrumental(source)
    if placed is not None:
        print(f"No-vocal mix: {placed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
