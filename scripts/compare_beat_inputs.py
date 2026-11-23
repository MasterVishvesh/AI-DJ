"""Compare Beat This! on the file, the normalized cache, and a mono downmix.

Each input is tracked twice. The pipeline currently analyzes the cache.
This script does not change that choice.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from aidj.analyzer.beat_grid import find_beat_faults, refine_beat_grid
from aidj.analyzer.beat_tracker import BeatThisBackend, to_mono
from aidj.config import settings
from aidj.ingest.loader import load_audio
from aidj.store.database import list_songs


def main(argv: list[str] | None = None) -> int:
    """Print one row per song, input, and repeat."""
    parser = argparse.ArgumentParser(description="Compare Beat This! inputs.")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    folder = args.folder.expanduser().resolve()
    songs = [
        profile
        for profile in list_songs()
        if Path(profile.file_path).parent == folder and Path(profile.file_path).is_file()
    ]
    songs.sort(key=lambda profile: Path(profile.file_path).name)
    tracker = BeatThisBackend()
    print(
        "song\tinput\trun\tbeats\tdoubled\tgaps\tgrid_bpm\tstored_beats\tmatches_other_run",
        flush=True,
    )
    for profile in songs:
        source = Path(profile.file_path)
        cache = settings.cache_dir / f"{profile.file_hash}.wav"
        variants = {
            "file": _load(source, mono=False),
            "cache": _load(cache, mono=False),
            "mono": _load(source, mono=True),
        }
        for name, (audio, sample_rate) in variants.items():
            first: list[float] | None = None
            for run in (1, 2):
                beats = _track(tracker, audio, sample_rate)
                fit = refine_beat_grid(beats, profile.duration)
                faults = find_beat_faults(beats)
                doubled = sum(1 for fault in faults if fault.kind == "doubled")
                gaps = sum(1 for fault in faults if fault.kind == "missing")
                same = ""
                if run == 2 and first is not None:
                    same = "yes" if _same(first, beats) else "no"
                if run == 1:
                    first = beats
                print(
                    f"{source.name}\t{name}\t{run}\t{len(beats)}\t{doubled}\t{gaps}\t"
                    f"{fit.grid_bpm}\t{len(profile.beat_times)}\t{same}",
                    flush=True,
                )
        del variants
    return 0


def _load(path: Path, mono: bool) -> tuple[np.ndarray, int]:
    """Decode one file the way the listening script or librosa mono would."""
    return load_audio(path, sr=settings.sample_rate, mono=mono)


def _track(tracker: BeatThisBackend, audio: np.ndarray, sample_rate: int) -> list[float]:
    """Run one Beat This! pass and return beat times in seconds."""
    result = tracker.analyze(to_mono(audio) if audio.ndim == 1 else audio, sample_rate)
    return list(result.beat_times)


def _same(left: list[float], right: list[float]) -> bool:
    """True when two beat lists are the same times."""
    if len(left) != len(right):
        return False
    return bool(np.allclose(left, right, atol=1e-6, rtol=0.0))


if __name__ == "__main__":
    raise SystemExit(main())
