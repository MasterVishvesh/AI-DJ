"""Print the key, Camelot code, and confidence for every audio file in a folder."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aidj.analyzer.key_detector import detect_key
from aidj.ingest.loader import load_audio

_AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}


def _audio_files(folder: Path) -> list[Path]:
    """Return audio files directly inside ``folder``, sorted by name."""
    files = (path for path in folder.iterdir() if path.is_file())
    songs = [path for path in files if path.suffix.lower() in _AUDIO_SUFFIXES]
    return sorted(
        path
        for path in songs
        if not path.stem.endswith(
            (".beat-check", ".grid-check", ".grid-extrapolated", ".instrumental")
        )
    )


def main(argv: list[str] | None = None) -> int:
    """Analyze one folder and print one result line per file."""
    parser = argparse.ArgumentParser(description="Print key estimates for a folder of songs.")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    folder = args.folder.expanduser().resolve()
    files = _audio_files(folder)
    if not files:
        print(f"No audio files in {folder}")
        return 1
    for path in files:
        audio, sample_rate = load_audio(path, sr=44100, mono=False)
        estimate = detect_key(audio, sample_rate)
        print(f"{path.name}\t{estimate.key}\t{estimate.camelot_code}\t{estimate.confidence:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
