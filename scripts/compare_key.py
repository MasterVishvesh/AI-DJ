"""Compare full-mix key with the key heard from bass plus other."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from aidj.analyzer.key_detector import detect_key, load_bass_other_audio
from aidj.config import settings
from aidj.ingest.loader import compute_file_hash, load_audio

_AUDIO_SUFFIXES = {".mp3", ".wav", ".flac", ".m4a", ".ogg"}


def main(argv: list[str] | None = None) -> int:
    """Print both key estimates for every song in a folder. The stored key is unchanged."""
    parser = argparse.ArgumentParser(description="Compare full-mix key with bass+other key.")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    folder = args.folder.expanduser().resolve()
    songs = [
        path
        for path in sorted(folder.iterdir())
        if path.is_file()
        and path.suffix.lower() in _AUDIO_SUFFIXES
        and not path.stem.endswith(
            (".beat-check", ".grid-check", ".grid-extrapolated", ".instrumental")
        )
    ]
    if not songs:
        print(f"No songs in {folder}")
        return 1
    print("title\tmix_key\tmix_camelot\tmix_confidence\tbass_other_key\tbass_other_camelot\tbass_other_confidence")
    for source in songs:
        audio, sample_rate = load_audio(source, sr=settings.sample_rate, mono=False)
        mix = detect_key(audio, sample_rate)
        stemmed = load_bass_other_audio(compute_file_hash(source), sample_rate)
        if stemmed is None:
            print(f"{source.name}\t{mix.key}\t{mix.camelot_code}\t{mix.confidence:.2f}\t\t\t")
            continue
        other = detect_key(stemmed, sample_rate)
        print(
            f"{source.name}\t{mix.key}\t{mix.camelot_code}\t{mix.confidence:.2f}\t"
            f"{other.key}\t{other.camelot_code}\t{other.confidence:.2f}"
        )
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
