"""Print phrase boundaries, sections, and mix points for one song."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aidj.analyzer.beat_tracker import stored_profile, track_file
from aidj.analyzer.energy import analyze_energy
from aidj.analyzer.structure import (
    analyze_structure,
    find_mix_in_candidates,
    find_mix_out_candidates,
)
from aidj.ingest.loader import load_audio


def main(argv: list[str] | None = None) -> int:
    """Print stored phrases and sections. ``--recompute`` tracks the normalized cache."""
    parser = argparse.ArgumentParser(description="Print phrase and section times for one song.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--backend", default="auto", choices=("auto", "beat_this", "librosa"))
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Run beats on the normalized cache, then rebuild energy and sections.",
    )
    args = parser.parse_args(argv)
    source = args.file.expanduser().resolve()
    if args.recompute:
        profile, audio, sample_rate = track_file(source, backend=args.backend)
        profile = analyze_energy(audio, sample_rate, profile)
        profile = analyze_structure(audio, sample_rate, profile)
    else:
        profile = stored_profile(source)
        if profile is None:
            print("No stored beats. Re-run with --recompute.")
            return 1
        audio, sample_rate = load_audio(source, sr=44100, mono=False)
        if not profile.phrase_boundaries:
            profile = analyze_energy(audio, sample_rate, profile)
            profile = analyze_structure(audio, sample_rate, profile)

    print(f"Duration: {profile.duration:.1f}s")
    print("Phrases (8-bar starts):")
    for time in profile.phrase_boundaries:
        print(f"  {time:7.2f}s")
    print("Sections:")
    for section in profile.sections:
        print(f"  {section.start:7.2f}-{section.end:7.2f}s  {section.label}")
    mix_in = ", ".join(
        f"{point.time:.2f}s" + ("" if point.beatmatch_ok else " (no beatmatch)")
        for point in find_mix_in_candidates(profile)
    )
    mix_out = ", ".join(
        f"{point.time:.2f}s" + ("" if point.beatmatch_ok else " (no beatmatch)")
        for point in find_mix_out_candidates(profile)
    )
    print("Mix in:", mix_in or "none")
    print("Mix out:", mix_out or "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
