"""Test the current analysis on every song in a folder, one song at a time.

For each song this writes a beat-click WAV beside the file, then separates
vocals, drums, bass, and other under data/stems. A text report in the folder
records the tempo, key, sections, and stem paths. Songs already finished are
skipped, so the command can be run again after a stop.

Pass ``--from`` and ``--to`` to give each terminal its own songs. Song numbers
start at 1 in alphabetical file order. Two terminals must not use the same number.
"""

from __future__ import annotations

import argparse
import logging
import sys
import traceback
from pathlib import Path

import soundfile

from aidj.analyzer.beat_tracker import format_report, track_file
from aidj.analyzer.energy import analyze_energy
from aidj.analyzer.key_detector import analyze_key
from aidj.analyzer.stems import (
    INSTRUMENTAL_NAME,
    STEM_NAMES,
    VOCAL_THRESHOLD,
    analyze_stems,
    place_instrumental,
)
from aidj.analyzer.structure import analyze_structure
from aidj.config import project_root, settings
from aidj.ingest.loader import compute_file_hash, load_audio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_beats import overlay_clicks  # noqa: E402

_AUDIO_SUFFIXES = {".mp3", ".wav", ".flac", ".m4a", ".ogg"}


def list_songs(folder: Path) -> list[Path]:
    """Return real songs in ``folder``, skipping generated beat-check files."""
    songs: list[Path] = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in _AUDIO_SUFFIXES:
            continue
        if path.stem.endswith(
            (".beat-check", ".grid-check", ".grid-extrapolated", f".{INSTRUMENTAL_NAME}")
        ):
            continue
        songs.append(path)
    return songs


def select_songs(songs: list[Path], start: int, end: int) -> list[Path]:
    """Return songs numbered ``start`` through ``end``. Numbers start at 1."""
    count = len(songs)
    if start < 1 or end < 1:
        raise ValueError(f"Song numbers start at 1. Got {start} to {end}.")
    if start > end:
        raise ValueError(f"--from {start} is after --to {end}.")
    if start > count or end > count:
        raise ValueError(f"This folder has {count} songs. Use numbers from 1 to {count}.")
    return songs[start - 1 : end]


def report_path_for(folder: Path, start: int, end: int, total: int, ranged: bool) -> Path:
    """Keep each terminal's report in its own file when a range was requested."""
    if not ranged and start == 1 and end == total:
        return folder / "test-report.txt"
    return folder / f"test-report-{start}-to-{end}.txt"


def beat_check_path(source: Path) -> Path:
    """Path of the click-overlay WAV written next to ``source``."""
    return source.with_name(f"{source.stem}.beat-check.wav")


def stems_ready(song_id: str) -> bool:
    """True when vocals, drums, bass, and other already exist for this song."""
    folder = settings.stems_dir / song_id
    return all((folder / f"{name}.wav").is_file() for name in STEM_NAMES)


def process_song(source: Path, backend: str, report_path: Path) -> None:
    """Analyze one song and append its listening files to the report."""
    print(f"\n=== {source.name} ===", flush=True)
    file_hash = compute_file_hash(source)
    beat_path = beat_check_path(source)
    print("Finding beats on the normalized cache...", flush=True)
    profile, _, _ = track_file(source, backend=backend)
    audio, sample_rate = load_audio(source, sr=settings.sample_rate, mono=False)
    mixed = overlay_clicks(audio, sample_rate, profile.beat_times, profile.downbeat_times)
    interleaved = mixed.T if mixed.ndim == 2 else mixed
    soundfile.write(beat_path, interleaved, sample_rate)
    print(format_report(profile), flush=True)
    print(f"Wrote {beat_path}", flush=True)

    print("Finding key, energy, and sections...", flush=True)
    profile = analyze_key(audio, sample_rate, profile)
    profile = analyze_energy(audio, sample_rate, profile)
    profile = analyze_structure(audio, sample_rate, profile)
    print(
        f"Key: {profile.key}  {profile.camelot_code}  confidence {profile.key_confidence}",
        flush=True,
    )

    if stems_ready(file_hash):
        print("Stems already exist. Skipping separation.", flush=True)
        profile = analyze_stems(profile, audio, sample_rate)
    else:
        print(
            "Separating vocals, drums, bass, other, and the full mix without vocals.",
            flush=True,
        )
        profile = analyze_stems(profile, audio, sample_rate)
    listening = place_instrumental(source)

    active = sum(1 for value in profile.vocal_activity if value >= VOCAL_THRESHOLD)
    lines = [
        f"Song: {source.name}",
        format_report(profile),
        f"Key: {profile.key}  {profile.camelot_code}  confidence {profile.key_confidence}",
        "Sections:",
    ]
    for section in profile.sections:
        lines.append(f"  {section.start:.2f}-{section.end:.2f}s  {section.label}")
    lines.append(f"Beat check: {beat_path}")
    lines.append("Stems:")
    lines.extend(f"  {name}: {path}" for name, path in profile.stem_paths.items())
    vocal_line = (
        f"Vocal frames above {VOCAL_THRESHOLD:.2f}: "
        f"{active} of {len(profile.vocal_activity)}"
    )
    lines.append(vocal_line)
    lines.append("")
    with report_path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print(vocal_line, flush=True)
    if listening is not None:
        print(f"No-vocal mix: {listening}", flush=True)
    print(f"Finished {source.name}", flush=True)


def main(argv: list[str] | None = None) -> int:
    """Process every song in a folder, continuing after a single-song failure."""
    parser = argparse.ArgumentParser(description="Beat-check and separate every song in a folder.")
    parser.add_argument(
        "folder",
        nargs="?",
        type=Path,
        default=project_root() / "data" / "raw_tracks" / "New folder",
    )
    parser.add_argument("--backend", default="auto", choices=("auto", "beat_this", "librosa"))
    parser.add_argument(
        "--from",
        dest="start",
        type=int,
        default=None,
        metavar="N",
        help="First song number for this terminal, counting from 1.",
    )
    parser.add_argument(
        "--to",
        dest="end",
        type=int,
        default=None,
        metavar="N",
        help="Last song number for this terminal, counting from 1.",
    )
    args = parser.parse_args(argv)
    folder = args.folder.expanduser().resolve()
    songs = list_songs(folder)
    if not songs:
        print(f"No songs in {folder}")
        return 1

    start = 1 if args.start is None else args.start
    end = len(songs) if args.end is None else args.end
    ranged = args.start is not None or args.end is not None
    try:
        chosen = select_songs(songs, start, end)
    except ValueError as error:
        print(error)
        return 1

    print("Song list:", flush=True)
    for index, source in enumerate(songs, start=1):
        marker = "  <-- this terminal" if start <= index <= end else ""
        print(f"  {index}. {source.name}{marker}", flush=True)
    report_path = report_path_for(folder, start, end, len(songs), ranged)
    print(f"This terminal: songs {start} to {end}", flush=True)
    print(
        "Each full song can take 15 to 30 minutes because stem separation runs on the CPU.",
        flush=True,
    )
    print(f"Report: {report_path}", flush=True)
    failures = 0
    for index, source in enumerate(chosen, start=start):
        print(f"\nSong {index} of {len(songs)}", flush=True)
        try:
            process_song(source, args.backend, report_path)
        except Exception:
            failures += 1
            print(f"FAILED {source.name}", flush=True)
            traceback.print_exc()
            with report_path.open("a", encoding="utf-8") as handle:
                handle.write(f"FAILED: {source.name}\n\n")
    print(f"\nDone. {len(chosen) - failures} succeeded, {failures} failed.", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
