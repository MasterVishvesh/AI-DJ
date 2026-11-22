"""Ask for a play window and store it. The four listened examples are seeded here only."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from aidj.schemas import SongProfile
from aidj.store.database import list_songs
from aidj.store.play_windows import ENTRY_TYPES, EXIT_TYPES, list_windows, save_window

logger = logging.getLogger(__name__)

# The only copy of the hand-picked windows. Other code reads them from the table.
_SEEDS = (
    {
        "match": "fortuner",
        "main_start": 11.0,
        "preferred_end": 70.0,
        "max_end": None,
        "skips": [],
        "entry_type": "intro_entry",
        "exit_type": "other",
        "notes": (
            "After 1:10 either mix into the next song or skip the instrumental "
            "break to the next vocal paragraph."
        ),
    },
    {
        "match": "gori nache",
        "main_start": 10.0,
        "preferred_end": 84.0,
        "max_end": 105.0,
        "skips": [(23.0, 30.0)],
        "entry_type": "intro_entry",
        "exit_type": "other",
        "notes": "Skip the long instrumental after the opening vocal, and stop by 1:45.",
    },
    {
        "match": "solid body",
        "main_start": 12.0,
        "preferred_end": 83.0,
        "max_end": 110.0,
        "skips": [],
        "entry_type": "intro_entry",
        "exit_type": "other",
        "notes": "Take over after the intro and leave between 1:23 and 1:50.",
    },
    {
        "match": "hero honda",
        "main_start": 18.0,
        "preferred_end": 100.0,
        "max_end": None,
        "skips": [],
        "entry_type": "intro_entry",
        "exit_type": "other",
        "notes": "Take over after the intro and leave at 1:40.",
    },
)


def seed_hand_picked() -> int:
    """Store the four listened windows once. A second run does not add rows."""
    songs = list_songs()
    added = 0
    for seed in _SEEDS:
        profile = _match_song(songs, str(seed["match"]))
        if profile is None:
            logger.warning("no song matched %s", seed["match"])
            continue
        already = [
            row
            for row in list_windows(profile.song_id)
            if row.source == "seed" and row.main_start == seed["main_start"]
        ]
        if already:
            continue
        save_window(
            profile.song_id,
            main_start=float(seed["main_start"]),  # type: ignore[arg-type]
            preferred_end=float(seed["preferred_end"]),  # type: ignore[arg-type]
            max_end=seed["max_end"],  # type: ignore[arg-type]
            skips=list(seed["skips"]),  # type: ignore[arg-type]
            entry_type=str(seed["entry_type"]),
            exit_type=str(seed["exit_type"]),
            notes=str(seed["notes"]),
            source="seed",
        )
        added += 1
        logger.info("seeded window for %s", Path(profile.file_path).name)
    return added


def main(argv: list[str] | None = None) -> int:
    """Seed the listened windows, or ask for a window for one song."""
    parser = argparse.ArgumentParser(description="Store a play window for one song.")
    parser.add_argument("song", nargs="?", help="Part of the file name.")
    parser.add_argument("--seed", action="store_true", help="Store the four listened windows.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.seed:
        print(f"Seeded {seed_hand_picked()} windows")
        return 0
    if not args.song:
        parser.error("give a song name, or pass --seed")
    profile = _match_song(list_songs(), args.song)
    if profile is None:
        print(f"No stored song matches {args.song}")
        return 1
    print(Path(profile.file_path).name)
    print("This adds a window. Earlier windows for this song stay.")
    print("Times can be m:ss or seconds. Leave a line blank to skip it.")
    while True:
        _ask_window(profile)
        if input("Add another window for this song? [y/N] ").strip().lower() != "y":
            break
    return 0


def _ask_window(profile: SongProfile) -> None:
    """Prompt for one window, including as many skip regions as needed."""
    entry_point = _ask_time("entry_point (first audible moment)")
    main_start = _ask_time("main_start (where it takes over)")
    preferred_end = _ask_time("preferred_end")
    max_end = _ask_time("max_end")
    entry_type = _ask_choice("entry_type", ENTRY_TYPES, "intro_entry")
    exit_type = _ask_choice("exit_type", EXIT_TYPES, "other")
    notes = input("notes: ").strip()
    skips: list[tuple[float, float]] = []
    while True:
        skip_from = _ask_time("skip_from (blank to finish skips)")
        if skip_from is None:
            break
        skip_to = _ask_time("skip_to")
        if skip_to is None:
            break
        skips.append((skip_from, skip_to))
    row = save_window(
        profile.song_id,
        entry_point=entry_point,
        main_start=main_start,
        preferred_end=preferred_end,
        max_end=max_end,
        skips=skips,
        entry_type=entry_type,
        exit_type=exit_type,
        notes=notes,
        source="user",
    )
    print(f"Stored window {row.window_id}")


def _ask_time(label: str) -> float | None:
    """Read one time. A blank line means the field was left empty."""
    while True:
        text = input(f"{label}: ").strip()
        if not text:
            return None
        try:
            return _parse_time(text)
        except ValueError:
            print("Use m:ss or seconds.")


def _ask_choice(label: str, options: tuple[str, ...], default: str) -> str:
    """Read one of the allowed labels."""
    shown = ", ".join(options)
    while True:
        text = input(f"{label} [{shown}] ({default}): ").strip()
        if not text:
            return default
        if text in options:
            return text
        print(f"Choose one of: {shown}")


def _parse_time(text: str) -> float:
    """Parse ``1:23`` or a number of seconds."""
    if ":" not in text:
        return float(text)
    minutes, seconds = text.split(":", 1)
    return int(minutes) * 60 + float(seconds)


def _match_song(songs: list[SongProfile], query: str) -> SongProfile | None:
    """Return the song whose file name contains ``query``.

    When two copies match, the one with a vocal track is the listened file.
    """
    needle = query.lower()
    matches = [song for song in songs if needle in Path(song.file_path).name.lower()]
    if len(matches) == 1:
        return matches[0]
    voiced = [song for song in matches if song.vocal_activity]
    if len(voiced) == 1:
        return voiced[0]
    if len(matches) > 1:
        print("More than one song matched:")
        for song in matches:
            print(f"  {Path(song.file_path).name}")
    return None


if __name__ == "__main__":
    sys.exit(main())
