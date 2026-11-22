"""Ask for a rating of each rendered transition and keep every answer.

Run ``python scripts/rate_transitions.py --seed`` to store the listening notes
collected before this tool existed. Those rows use source ``seed``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from aidj.analyzer.structure import choose_play_window
from aidj.analyzer.transition import build_mix_plan
from aidj.analyzer.transition_map import collect_features, format_position_map
from aidj.config import settings
from aidj.ingest.loader import compute_file_hash
from aidj.listening import LISTENING_PAIRS, RATING_TAGS
from aidj.schemas import MixPlan, SongProfile
from aidj.store.database import get_profile_by_hash
from aidj.store.transition_log import export_csv, list_ratings, save_rating
from aidj.store.vector_index import VectorIndex

_SEED_NOTES: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    (
        "SOLID BODY",
        "UDI UDI",
        ("smooth_beats", "mood_mismatch", "too_short_to_judge"),
        "Haryanvi into a soft romantic song",
    ),
    (
        "Hero Honda",
        "SOLID BODY",
        ("smooth_beats", "spoken_intro_issue", "too_short_to_judge"),
        "",
    ),
    (
        "Fortuner",
        "Gori Nache",
        ("smooth_beats", "cut_mid_word", "too_short_to_judge"),
        "",
    ),
    (
        "SOLID BODY",
        "Abhi Toh Party",
        ("smooth_beats", "vibe_shift_bad"),
        "technically a perfect match but moves from Haryanvi to a party mashup",
    ),
    ("52 GAJ", "SOLID BODY", ("smooth_beats",), ""),
    ("Fortuner", "Hero Honda", ("smooth_beats",), ""),
)


def main(argv: list[str] | None = None) -> int:
    """List the transitions, then either seed the log or ask for ratings."""
    parser = argparse.ArgumentParser(description="Rate rendered transitions.")
    parser.add_argument("--seed", action="store_true", help="Store the existing listening notes.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=settings.data_dir / "output" / "transition_log.csv",
        help="Where to write the CSV export.",
    )
    args = parser.parse_args(argv)
    songs = _load_songs()
    index = VectorIndex().load()
    if args.seed:
        _seed(songs, index)
    else:
        _ask(songs, index)
    export_csv(args.csv)
    print(f"saved {len(list_ratings())} rows, csv {args.csv}")
    return 0


def _seed(songs: dict[str, SongProfile], index: VectorIndex) -> None:
    """Insert one weak-label row for each pair. A second run keeps both."""
    for outgoing_name, incoming_name, tags, note in _SEED_NOTES:
        features = _features(songs[outgoing_name], songs[incoming_name], index)
        save_rating(features, tags=list(tags), note=note, rating=None, source="seed")
        print(f"seeded {outgoing_name} -> {incoming_name}: {', '.join(tags)}")


def _ask(songs: dict[str, SongProfile], index: VectorIndex) -> None:
    """Show the position map and record one rating for each listening file."""
    numbered = ", ".join(f"{number}. {tag}" for number, tag in enumerate(RATING_TAGS, start=1))
    print("Tags: " + numbered)
    for outgoing_name, incoming_name, _stem in LISTENING_PAIRS:
        outgoing = songs[outgoing_name]
        incoming = songs[incoming_name]
        features = _features(outgoing, incoming, index)
        plan = _plan(outgoing, incoming)
        print()
        print(format_position_map(outgoing, incoming, plan))
        print(f"  file data/output/{_file_stem(outgoing_name, incoming_name)}.wav")
        rating_text = input("Rating 1-5 (blank skips): ").strip()
        if not rating_text:
            continue
        rating = int(rating_text)
        if not 1 <= rating <= 5:
            print("skipped, rating must be 1 to 5")
            continue
        raw_tags = input("Tags (numbers or names, comma separated): ").strip()
        note = input("Note: ").strip()
        save_rating(features, tags=_parse_tags(raw_tags), note=note, rating=rating, source="user")


def _features(
    outgoing: SongProfile,
    incoming: SongProfile,
    index: VectorIndex,
) -> dict[str, object]:
    """Features for the vocal-aware plan of this pair."""
    out_entry, out_exit = choose_play_window(outgoing, settings.min_played_fraction)
    in_entry, in_exit = choose_play_window(incoming, settings.min_played_fraction)
    plan = build_mix_plan(
        outgoing,
        incoming,
        out_exit.time,
        in_entry.time,
        beatmatch_a=out_exit.beatmatch_ok,
        beatmatch_b=in_entry.beatmatch_ok,
        overlap_bars=4,
        a_entry=out_entry.time,
    )
    return collect_features(
        outgoing,
        incoming,
        plan,
        a_entry=out_entry.time,
        b_exit=in_exit.time,
        index=index,
    )


def _plan(outgoing: SongProfile, incoming: SongProfile) -> MixPlan:
    """The same plan the position map is printed from."""
    out_entry, out_exit = choose_play_window(outgoing, settings.min_played_fraction)
    in_entry, _in_exit = choose_play_window(incoming, settings.min_played_fraction)
    return build_mix_plan(
        outgoing,
        incoming,
        out_exit.time,
        in_entry.time,
        beatmatch_a=out_exit.beatmatch_ok,
        beatmatch_b=in_entry.beatmatch_ok,
        overlap_bars=4,
        a_entry=out_entry.time,
    )


def _parse_tags(raw: str) -> list[str]:
    """Accept tag names or their numbers from the printed list."""
    chosen: list[str] = []
    for piece in raw.split(","):
        token = piece.strip()
        if not token:
            continue
        if token.isdigit():
            index = int(token) - 1
            if 0 <= index < len(RATING_TAGS):
                chosen.append(RATING_TAGS[index])
            continue
        if token in RATING_TAGS:
            chosen.append(token)
    return chosen


def _file_stem(outgoing_name: str, incoming_name: str) -> str:
    """The output file stem for this listening pair."""
    for left, right, stem in LISTENING_PAIRS:
        if left == outgoing_name and right == incoming_name:
            return stem
    return "transition"


def _load_songs() -> dict[str, SongProfile]:
    """Stored profiles for the listening songs."""
    wanted = {name for pair in LISTENING_PAIRS for name in pair[:2]}
    found: dict[str, SongProfile] = {}
    folders = [settings.raw_tracks_dir / "New folder", settings.raw_tracks_dir]
    for folder in folders:
        if not folder.is_dir():
            continue
        for path in folder.glob("*.mp3"):
            label = next((name for name in wanted if name.lower() in path.name.lower()), None)
            if label is None or label in found:
                continue
            profile = get_profile_by_hash(compute_file_hash(path))
            if profile is not None:
                found[label] = profile
    missing = wanted - set(found)
    if missing:
        raise FileNotFoundError(f"missing songs: {', '.join(sorted(missing))}")
    return found


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    raise SystemExit(main())
