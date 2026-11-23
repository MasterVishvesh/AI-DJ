"""Set how many seconds to skip at the start of one song.

The first matching row in data/start_offsets.csv is the one the planner uses.
The start then snaps to the next downbeat.
"""

from __future__ import annotations

import argparse
import sys

from aidj.decision.simple import clock, upsert_offset


def main(argv: list[str] | None = None) -> int:
    """Add or replace one ``title_contains, start_seconds`` row."""
    parser = argparse.ArgumentParser(description="Skip talk at the start of a song")
    parser.add_argument("title", help="text that appears in the file name")
    parser.add_argument("seconds", type=float, help="seconds to skip before the downbeat snap")
    args = parser.parse_args(argv)
    path = upsert_offset(args.title, args.seconds)
    print(f"{args.title} starts at {clock(args.seconds)}  ({path})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
