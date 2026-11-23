"""Compare rounds in a set log.

The share of identical consecutive pairs is the pairs from the earlier round
that also appear, in the same order, in the next round, divided by the number
of pairs in the earlier round. With 8 or more songs that share should stay
at or under 30 percent.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import Counter
from pathlib import Path


def format_report(path: Path) -> str:
    """The round comparison for one set log."""
    rows = _rows(path)
    grouped = _by_round(rows)
    songs = {row["song"] for row in rows}
    lines = [f"{path}", f"songs {len(songs)}  rounds {len(grouped)}  plays {len(rows)}"]
    shares: list[float] = []
    numbers = sorted(grouped)
    for earlier, later in zip(numbers, numbers[1:], strict=False):
        left = _pairs(grouped[earlier])
        right = _pairs(grouped[later])
        shared = _share(left, right)
        shares.append(shared)
        distance = edit_distance(
            [row["song"] for row in grouped[earlier]],
            [row["song"] for row in grouped[later]],
        )
        lines.append(
            f"rounds {earlier} and {later}: identical consecutive pairs {shared:.0%}  "
            f"order edit distance {distance}"
        )
    for number in numbers:
        group = grouped[number]
        lengths = _lengths(group)
        if lengths:
            lines.append(
                f"round {number} window bars  min {min(lengths):.1f}  "
                f"median {statistics.median(lengths):.1f}  max {max(lengths):.1f}"
            )
        lines.append(f"round {number} entry types  {_counts(group, 'entry_type')}")
        lines.append(f"round {number} moves  {_counts(group, 'entry_move')}")
    lines.append(_verdict(len(songs), shares))
    return "\n".join(lines)


def edit_distance(left: list[str], right: list[str]) -> int:
    """How many inserts, deletes, and replacements turn ``left`` into ``right``."""
    previous = list(range(len(right) + 1))
    for index, item in enumerate(left, start=1):
        current = [index]
        for other_index, other in enumerate(right, start=1):
            cost = 0 if item == other else 1
            current.append(
                min(
                    current[-1] + 1,
                    previous[other_index] + 1,
                    previous[other_index - 1] + cost,
                )
            )
        previous = current
    return previous[-1]


def _rows(path: Path) -> list[dict[str, str]]:
    """Every play row. The file is UTF-8."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _by_round(rows: list[dict[str, str]]) -> dict[int, list[dict[str, str]]]:
    """Rows grouped by the round column, in file order."""
    grouped: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(int(row["round"]), []).append(row)
    return grouped


def _pairs(rows: list[dict[str, str]]) -> list[tuple[str, str]]:
    """Consecutive song names inside one round."""
    names = [row["song"] for row in rows]
    return list(zip(names, names[1:], strict=False))


def _share(left: list[tuple[str, str]], right: list[tuple[str, str]]) -> float:
    """The fraction of ``left`` pairs that also occur in ``right``."""
    if not left:
        return 0.0
    return len(set(left) & set(right)) / len(left)


def _lengths(rows: list[dict[str, str]]) -> list[float]:
    """Window length in bars."""
    return [float(row["bars"]) for row in rows if row.get("bars")]


def _counts(rows: list[dict[str, str]], column: str) -> str:
    """How often each value appears. A missing column is reported as such."""
    if rows and column not in rows[0]:
        return "not in this log"
    counts = Counter(row.get(column) or "(none)" for row in rows)
    if column == "entry_move":
        counts.pop("(none)", None)
        counts.pop("", None)
    if not counts:
        return "(none)"
    return ", ".join(f"{name} {count}" for name, count in sorted(counts.items()))


def _verdict(songs: int, shares: list[float]) -> str:
    """Whether consecutive rounds stay under the 30 percent pair limit."""
    if songs < 8:
        return "fewer than 8 songs, so the 30 percent pair limit does not apply"
    if not shares:
        return "only one round, so there is no pair share to compare"
    worst = max(shares)
    if worst <= 0.30:
        return (
            f"yes: at most 30 percent of consecutive pairs are shared "
            f"(largest share {worst:.0%})"
        )
    return (
        f"no: more than 30 percent of consecutive pairs are shared "
        f"(largest share {worst:.0%})"
    )


def main(argv: list[str] | None = None) -> int:
    """Read a set log and print the round comparison."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Compare rounds in a set log")
    parser.add_argument("path", nargs="?", default="data/output/set_log.csv")
    args = parser.parse_args(argv)
    path = Path(args.path)
    if not path.is_file():
        print(f"no set log at {path}")
        return 1
    print(format_report(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
