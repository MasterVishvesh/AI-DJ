"""List joins in a set log whose beat grids are more than 10 ms apart."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

LIMIT_MS = 10.0


def loose_joins(path: Path) -> list[str]:
    """One line per join whose maximum beat gap is above 10 ms."""
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if rows and "beat_lock_max_ms" not in rows[0]:
        raise ValueError("set log has no beat_lock_max_ms column")
    found: list[str] = []
    for row in rows:
        raw = (row.get("beat_lock_max_ms") or "").strip()
        if not raw:
            continue
        error = float(raw)
        if error > LIMIT_MS:
            median = (row.get("beat_lock_median_ms") or "").strip()
            found.append(
                f"order {row.get('order', '')} {row.get('song', '')} "
                f"max {error:.1f} ms median {median} ms"
            )
    return found


def main(argv: list[str] | None = None) -> int:
    """Read the set log and print every join above 10 ms."""
    parser = argparse.ArgumentParser(
        description="List joins whose beat grids are more than 10 ms apart"
    )
    parser.add_argument("path", nargs="?", default="data/output/set_log.csv")
    args = parser.parse_args(argv)
    path = Path(args.path)
    if not path.is_file():
        print(f"no set log at {path}")
        return 1
    try:
        found = loose_joins(path)
    except ValueError as exc:
        print(exc)
        return 1
    if not found:
        print("no join is over 10 ms")
        return 0
    for line in found:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
