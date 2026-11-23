"""Compare takeover rules on the four annotated songs. No mixes are rendered.

The rules do not read the annotation. The best supported one is the default
in aidj.config.Settings.main_start_rule. The other names stay selectable.
"""

from __future__ import annotations

import sys
from pathlib import Path

from aidj.analyzer.window_options import START_RULES, main_start_time
from aidj.analyzer.windows import within_one_bar
from aidj.config import settings
from aidj.schemas import SongProfile
from aidj.store.database import list_songs
from aidj.store.play_windows import list_windows

_LABELS = {
    "stretch": "first downbeat of the long reliable stretch",
    "vocal_phrase": "first downbeat after the opening vocal phrase",
    "drum_bass": "first downbeat after the drum-plus-bass onset",
    "reliable": "first reliable downbeat",
}


def comparison_lines() -> list[str]:
    """One block per song, then how many starts land within one bar."""
    songs = {song.song_id: song for song in list_songs()}
    rows = [
        row
        for row in list_windows()
        if row.source == "seed" and row.main_start is not None and row.song_id in songs
    ]
    lines = [
        "Start rules. The error is the rule minus the annotated takeover.",
        "A rule that does not apply on a song is missing, not a hit.",
        "",
    ]
    hits = {name: 0 for name in START_RULES}
    for row in rows:
        profile = songs[row.song_id]
        target = float(row.main_start or 0.0)
        lines.append(_title(profile))
        for name in START_RULES:
            found = main_start_time(profile, name, fallback=False)
            lines.append(f"  {_LABELS[name]}: {_offset(profile, target, found)}")
            if within_one_bar(profile, target, found):
                hits[name] += 1
        lines.append("")
    lines.append("Within one bar")
    best = max(hits, key=lambda name: (hits[name], -_rank(name)))
    for name in START_RULES:
        lines.append(f"  {_LABELS[name]}: {hits[name]} of {len(rows)}")
    lines.append(f"Best supported: {best}")
    lines.append(f"Configured default: {settings.main_start_rule}")
    return lines


def main() -> int:
    """Print the comparison."""
    text = "\n".join(comparison_lines())
    print(text)
    return 0


def _offset(profile: SongProfile, target: float, found: float | None) -> str:
    """Seconds and bars, with a sign."""
    if found is None:
        return "missing"
    delta = found - target
    bpm = profile.grid_bpm or profile.bpm or 120.0
    bars = delta * float(bpm) / 240.0
    return f"{delta:+.1f} s  {bars:+.2f} bars"


def _title(profile: SongProfile) -> str:
    """The file name."""
    return Path(profile.file_path).name


def _rank(name: str) -> int:
    """Prefer the stretch rule when two rules hit the same number of songs."""
    return START_RULES.index(name)


if __name__ == "__main__":
    sys.exit(main())
