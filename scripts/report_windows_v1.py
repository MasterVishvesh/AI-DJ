"""Write window 1 and window 2 for every usable song, and the annotation errors.

Hold-out songs are reported. They are not used to change the rules.
"""

from __future__ import annotations

import csv
import logging
import random
from pathlib import Path

from aidj.analyzer.dataset import beatmatch_regions, has_usable_grid, reliable_share
from aidj.analyzer.window_options import window_options
from aidj.analyzer.windows import stem_drop_times, vocal_phrases, within_one_bar
from aidj.schemas import SongProfile
from aidj.store.database import list_songs, save_profile

logger = logging.getLogger(__name__)


def main() -> None:
    """Recompute the usable-grid flag, print the tables, and save the CSV."""
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    songs = list_songs()
    changed: list[str] = []
    for song in songs:
        old = _old_flag(song)
        new = has_usable_grid(song)
        if old != new:
            changed.append(f"{Path(song.file_path).name}: {old} -> {new}")
        if song.has_usable_grid != new:
            save_profile(song.model_copy(update={"has_usable_grid": new}))
    print("flag changes from the 7E rule")
    for line in changed or ["none"]:
        print(line)
    print()
    _print_annotations(songs)
    print()
    _print_null(songs)
    rows = _rows(songs)
    path = Path("data/output/windows_v1.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["song"])
        writer.writeheader()
        writer.writerows(rows)
    print()
    print(f"wrote {path} ({len(rows)} songs)")
    print("annotated songs")
    for song in songs:
        if _annotated(song) is None:
            continue
        print(Path(song.file_path).name, _format_windows(song))


def _old_flag(song: SongProfile) -> bool:
    """The 7E rule: a 0.6 share, or two stretches of 16 bars."""
    if reliable_share(song) + 1e-9 >= 0.6:
        return True
    return len(beatmatch_regions(song)) >= 2


def _print_annotations(songs: list[SongProfile]) -> None:
    """Start and end error for the four annotated songs."""
    print("annotation error  window  start_s  start_bars  end_s  end_bars  within_1  within_2")
    start_hits = end_hits = start_two = end_two = 0
    counted = 0
    for song in songs:
        marks = _annotated(song)
        if marks is None:
            continue
        start_at, end_at = marks
        windows = window_options(song)
        counted += 1
        for window in windows[:2]:
            end = _closest(window.end_candidates, end_at)
            start_bars = _bars(song, window.start - start_at, start_at)
            end_bars = _bars(song, end - end_at, end_at)
            within_start = abs(start_bars) <= 1
            within_end = abs(end_bars) <= 1
            if window.entry_type == "intro":
                start_hits += int(within_start)
                end_hits += int(within_end)
                start_two += int(abs(start_bars) <= 2)
                end_two += int(abs(end_bars) <= 2)
            print(
                f"{Path(song.file_path).name[:28]:28} {window.entry_type:5} "
                f"{window.start - start_at:+7.2f} {start_bars:+7.2f} "
                f"{end - end_at:+7.2f} {end_bars:+7.2f}"
            )
    print(
        f"window 1 within 1 bar: starts {start_hits}/{counted} ends {end_hits}/{counted}; "
        f"within 2 bars: starts {start_two}/{counted} ends {end_two}/{counted}"
    )


def _print_null(songs: list[SongProfile]) -> None:
    """How often a random time lands within one bar of a drop or a vocal end."""
    rng = random.Random(7)
    drop_hits = vocal_hits = draws = 0
    for song in songs:
        if song.duration <= 1:
            continue
        drops = stem_drop_times(song)
        ends = [phrase.end for phrase in vocal_phrases(song)]
        for _ in range(40):
            moment = rng.uniform(0.0, song.duration)
            draws += 1
            drop_hits += int(any(within_one_bar(song, moment, drop) for drop in drops))
            vocal_hits += int(any(within_one_bar(song, moment, end) for end in ends))
    if draws == 0:
        print("null test: no songs")
        return
    print(
        f"null test: a random time is within one bar of a drum+bass drop "
        f"{drop_hits / draws:.1%} of the time, and of a vocal-phrase end "
        f"{vocal_hits / draws:.1%} of the time ({draws} draws)"
    )


def _rows(songs: list[SongProfile]) -> list[dict[str, str]]:
    """One CSV row per usable song."""
    rows: list[dict[str, str]] = []
    for song in songs:
        if not has_usable_grid(song):
            continue
        windows = window_options(song)
        intro = next((item for item in windows if item.entry_type == "intro"), None)
        hook = next((item for item in windows if item.entry_type == "hook"), None)
        rows.append(
            {
                "song": Path(song.file_path).name,
                "holdout": str(song.holdout),
                "window1_start": _clock(intro.start) if intro else "",
                "window1_ends": _ends(song, intro),
                "window2_start": _clock(hook.start) if hook else "",
                "window2_ends": _ends(song, hook),
                "evidence": intro.evidence if intro else "",
            }
        )
    return rows


def _ends(song: SongProfile, window) -> str:
    """End candidates as mm:ss and bars from the start."""
    if window is None:
        return ""
    parts = []
    for end in window.end_candidates[:4]:
        bars = _bars(song, end - window.start, window.start)
        parts.append(f"{_clock(end)} ({bars:.0f} bars)")
    return "; ".join(parts)


def _format_windows(song: SongProfile) -> str:
    """A short line for the four annotated songs."""
    parts = [
        f"{item.entry_type} {_clock(item.start)}->{_ends(song, item)}"
        for item in window_options(song)
    ]
    return " | ".join(parts)


def _closest(candidates: list[float], target: float) -> float:
    """The end candidate nearest the annotated time."""
    if not candidates:
        return target
    return min(candidates, key=lambda end: abs(end - target))


def _annotated(song: SongProfile) -> tuple[float, float] | None:
    """The four listening copies. A later file with a similar title is not a seed."""
    name = Path(song.file_path).name.casefold()
    if name.startswith("song2") and "fortuner" in name:
        return 11.0, 70.0
    if name.startswith("song3") and "hero" in name:
        return 18.0, 100.0
    if name.startswith("song5") and "solid" in name:
        return 12.0, 83.0
    if name.startswith("song7") and "gori" in name:
        return 10.0, 84.0
    return None


def _bars(song: SongProfile, delta: float, at: float) -> float:
    """``delta`` seconds as bars at the local tempo."""
    bpm = song.grid_bpm or song.bpm or 120.0
    for region in song.grid_reliable_regions:
        if region.local_bpm and region.start <= at <= region.end:
            bpm = region.local_bpm
            break
    return delta * float(bpm) / 240.0


def _clock(seconds: float) -> str:
    """Seconds as mm:ss."""
    whole = max(0, int(round(seconds)))
    return f"{whole // 60:02d}:{whole % 60:02d}"


if __name__ == "__main__":
    main()
