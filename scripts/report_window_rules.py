"""Re-test window cues, the usable-grid flag, and three songs that have no sections.

No mixes are rendered.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

from aidj.analyzer.beat_tracker import analyze_beats
from aidj.analyzer.dataset import beatmatch_regions, has_usable_grid, reliable_share
from aidj.analyzer.embeddings import time_embedding
from aidj.analyzer.stems import VOCAL_HOP_SECONDS, lower_process_priority
from aidj.analyzer.structure import analyze_structure
from aidj.analyzer.windows import (
    WindowRule,
    bars_after,
    clock,
    find_play_window,
    first_energy_rise,
    first_reliable_start,
    first_vocal_onset,
    format_cue_offset,
    groove_onset_time,
    last_vocal_offset_before,
    lead_gap_near,
    lead_vocal_phrases,
    nearest_break_start,
    nearest_eight_bar,
    nearest_energy_drop,
    nearest_section_boundary,
    nearest_stem_drop,
    nearest_vocal_gap,
    vocal_phrases,
    within_one_bar,
)
from aidj.config import settings
from aidj.ingest.loader import load_audio
from aidj.schemas import SongProfile
from aidj.store.database import list_songs, save_profile
from aidj.store.play_windows import PlayWindowRow, list_windows

_NINE = (
    "byah di anpadh",
    "chikni chameli",
    "garmi",
    "haldi lagegi",
    "le le maza",
    "cappuccino",
    "naacho naacho",
    "kukkad",
    "gori nagori",
)
_SECTIONLESS = ("song1 yoyo", "song3 kajra", "song5 tamma")
_STARTS = (
    ("(a) groove onset", "groove"),
    ("(b) first vocal onset", "first_vocal_any"),
    ("(c) last vocal offset before main_start", "last_offset"),
    ("(d) first reliable grid", "reliable_start"),
    ("(e) nearest 8-bar boundary", "eight_bar"),
    ("(f) first energy rise", "energy_rise"),
)
_ENDS = (
    ("(a) main_start + 32 bars", "bars32"),
    ("(a) main_start + 36 bars", "bars36"),
    ("(a) main_start + 40 bars", "bars40"),
    ("(a) main_start + 48 bars", "bars48"),
    ("(b) nearest section boundary", "section"),
    ("(c) nearest drum or bass drop", "stem_drop"),
    ("(d) nearest instrumental break", "break"),
    ("(e) nearest vocal gap", "vocal_gap"),
    ("(f) nearest energy drop", "energy_drop"),
)


def main(argv: list[str] | None = None) -> int:
    """Write the cue table, update the grid flag, and propose windows in bars."""
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    lower_process_priority()
    songs = list_songs()
    by_id = {song.song_id: song for song in songs}
    annotations = [
        row for row in list_windows() if row.source == "seed" and row.main_start is not None
    ]
    print("stage: cues", file=sys.stderr, flush=True)
    lines = _cue_report(annotations, by_id)
    print("stage: lead and grid", file=sys.stderr, flush=True)
    lines.extend(_lead_report(songs))
    lines.extend(_grid_report(songs))
    songs = list_songs()
    destination = settings.data_dir / "output" / "window_rules_7e.txt"
    if "--cues" in (argv or sys.argv[1:]):
        lines.extend(_kept_sections(destination))
    else:
        print("stage: structure", file=sys.stderr, flush=True)
        lines.extend(_structure_report(songs))
        print("stage: embedding", file=sys.stderr, flush=True)
        lines.extend(_slow_song_report(songs))
    songs = list_songs()
    lines.extend(_proposals(songs, annotations))
    text = "\n".join(lines)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"Report: {destination}")
    return 0


def _cue_report(
    annotations: list[PlayWindowRow], by_id: dict[str, SongProfile]
) -> list[str]:
    """Offsets for every start and end cue, then the cues that agree."""
    lines = ["Start cues. Offset is the cue minus the annotated time.", ""]
    pairs: list[tuple[SongProfile, PlayWindowRow]] = []
    for row in annotations:
        profile = by_id.get(row.song_id)
        if profile is None or row.main_start is None:
            continue
        pairs.append((profile, row))
        lines.append(_title(profile))
        for label, name in _STARTS:
            found = _start_value(name, profile, row.main_start)
            lines.append(format_cue_offset(profile, label, row.main_start, found))
        lines.append("")
    lines.append("End cues")
    lines.append(_end_table(pairs))
    lines.extend(_supported(pairs))
    return lines


def _end_table(pairs: list[tuple[SongProfile, PlayWindowRow]]) -> str:
    """One block per end cue, with seconds and bars for each song."""
    rows = ["End cue table. A missing max line means the annotation has no max end."]
    for label, name in _ENDS:
        rows.append(label)
        for profile, row in pairs:
            if row.main_start is None or row.preferred_end is None:
                continue
            rows.append("  " + _title(profile))
            preferred = _end_offset(profile, row.main_start, row.preferred_end, name)
            rows.append("    preferred " + preferred)
            if row.max_end is not None:
                maximum = _end_offset(profile, row.main_start, row.max_end, name)
                rows.append("    max " + maximum)
    return "\n".join(rows)


def _end_offset(profile: SongProfile, start: float, target: float, name: str) -> str:
    """One end offset, including whether it is inside one bar."""
    found = _end_value(name, profile, start, target)
    text = format_cue_offset(profile, "offset", target, found).split(": ", 1)[-1]
    mark = " within 1 bar" if within_one_bar(profile, target, found) else ""
    return text + mark


def _supported(pairs: list[tuple[SongProfile, PlayWindowRow]]) -> list[str]:
    """Cues within one bar on at least three of the four songs."""
    lines = ["", "Cues within one bar for at least three of the four songs"]
    start_hits = _count_starts(pairs)
    end_hits = _count_ends(pairs)
    shown = False
    for hits, label in start_hits:
        if hits >= 3:
            lines.append(f"  start {label}: {hits} of {len(pairs)}")
            shown = True
    for hits, label in end_hits:
        if hits >= 3:
            lines.append(f"  preferred_end {label}: {hits} of {len(pairs)}")
            shown = True
    if not shown:
        lines.append("  none")
    closest_start = ", ".join(f"{label} ({hits})" for hits, label in start_hits[:3])
    closest_end = ", ".join(f"{label} ({hits})" for hits, label in end_hits[:4])
    lines.append("Closest start cues: " + closest_start)
    lines.append("Closest end cues: " + closest_end)
    return lines


def _count_starts(pairs: list[tuple[SongProfile, PlayWindowRow]]) -> list[tuple[int, str]]:
    """How many songs put each start cue inside one bar."""
    counted: list[tuple[int, str]] = []
    for label, name in _STARTS:
        hits = 0
        for profile, row in pairs:
            if row.main_start is None:
                continue
            found = _start_value(name, profile, row.main_start)
            if within_one_bar(profile, row.main_start, found):
                hits += 1
        counted.append((hits, label))
    return sorted(counted, reverse=True)


def _count_ends(pairs: list[tuple[SongProfile, PlayWindowRow]]) -> list[tuple[int, str]]:
    """How many songs put each end cue inside one bar of preferred_end."""
    counted: list[tuple[int, str]] = []
    for label, name in _ENDS:
        hits = 0
        for profile, row in pairs:
            if row.main_start is None or row.preferred_end is None:
                continue
            found = _end_value(name, profile, row.main_start, row.preferred_end)
            if within_one_bar(profile, row.preferred_end, found):
                hits += 1
        counted.append((hits, label))
    return sorted(counted, reverse=True)


def _lead_report(songs: list[SongProfile]) -> list[str]:
    """Fortuner's vocal curve, and whether lead mode opens a gap near 1:10."""
    profile = _match(songs, "song2 fortuner")
    lines = ["", "Fortuner vocal activity. Absolute threshold 0.2, hop 0.5 s."]
    if profile is None:
        return lines + ["  Fortuner was not found"]
    for index, level in enumerate(profile.vocal_activity):
        if index % 2:
            continue
        lines.append(f"  {clock(index * VOCAL_HOP_SECONDS)}  {level:.3f}")
    lines.append("Lead-vocal phrases")
    phrases = lead_vocal_phrases(profile)
    if not phrases:
        lines.append("  none")
    for phrase in phrases:
        lines.append(f"  {clock(phrase.start)}–{clock(phrase.end)}")
    lines.append("Absolute vocal phrases")
    for phrase in vocal_phrases(profile):
        lines.append(f"  {clock(phrase.start)}–{clock(phrase.end)}")
    found = lead_gap_near(profile, 70.0)
    lines.append(f"Lead mode gap near 1:10: {'yes' if found else 'no'}")
    return lines


def _grid_report(songs: list[SongProfile]) -> list[str]:
    """Store the new usable-grid flag and print the nine songs before and after."""
    lines = [
        "",
        "Usable grid. Before is the stored flag. After uses share >= 0.6",
        "or two reliable stretches of 16 bars.",
    ]
    for profile in songs:
        before = profile.has_usable_grid
        regions = beatmatch_regions(profile)
        after = has_usable_grid(profile)
        changed = before != after or profile.beatmatch_regions != regions
        if changed:
            updated = profile.model_copy(
                update={"has_usable_grid": after, "beatmatch_regions": regions}
            )
            save_profile(updated)
        if not any(needle in _title(profile).lower() for needle in _NINE):
            continue
        lines.append(
            f"  {_title(profile)}: {before} -> {after}, "
            f"share {reliable_share(profile):.3f}, long stretches {len(regions)}"
        )
    return lines


def _structure_report(songs: list[SongProfile]) -> list[str]:
    """Run structure on the three songs that have no section map."""
    lines = ["", "Structure re-run"]
    for needle in _SECTIONLESS:
        profile = _match(songs, needle)
        if profile is None:
            lines.append(f"  {needle}: not found")
            continue
        lines.extend(_rebuild_structure(profile))
    return lines


def _rebuild_structure(profile: SongProfile) -> list[str]:
    """Fill beats when they are missing, then sections. Times are printed."""
    audio, sample_rate = _load(profile)
    lines = [f"  {_title(profile)}"]
    current = profile
    if len(current.downbeat_times) < 2:
        started = time.perf_counter()
        current = analyze_beats(audio, sample_rate, current)
        elapsed = time.perf_counter() - started
        lines.append(f"    beats {elapsed:.1f}s, downbeats {len(current.downbeat_times)}")
        times = {**current.stage_times, "beats": elapsed}
        current = current.model_copy(update={"stage_times": times})
        save_profile(current)
    started = time.perf_counter()
    current = analyze_structure(audio, sample_rate, current)
    elapsed = time.perf_counter() - started
    times = {**current.stage_times, "structure": elapsed}
    current = current.model_copy(update={"stage_times": times})
    save_profile(current)
    lines.append(f"    structure {elapsed:.1f}s, sections {len(current.sections)}")
    return lines


def _slow_song_report(songs: list[SongProfile]) -> list[str]:
    """Re-time the song whose embedding step stored about 511 seconds."""
    profile = _match(songs, "dhai litre")
    lines = ["", "Dhai Litre Dudh Gelya timing"]
    if profile is None:
        return lines + ["  not found"]
    stored = ", ".join(
        f"{name} {seconds:.1f}s" for name, seconds in sorted(profile.stage_times.items())
    )
    lines.append(f"  stored: {stored or 'none'}")
    audio, sample_rate = _load(profile)
    started = time.perf_counter()
    fresh = time_embedding(audio, sample_rate)
    lines.append(f"  re-run total {time.perf_counter() - started:.1f}s")
    for name, seconds in fresh.items():
        lines.append(f"    {name} {seconds:.1f}s")
    return lines


def _proposals(songs: list[SongProfile], annotations: list[PlayWindowRow]) -> list[str]:
    """Windows of about 32 to 40 bars, with a maximum near 52."""
    by_id = {song.song_id: song for song in songs}
    pairs = [
        (by_id[row.song_id], row)
        for row in annotations
        if row.song_id in by_id and row.main_start is not None
    ]
    table_name, table_hits = _best_start(pairs)
    bars, bar_hits = _best_bars(pairs)
    start_name = "reliable_start" if table_name == "last_offset" else table_name
    rule = WindowRule(start=start_name, end="bars", preferred_bars=bars, max_bars=52)
    lines = [
        "",
        f"Best table start: {table_name} ({table_hits} of 4 within one bar).",
        f"Proposal rule: start={start_name}, preferred {bars} bars "
        f"({bar_hits} of 4 within one bar), max 52 bars.",
    ]
    if table_name == "last_offset":
        lines.append(
            "The vocal-offset cue is measured from the annotated time. "
            "Proposals use the first reliable grid, the strongest start that stands on its own."
        )
    lines.append("Proposals")
    usable = [song for song in songs if has_usable_grid(song)]
    for profile in sorted(usable, key=lambda song: _title(song).lower()):
        window = find_play_window(profile, rule)
        lines.append(
            f"  {_title(profile)} main {_mmss(window.main_start)} "
            f"preferred {_mmss(window.preferred_end)} max {_mmss(window.max_end)}"
        )
    return lines


def _best_start(pairs: list[tuple[SongProfile, PlayWindowRow]]) -> tuple[str, int]:
    """The start cue within one bar on the most songs. Ties keep the first."""
    best_name = "groove"
    best_hits = -1
    for _label, name in _STARTS:
        hits = 0
        for profile, row in pairs:
            if row.main_start is None:
                continue
            found = _start_value(name, profile, row.main_start)
            if within_one_bar(profile, row.main_start, found):
                hits += 1
        if hits > best_hits:
            best_name, best_hits = name, hits
    return best_name, best_hits


def _best_bars(pairs: list[tuple[SongProfile, PlayWindowRow]]) -> tuple[int, int]:
    """The bar length from 32 to 40 that lands closest to the annotated ends."""
    best_bars = 36
    best_hits = -1
    best_error = 1e9
    for bars in (32, 36, 40):
        hits = 0
        errors: list[float] = []
        for profile, row in pairs:
            if row.main_start is None or row.preferred_end is None:
                continue
            cue = bars_after(profile, row.main_start, bars)
            errors.append(abs(cue - row.preferred_end))
            if within_one_bar(profile, row.preferred_end, cue):
                hits += 1
        error = sorted(errors)[len(errors) // 2] if errors else 1e9
        if hits > best_hits or (hits == best_hits and error < best_error):
            best_bars, best_hits, best_error = bars, hits, error
    return best_bars, best_hits


def _start_value(name: str, profile: SongProfile, start: float) -> float | None:
    """The measured time for one start hypothesis."""
    if name == "groove":
        return groove_onset_time(profile)
    if name == "first_vocal_any":
        return first_vocal_onset(profile)
    if name == "last_offset":
        return last_vocal_offset_before(profile, start)
    if name == "reliable_start":
        return first_reliable_start(profile)
    if name == "eight_bar":
        return nearest_eight_bar(profile, start)
    return first_energy_rise(profile)


def _end_value(name: str, profile: SongProfile, start: float, target: float) -> float | None:
    """The measured time for one end hypothesis."""
    lengths = {"bars32": 32, "bars36": 36, "bars40": 40, "bars48": 48}
    if name in lengths:
        return bars_after(profile, start, lengths[name])
    if name == "section":
        return nearest_section_boundary(profile, target)
    if name == "stem_drop":
        return nearest_stem_drop(profile, target)
    if name == "break":
        return nearest_break_start(profile, target)
    if name == "vocal_gap":
        return nearest_vocal_gap(profile, target)
    return nearest_energy_drop(profile, target)


def _kept_sections(destination: Path) -> list[str]:
    """Keep the structure and timing sections from the previous report."""
    if not destination.is_file():
        return ["", "Structure re-run", "  previous report was missing"]
    text = destination.read_text(encoding="utf-8")
    start = text.find("Structure re-run")
    end = text.find("\nProposal rule")
    if start < 0 or end < 0:
        return ["", "Structure re-run", "  previous sections were not found"]
    return ["", text[start:end].rstrip()]


def _load(profile: SongProfile):
    """Cached audio when it exists, otherwise the original file."""
    cached = settings.cache_dir / f"{profile.file_hash}.wav"
    path = cached if cached.is_file() else Path(profile.file_path)
    return load_audio(path, sr=settings.sample_rate, mono=False)


def _match(songs: list[SongProfile], needle: str) -> SongProfile | None:
    """The one song whose file name contains ``needle``."""
    matches = [song for song in songs if needle in Path(song.file_path).name.lower()]
    if len(matches) == 1:
        return matches[0]
    voiced = [song for song in matches if song.vocal_activity]
    if len(voiced) == 1:
        return voiced[0]
    return None


def _title(profile: SongProfile) -> str:
    """File name without the extension."""
    return Path(profile.file_path).stem


def _mmss(seconds: float) -> str:
    """Format seconds as mm:ss."""
    whole = max(0, int(round(seconds)))
    return f"{whole // 60:02d}:{whole % 60:02d}"


if __name__ == "__main__":
    sys.exit(main())
