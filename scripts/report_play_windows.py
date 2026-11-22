"""Print play-window alignment, breaks, proposals, and two skip cuts."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import soundfile

from aidj.analyzer.windows import (
    PlayWindow,
    WindowRule,
    clock,
    describe_time,
    detect_instrumental_breaks,
    find_play_window,
    fit_window_rule,
    format_delta,
    format_time_report,
    hypothesis_offsets,
    store_instrumental_breaks,
    takeover_reading,
    vocal_phrases,
)
from aidj.config import settings
from aidj.engine.offline_render import render_skip
from aidj.ingest.loader import load_audio
from aidj.schemas import SongProfile
from aidj.store.database import list_songs, save_profile
from aidj.store.play_windows import PlayWindowRow, list_windows

logger = logging.getLogger(__name__)

_NAMED = (
    "fortuner",
    "gori nache",
    "solid body",
    "hero honda",
    "udi udi",
    "52 gaj",
    "abhi",
    "tu cheez",
    "yoyo",
    "sadi gali",
    "kajra",
    "tamma",
)


def main(argv: list[str] | None = None) -> int:
    """Seed the listened windows, then write the report and the skip cuts."""
    del argv
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from annotate_windows import seed_hand_picked

    added = seed_hand_picked()
    logger.info("new seed rows: %s", added)
    songs = _refresh_breaks(list_songs())
    annotations = list_windows()
    training = [song for song in songs if not song.holdout]
    rule = fit_window_rule(training, annotations)
    lines = _report(songs, annotations, rule)
    lines.extend(_render_skips(songs, annotations))
    text = "\n".join(lines)
    destination = settings.data_dir / "output" / "play_windows_report.txt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"Report: {destination}")
    return 0


def _refresh_breaks(songs: list[SongProfile]) -> list[SongProfile]:
    """Store instrumental breaks on every song that has a vocal track."""
    refreshed: list[SongProfile] = []
    for profile in songs:
        updated = store_instrumental_breaks(profile)
        if updated.instrumental_breaks != profile.instrumental_breaks:
            save_profile(updated)
        refreshed.append(updated)
    return refreshed


def _report(
    songs: list[SongProfile],
    annotations: list[PlayWindowRow],
    rule: WindowRule,
) -> list[str]:
    """Alignment, hypotheses, breaks, and one proposal per usable song."""
    by_id = {song.song_id: song for song in songs}
    usable = [song for song in songs if _playable(song)]
    unusable = [song for song in songs if not song.has_usable_grid]
    lines = [
        f"Window rule from non-hold-out annotations: start={rule.start} end={rule.end}",
        "",
        "Annotated windows",
    ]
    lines.extend(_annotation_summary(annotations, by_id))
    lines.append("")
    lines.append("Alignment")
    for row in annotations:
        profile = by_id.get(row.song_id)
        if profile is None:
            continue
        lines.append(_title(profile))
        lines.append(
            "  reading: the annotated start is where the song takes over after the intro. "
            + _fits_intro(profile, row)
        )
        for name, time in _annotated_times(row):
            lines.append(format_time_report(describe_time(profile, name, time)))
        lines.extend(hypothesis_offsets(profile, row))
        lines.append("")
    lines.append("Instrumental breaks and vocal phrases")
    for profile in _ordered(songs):
        lines.extend(_break_lines(profile))
    lines.append("")
    lines.append("Proposed windows for songs with a usable grid")
    for profile in sorted(usable, key=lambda song: _title(song).lower()):
        proposal = find_play_window(profile, rule)
        lines.append(_proposal_line(profile, proposal))
        for row in annotations:
            if row.song_id != profile.song_id:
                continue
            lines.append(_comparison(profile, proposal, row))
    lines.append("")
    lines.append("Hold-out songs are not used to choose the rule. Closeness only:")
    held = [song for song in usable if song.holdout]
    if not any(song.song_id in {row.song_id for row in annotations} for song in held):
        lines.append("  no hold-out song has an annotation")
    lines.append("")
    lines.append("Songs without has_usable_grid")
    if not unusable:
        lines.append("  none")
    for profile in sorted(unusable, key=lambda song: _title(song).lower()):
        lines.append(f"  {_title(profile)}")
    return lines


def _annotation_summary(
    annotations: list[PlayWindowRow],
    by_id: dict[str, SongProfile],
) -> list[str]:
    """Window lengths and where the annotated start and end sit in the song."""
    lines: list[str] = []
    for row in annotations:
        profile = by_id.get(row.song_id)
        if profile is None or row.main_start is None or row.preferred_end is None:
            continue
        duration = profile.duration or 1.0
        preferred = row.preferred_end - row.main_start
        maximum = (row.max_end if row.max_end is not None else row.preferred_end) - row.main_start
        lines.append(
            f"  {_title(profile)} window {row.window_id}: "
            f"preferred {preferred:.0f}s ({clock(row.main_start)}–{clock(row.preferred_end)}), "
            f"max {maximum:.0f}s, "
            f"start {100 * row.main_start / duration:.1f}%, "
            f"end {100 * row.preferred_end / duration:.1f}%"
            + ("" if row.max_end is None else f", max end {100 * row.max_end / duration:.1f}%")
        )
    return lines


def _fits_intro(profile: SongProfile, row: PlayWindowRow) -> str:
    """Say whether the annotated start sits on the intro end or the first vocal."""
    return takeover_reading(profile, row.main_start)


def _annotated_times(row: PlayWindowRow) -> list[tuple[str, float]]:
    """Every stored time on this window, including each skip edge."""
    named = (
        ("entry_point", row.entry_point),
        ("main_start", row.main_start),
        ("preferred_end", row.preferred_end),
        ("max_end", row.max_end),
    )
    times = [(name, time) for name, time in named if time is not None]
    for index, (start, end) in enumerate(row.skips, start=1):
        times.append((f"skip_from {index}", start))
        times.append((f"skip_to {index}", end))
    return times


def _break_lines(profile: SongProfile) -> list[str]:
    """Detected breaks and vocal phrases for one song."""
    phrases = vocal_phrases(profile)
    breaks = profile.instrumental_breaks or detect_instrumental_breaks(profile)
    lines = [f"  {_title(profile)}"]
    if not profile.vocal_activity:
        lines.append("    vocal track: none, so no breaks or phrases")
        return lines
    if not breaks:
        lines.append("    instrumental breaks: none")
    for item in breaks:
        length = item.end - item.start
        lines.append(f"    break {clock(item.start)}–{clock(item.end)} ({length:.0f}s)")
    if not phrases:
        lines.append("    vocal phrases: none")
    for phrase in phrases:
        lines.append(f"    vocal {clock(phrase.start)}–{clock(phrase.end)}")
    return lines


def _proposal_line(profile: SongProfile, proposal: PlayWindow) -> str:
    """One proposed window with the section at each end."""
    start_section = _section(profile, proposal.main_start)
    end_section = _section(profile, proposal.preferred_end)
    max_section = _section(profile, proposal.max_end)
    skips = ", ".join(f"{clock(start)}–{clock(end)}" for start, end in proposal.skips) or "none"
    return (
        f"  {_title(profile)} "
        f"{proposal.entry_type} entry {clock(proposal.entry_point)} "
        f"main {clock(proposal.main_start)} [{start_section}] "
        f"preferred {clock(proposal.preferred_end)} [{end_section}] "
        f"max {clock(proposal.max_end)} [{max_section}] "
        f"exit {proposal.exit_type} skips {skips}"
    )


def _comparison(profile: SongProfile, proposal: PlayWindow, row: PlayWindowRow) -> str:
    """Start and end error against one annotation, in seconds and bars."""
    held = " hold-out" if profile.holdout else ""
    parts = [f"    compared with window {row.window_id}{held}"]
    if row.main_start is not None:
        parts.append(_delta(profile, "start", proposal.main_start, row.main_start))
    if row.preferred_end is not None:
        parts.append(_delta(profile, "end", proposal.preferred_end, row.preferred_end))
    return " ".join(parts)


def _delta(profile: SongProfile, name: str, proposed: float, annotated: float) -> str:
    """Error of one edge."""
    return format_delta(profile, name, proposed, annotated)


def _render_skips(songs: list[SongProfile], annotations: list[PlayWindowRow]) -> list[str]:
    """Write a 30-second context around the Fortuner and Gori Nache cuts."""
    lines = ["", "Skip cuts"]
    wanted = ("fortuner", "gori nache")
    for needle in wanted:
        profile = _match(songs, needle)
        rows = [
            row
            for row in annotations
            if profile is not None and row.song_id == profile.song_id
        ]
        if profile is None or not rows:
            lines.append(f"  {needle}: no annotated song")
            continue
        target = _skip_target(profile, rows[0])
        if target is None:
            lines.append(f"  {_title(profile)}: no break to skip")
            continue
        path = settings.cache_dir / f"{profile.file_hash}.wav"
        if not path.is_file():
            lines.append(f"  {_title(profile)}: cached audio is missing")
            continue
        audio, sr = load_audio(path, sr=settings.sample_rate, mono=False)
        rendered = render_skip(profile, audio, target[0], target[1], int(sr))
        destination = settings.data_dir / "output" / f"skip-{_safe_slug(profile)}-context.wav"
        payload = np.asarray(rendered.audio.T, dtype=np.float32)
        soundfile.write(destination, payload, int(sr))
        lines.append(
            f"  {_title(profile)}: cut {clock(rendered.cut_from)} to {clock(rendered.cut_to)}, "
            f"{rendered.bars_skipped} bars, fade {rendered.fade_seconds:.2f}s, "
            f"context {rendered.pre_seconds:.1f}s before and {rendered.post_seconds:.1f}s after"
        )
        lines.append(f"    {destination}")
    return lines


def _skip_target(profile: SongProfile, row: PlayWindowRow) -> tuple[float, float] | None:
    """Use an annotated skip, or the break that starts at the annotated ending."""
    if row.skips:
        return row.skips[0]
    if row.preferred_end is None:
        return None
    later = [item for item in profile.instrumental_breaks if item.start >= row.preferred_end - 5.0]
    if later:
        chosen = min(later, key=lambda item: abs(item.start - row.preferred_end))
        return chosen.start, chosen.end
    for phrase in vocal_phrases(profile):
        if phrase.start >= row.preferred_end + 4.0:
            return row.preferred_end, phrase.start
    return None


def _ordered(songs: list[SongProfile]) -> list[SongProfile]:
    """Named listening songs first, then every other song that has a vocal track."""
    named = [song for needle in _NAMED if (song := _match(songs, needle)) is not None]
    seen = {song.song_id for song in named}
    rest = [
        song
        for song in sorted(songs, key=lambda item: _title(item).lower())
        if song.song_id not in seen and song.vocal_activity
    ]
    return named + rest


def _match(songs: list[SongProfile], needle: str) -> SongProfile | None:
    """The song whose file name contains ``needle``."""
    matches = [song for song in songs if needle in Path(song.file_path).name.lower()]
    if len(matches) == 1:
        return matches[0]
    voiced = [song for song in matches if song.vocal_activity]
    if len(voiced) == 1:
        return voiced[0]
    return None


def _section(profile: SongProfile, time: float) -> str:
    """Section label at ``time``."""
    for section in profile.sections:
        if section.start - 1e-6 <= time <= section.end + 1e-6:
            return section.label
    return "none"


def _playable(profile: SongProfile) -> bool:
    """True for a usable grid, and for every named listening song."""
    if profile.has_usable_grid:
        return True
    name = Path(profile.file_path).name.lower()
    return any(needle in name for needle in _NAMED)


def _title(profile: SongProfile) -> str:
    """File name without the extension."""
    return Path(profile.file_path).stem


def _safe_slug(profile: SongProfile) -> str:
    """File-name piece made from the song title."""
    title = _title(profile)
    text = "".join(character.lower() if character.isalnum() else "-" for character in title)
    while "--" in text:
        text = text.replace("--", "-")
    return text.strip("-")[:40]


if __name__ == "__main__":
    sys.exit(main())
