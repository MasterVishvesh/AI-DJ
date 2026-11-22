"""Print one analysis row per song and save data/output/analysis_report.csv."""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

from aidj.analyzer.beat_grid import format_faults, refine_beat_grid
from aidj.analyzer.local_tempo import (
    Direction,
    build_local_tempo_map,
    max_overlap_bars,
    reliable_regions,
)
from aidj.analyzer.structure import choose_play_window
from aidj.config import settings
from aidj.ingest.loader import compute_file_hash
from aidj.pipeline import FAST_TIER_STAGES, measure_fast_tier
from aidj.schemas import CuePoint, SongProfile
from aidj.store.database import get_profile_by_hash, save_profile

_AUDIO_SUFFIXES = {".mp3", ".wav", ".flac", ".m4a", ".ogg"}
_COLUMNS = (
    "title",
    "duration_seconds",
    "bpm",
    "tempo_1",
    "tempo_1_confidence",
    "tempo_2",
    "tempo_2_confidence",
    "tempo_3",
    "tempo_3_confidence",
    "beat_count",
    "key",
    "camelot_code",
    "key_confidence",
    "ingest_seconds",
    "beats_seconds",
    "key_seconds",
    "energy_seconds",
    "structure_seconds",
    "embedding_seconds",
    "stems_seconds",
    "first_beat_time",
    "last_beat_time",
    "median_interval",
    "mean_interval",
    "interval_std",
    "outlier_interval_fraction",
    "longest_gap",
    "expected_beat_count",
    "grid_bpm",
    "grid_offset",
    "grid_residual_ms",
    "tempo_stable",
    "whole_song_stable",
    "stable_failed",
    "tempo_map",
    "reliable_regions",
    "mix_in",
    "mix_in_overlap_bars",
    "mix_in_beatmatch",
    "mix_out",
    "mix_out_overlap_bars",
    "mix_out_beatmatch",
    "played_fraction",
)


def songs_in(folder: Path) -> list[Path]:
    """Return source audio files directly inside ``folder``."""
    songs: list[Path] = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in _AUDIO_SUFFIXES:
            continue
        generated = (".beat-check", ".grid-check", ".grid-extrapolated", ".instrumental")
        if path.stem.endswith(generated):
            continue
        songs.append(path)
    return songs


def report_row(profile: SongProfile) -> dict[str, str]:
    """Build one CSV row from a stored profile."""
    candidates = list(profile.tempo_candidates[:3])
    while len(candidates) < 3:
        candidates.append(None)
    times = profile.stage_times
    fit = refine_beat_grid(profile.beat_times, profile.duration)
    diagnostics = fit.diagnostics
    entry, exit_point = choose_play_window(profile, settings.min_played_fraction)
    mix_in = [entry]
    mix_out = [exit_point]
    values: dict[str, object] = {
        "title": Path(profile.file_path).name,
        "duration_seconds": _number(profile.duration, 2),
        "bpm": "" if profile.bpm is None else f"{profile.bpm:.2f}",
        "beat_count": len(profile.beat_times),
        "key": profile.key or "",
        "camelot_code": profile.camelot_code or "",
        "key_confidence": _number(profile.key_confidence, 2),
        "stems_seconds": _number(times.get("stems"), 2),
        "first_beat_time": _blank(diagnostics, "first_beat_time", 3),
        "last_beat_time": _blank(diagnostics, "last_beat_time", 3),
        "median_interval": _blank(diagnostics, "median_interval", 4),
        "mean_interval": _blank(diagnostics, "mean_interval", 4),
        "interval_std": _blank(diagnostics, "interval_std", 4),
        "outlier_interval_fraction": _blank(diagnostics, "outlier_fraction", 3),
        "longest_gap": _blank(diagnostics, "longest_gap", 3),
        "expected_beat_count": "" if diagnostics is None else str(diagnostics.expected_beat_count),
        "grid_bpm": _number(fit.grid_bpm, 3),
        "grid_offset": _number(fit.grid_offset, 3),
        "grid_residual_ms": _number(fit.grid_residual_ms, 2),
        "tempo_stable": "" if fit.diagnostics is None else str(fit.tempo_stable).lower(),
        "whole_song_stable": "" if fit.diagnostics is None else str(fit.tempo_stable).lower(),
        "stable_failed": "; ".join(fit.failed_criteria),
        "tempo_map": _tempo_text(profile),
        "reliable_regions": _region_text(profile),
        "mix_in": _cue_text(mix_in),
        "mix_in_overlap_bars": _bars_text(profile, mix_in, "in"),
        "mix_in_beatmatch": _beatmatch_text(mix_in),
        "mix_out": _cue_text(mix_out),
        "mix_out_overlap_bars": _bars_text(profile, mix_out, "out"),
        "mix_out_beatmatch": _beatmatch_text(mix_out),
        "played_fraction": _played_text(profile, entry, exit_point),
    }
    for index, candidate in enumerate(candidates, start=1):
        if candidate is None:
            values[f"tempo_{index}"] = ""
            values[f"tempo_{index}_confidence"] = ""
        else:
            values[f"tempo_{index}"] = f"{candidate.bpm:.2f}"
            values[f"tempo_{index}_confidence"] = f"{candidate.confidence:.2f}"
    for name in FAST_TIER_STAGES:
        values[f"{name}_seconds"] = _number(times.get(name), 2)
    return {column: str(values[column]) for column in _COLUMNS}


def write_report(rows: list[dict[str, str]], destination: Path) -> None:
    """Write ``rows`` as a CSV file, creating the parent folder when needed."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    """Report every analyzed song in a folder. Missing fast-tier times are measured."""
    parser = argparse.ArgumentParser(description="Write an analysis table for one folder.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--no-measure", action="store_true", help="Do not time missing stages.")
    args = parser.parse_args(argv)
    folder = args.folder.expanduser().resolve()
    rows: list[dict[str, str]] = []
    for source in songs_in(folder):
        profile = get_profile_by_hash(compute_file_hash(source))
        if profile is None:
            print(f"{source.name}\tnot analyzed")
            continue
        if not args.no_measure and not _fast_times_ready(profile):
            print(f"Timing fast tier for {source.name}", flush=True)
            measured = measure_fast_tier(source)
            merged = {**profile.stage_times, **measured}
            profile = profile.model_copy(update={"stage_times": merged})
        fit = refine_beat_grid(profile.beat_times, profile.duration)
        segments = build_local_tempo_map(profile.beat_times)
        profile = profile.model_copy(
            update={
                "grid_bpm": fit.grid_bpm,
                "grid_offset": fit.grid_offset,
                "grid_residual_ms": fit.grid_residual_ms,
                "tempo_stable": fit.tempo_stable,
                "whole_song_stable": fit.tempo_stable,
                "local_tempo_map": segments,
                "grid_reliable_regions": reliable_regions(profile.beat_times, segments),
                "phrase_tempos": fit.phrases,
            }
        )
        save_profile(profile)
        print(_summary(source.name, profile), flush=True)
        if "52 GAJ" in source.name or "Gori Nache" in source.name:
            print("\n".join(format_faults(source.name, fit)), flush=True)
        row = report_row(profile)
        rows.append(row)
        print("\t".join(row[column] for column in _COLUMNS), flush=True)
    destination = settings.data_dir / "output" / "analysis_report.csv"
    write_report(rows, destination)
    print(f"Wrote {destination}")
    return 0 if rows else 1


def _summary(name: str, profile: SongProfile) -> str:
    """Tempo map, reliable stretches, and the chosen mix points for one song."""
    entry, exit_point = choose_play_window(profile, settings.min_played_fraction)
    mix_in = [entry]
    mix_out = [exit_point]
    lines = [name]
    if not profile.local_tempo_map:
        lines.append("  tempo map: none")
    for segment in profile.local_tempo_map:
        lines.append(
            f"  tempo {segment.start:.1f}-{segment.end:.1f}s  "
            f"{segment.local_bpm:.3f} BPM  residual {segment.local_residual_ms:.1f} ms"
        )
    if not profile.grid_reliable_regions:
        lines.append("  reliable: none")
    for region in profile.grid_reliable_regions:
        bpm = "" if region.local_bpm is None else f"  {region.local_bpm:.3f} BPM"
        lines.append(f"  reliable {region.start:.1f}-{region.end:.1f}s{bpm}")
    lines.append(f"  mix-in: {_cue_line(profile, mix_in, 'in')}")
    lines.append(f"  mix-out: {_cue_line(profile, mix_out, 'out')}")
    lines.append(f"  played: {_played_text(profile, entry, exit_point)}")
    return "\n".join(lines)


def _cue_line(profile: SongProfile, points: list[CuePoint], direction: Direction) -> str:
    """One mix point with its overlap, or none."""
    if not points:
        return "none"
    point = points[0]
    bars = max_overlap_bars(profile, point.time, direction)
    match = "beatmatch" if point.beatmatch_ok else "no beatmatch"
    return f"{point.time:.1f}s  {bars:.1f} bars  {match}"


def _tempo_text(profile: SongProfile) -> str:
    """CSV cell for the merged tempo segments."""
    return "; ".join(
        f"{segment.start:.1f}-{segment.end:.1f}@{segment.local_bpm:.3f}"
        for segment in profile.local_tempo_map
    )


def _region_text(profile: SongProfile) -> str:
    """CSV cell for reliable segments and their tempo."""
    parts: list[str] = []
    for region in profile.grid_reliable_regions:
        bpm = "" if region.local_bpm is None else f"@{region.local_bpm:.3f}"
        parts.append(f"{region.start:.1f}-{region.end:.1f}{bpm}")
    return "; ".join(parts)


def _cue_text(points: list[CuePoint]) -> str:
    """CSV cell for the first cue time."""
    if not points:
        return ""
    return f"{points[0].time:.2f}"


def _bars_text(profile: SongProfile, points: list[CuePoint], direction: Direction) -> str:
    """CSV cell for the overlap at the first cue."""
    if not points:
        return ""
    bars = max_overlap_bars(profile, points[0].time, direction)
    return f"{bars:.1f}"


def _beatmatch_text(points: list[CuePoint]) -> str:
    """CSV cell for whether the first cue can be beatmatched."""
    if not points:
        return ""
    return "true" if points[0].beatmatch_ok else "false"


def _played_text(profile: SongProfile, entry: CuePoint, exit_point: CuePoint) -> str:
    """Fraction of the song heard in a chain: exit minus entrance, over the length."""
    if profile.duration <= 0:
        return ""
    return f"{(exit_point.time - entry.time) / profile.duration:.2f}"


def _fast_times_ready(profile: SongProfile) -> bool:
    """True when every fast-tier stage already has a stored time."""
    return all(name in profile.stage_times for name in FAST_TIER_STAGES)


def _blank(diagnostics: object, name: str, digits: int) -> str:
    """Format one diagnostic field, or leave it empty when there are no beats."""
    if diagnostics is None:
        return ""
    return _number(getattr(diagnostics, name), digits)


def _number(value: float | None, digits: int) -> str:
    """Format a float, or leave the cell empty when the value is missing."""
    if value is None:
        return ""
    return f"{value:.{digits}f}"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
