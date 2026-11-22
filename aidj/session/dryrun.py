"""Render a planned set to a wav and a set log, without a sound card."""

from __future__ import annotations

import argparse
import csv
import logging
import time
from pathlib import Path

import numpy as np

from aidj.config import settings
from aidj.decision.rules_v0 import RulesV0
from aidj.engine.beat_lock import align_plays
from aidj.engine.time_map import curve_for_stretches
from aidj.ingest.loader import compute_file_hash
from aidj.schemas import Play, SongProfile
from aidj.session.planner import SetPlanner
from aidj.session.playlist import load_playlist
from aidj.session.render import stitch_plays, write_wav
from aidj.store.database import get_profile_by_hash, list_songs
from aidj.timing import process_cpu_seconds, recording, stage

logger = logging.getLogger(__name__)


def plan_rounds(
    library: list[SongProfile],
    *,
    rounds: int,
    seed: int,
) -> list[Play]:
    """Plan ``rounds`` complete passes. Stop before the next pass starts."""
    planner = SetPlanner(library, RulesV0(), seed)
    plays: list[Play] = []
    guard = 0
    limit = max(1, rounds) * max(1, len(planner.library) + 1)
    while guard < limit:
        if planner.round_index >= max(1, rounds) and not planner._unplayed:
            break
        play = planner.next_play()
        guard += 1
        if play is None:
            break
        plays.append(play)
    return plays


def plan_minutes(
    library: list[SongProfile],
    *,
    minutes: float,
    seed: int,
) -> list[Play]:
    """Plan until the windows add up to ``minutes``."""
    planner = SetPlanner(library, RulesV0(), seed)
    plays: list[Play] = []
    covered = 0.0
    guard = 0
    while covered < minutes * 60.0 and guard < 500:
        play = planner.next_play()
        guard += 1
        if play is None:
            break
        plays.append(play)
        covered += max(0.0, play.window_end - play.window_start)
    return plays


def write_set_log(path: Path, plays: list[Play], library: dict[str, SongProfile]) -> None:
    """One row per play: round, order, window, move, stretch, and beat lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    plays, locks = align_plays(plays, library, announce=False)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "round",
                "order",
                "song",
                "window_start",
                "window_end",
                "bars",
                "entry_type",
                "entry_move",
                "transition_seconds",
                "stretch_outgoing_percent",
                "stretch_incoming_percent",
                "entry_ratio",
                "exit_ratio",
                "glide_bars",
                "max_tempo_change_percent_per_beat",
                "beat_lock_max_ms",
                "beat_lock_median_ms",
                "entry_point",
                "main_start",
            ]
        )
        for index, play in enumerate(plays, start=1):
            song = library.get(play.song_id)
            title = Path(song.file_path).name if song else play.song_id
            following = plays[index] if index < len(plays) else None
            lock = locks[index - 1]
            curve = curve_for_stretches(
                max(0.0, play.window_end - play.window_start),
                _bpm(song),
                play.stretch_incoming,
                0.0 if following is None else following.stretch_outgoing,
                play.transition_seconds,
                0.0 if following is None else following.transition_seconds,
            )
            writer.writerow(
                [
                    play.round_index,
                    index,
                    title,
                    _clock(play.window_start),
                    _clock(play.window_end),
                    f"{play.bars:.1f}",
                    play.entry_type,
                    play.move,
                    f"{play.transition_seconds:.2f}",
                    f"{play.stretch_outgoing * 100:.2f}",
                    f"{play.stretch_incoming * 100:.2f}",
                    f"{curve.entry_ratio:.4f}",
                    f"{curve.exit_ratio:.4f}",
                    f"{curve.glide_bars:.2f}",
                    f"{curve.max_change_per_beat * 100:.3f}",
                    f"{lock.maximum_ms:.1f}",
                    f"{lock.median_ms:.1f}",
                    f"{play.entry_point:.2f}",
                    f"{play.main_start:.2f}",
                ]
            )
    try:
        from aidj.logs.record import attach_locks

        attach_locks(plays, locks)
    except Exception:
        logger.exception("could not attach beat lock to the run log")


def library_from_playlist(source: str | Path) -> list[SongProfile]:
    """Profiles for the files in ``source``. A file with no profile is skipped."""
    by_hash = {song.file_hash: song for song in list_songs()}
    found: list[SongProfile] = []
    for path in load_playlist(source):
        try:
            digest = compute_file_hash(path)
        except OSError:
            continue
        profile = by_hash.get(digest) or get_profile_by_hash(digest)
        if profile is None:
            logger.warning("no analysis yet for %s", path)
            continue
        found.append(profile)
    return found


def main() -> None:
    """Plan and render. ``--minutes`` is how much music to write, not how long to wait."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Render a planned set offline")
    parser.add_argument("--playlist", required=True)
    parser.add_argument("--minutes", type=float, default=20.0)
    parser.add_argument("--rounds", type=int, default=0)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--out", default="data/output/dryrun.wav")
    parser.add_argument("--log", default="data/output/set_log.csv")
    args = parser.parse_args()
    from aidj.logs.writer import finish_run, start_run

    library = library_from_playlist(args.playlist)
    counts: dict[str, int] = {}
    for song in library:
        counts[song.status or "unknown"] = counts.get(song.status or "unknown", 0) + 1
    run = start_run(
        "plan-only" if args.plan_only else "dry-run",
        seed=args.seed,
        playlist=args.playlist,
        song_counts=counts,
    )
    try:
        _render_dry_run(args, library)
    finally:
        root = None if run is None else run.root
        finish_run("finished")
        if root is not None:
            from aidj.logs.report import write_report

            write_report(root)


def _render_dry_run(args: argparse.Namespace, library: list[SongProfile]) -> None:
    """Plan the set, write the set log, and render unless this is plan-only."""
    from aidj.logs.writer import emit

    if not library:
        logger.error("no analyzed songs in %s", args.playlist)
        emit("playlist.loaded", path=args.playlist, count=0, skipped=["no analysis"])
        return
    emit("playlist.loaded", path=args.playlist, count=len(library), skipped=[])
    by_id = {song.song_id: song for song in library}
    if args.rounds > 0:
        plays = plan_rounds(library, rounds=args.rounds, seed=args.seed)
    else:
        plays = plan_minutes(library, minutes=args.minutes, seed=args.seed)
    log_path = Path(args.log)
    write_set_log(log_path, plays, by_id)
    if args.plan_only:
        from scripts.compare_rounds import format_report

        logger.info("%s", format_report(log_path))
        logger.info("plan only, %s plays, log %s", len(plays), log_path)
        return
    cpu_started = process_cpu_seconds()
    started = time.perf_counter()
    with recording() as meter:
        audio, _starts = stitch_plays(plays, by_id)
        music = audio.shape[-1] / settings.sample_rate / 60.0
        if audio.ndim == 1:
            audio = np.column_stack((audio, audio))
        with stage("writing"):
            write_wav(Path(args.out), audio, settings.sample_rate)
        meter.sample_memory()
    elapsed = time.perf_counter() - started
    cpu = max(0.0, process_cpu_seconds() - cpu_started)
    speed = music / (elapsed / 60.0) if elapsed else 0.0
    matched = sum(
        1
        for play in plays
        if abs(play.stretch_outgoing) > 0 or abs(play.stretch_incoming) > 0
    )
    share = matched / max(1, len(plays) - 1)
    logger.info(
        "rendered %.2f min of music in %.2f min wall, %.2f min process CPU (%.2fx wall). "
        "beat-matched joins %.0f%%",
        music,
        elapsed / 60.0,
        cpu / 60.0,
        speed,
        share * 100.0,
    )
    logger.info(
        "memory peak %.1f MB final %.1f MB",
        meter.peak_bytes / (1024 * 1024),
        meter.final_bytes / (1024 * 1024),
    )
    for name, seconds in meter.stages.items():
        logger.info("stage %s %.2fs", name, seconds)
        emit("render.timing", stage=name, seconds=round(seconds, 3), cache_hit=False)
    slowest = sorted(meter.plays, key=lambda row: float(row["cpu_seconds"]), reverse=True)[:5]
    for row in slowest:
        logger.info(
            "slow %s cpu %.2fs music %.1fs decode %.2fs stretch %.2fs filters %.2fs mix %.2fs",
            row["song"],
            float(row["cpu_seconds"]),
            float(row["music_seconds"]),
            float(row.get("decode_or_cache", 0.0)),
            float(row.get("time_stretch", 0.0)),
            float(row.get("filters_and_effects", 0.0)),
            float(row.get("mixing", 0.0)),
        )
    logger.info("wav %s log %s channels 2 rate %s", args.out, log_path, settings.sample_rate)


def _bpm(song: SongProfile | None) -> float:
    """Grid tempo, then the display tempo."""
    if song is None:
        return 120.0
    if song.grid_bpm:
        return float(song.grid_bpm)
    if song.bpm:
        return float(song.bpm)
    return 120.0


def _clock(seconds: float) -> str:
    """Seconds as mm:ss."""
    whole = max(0, int(round(seconds)))
    return f"{whole // 60:02d}:{whole % 60:02d}"


if __name__ == "__main__":
    main()
