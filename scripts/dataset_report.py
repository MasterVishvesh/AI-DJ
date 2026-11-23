"""Fast-tier intake of the new-song folder and the dataset report.

Stem separation is not run. A second run skips songs that already have an
embedding and continues any song that stopped part way through.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np

from aidj.analyzer.dataset import (
    apply_duplicate_groups,
    assign_holdout,
    beat_quality_score,
    beatmatch_regions,
    cluster_ids,
    estimate_stems,
    format_summary,
    group_duplicates,
    has_usable_grid,
    label_neighbour_report,
    report_rows,
    resolve_song_folder,
    scan_songs,
    song_title,
    sync_labels,
    write_report,
)
from aidj.analyzer.stems import lower_process_priority
from aidj.config import settings
from aidj.ingest.loader import compute_file_hash
from aidj.pipeline import resume_fast_tier
from aidj.schemas import SongProfile
from aidj.store.database import list_songs, save_profile
from aidj.store.vector_index import VectorIndex

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    """Scan the new-song folder, analyze what is missing, and write the report."""
    parser = argparse.ArgumentParser(description="Intake the new-song folder.")
    parser.add_argument(
        "--folder",
        type=Path,
        default=None,
        help="Folder to scan. The default is data/raw_tracks/new song.",
    )
    args = parser.parse_args(argv)
    lower_process_priority()
    folder = resolve_song_folder(settings.raw_tracks_dir, args.folder)
    files = scan_songs(folder)
    logger.info("scanning %s files in %s", len(files), folder)
    index = VectorIndex(settings.data_dir / "embeddings").load()
    started = time.perf_counter()
    already = 0
    fresh = 0
    failed: list[str] = []
    scanned: list[SongProfile] = []
    run_seconds = 0.0
    titles: dict[str, str] = {}
    for number, path in enumerate(files, start=1):
        logger.info("song %s of %s: %s", number, len(files), path.name)
        try:
            run = resume_fast_tier(path, index=index)
        except Exception:
            logger.exception("analysis failed for %s", path.name)
            failed.append(path.name)
            _remember_failed_label(path)
            continue
        if run.already_analyzed:
            already += 1
        else:
            fresh += 1
        run_seconds += sum(run.stage_times.values())
        titles[run.profile.song_id] = path.name
        scanned.append(run.profile)
        _print_song(path.name, run.already_analyzed, run.stage_times)
    profiles = _annotate(scanned, titles, _FAILED_LABELS)
    for profile in list_songs():
        titles.setdefault(profile.song_id, song_title(profile))
    _store_embeddings(profiles, index)
    clusters = cluster_ids(profiles)
    rows = report_rows(profiles, index=index, clusters=clusters, titles=titles)
    report_path = settings.data_dir / "output" / "dataset_report.csv"
    write_report(report_path, rows)
    groups = group_duplicates(list_songs(), library_ids={profile.song_id for profile in profiles})
    print(
        format_summary(
            scanned=len(files),
            already=already,
            fresh=fresh,
            failed=failed,
            profiles=profiles,
            groups=groups,
            titles=titles,
            clusters=clusters,
            run_seconds=run_seconds,
            folder=folder,
        )
    )
    print(label_neighbour_report(profiles))
    print(estimate_stems(profiles, settings.sample_rate))
    print(f"Report: {report_path}")
    print(f"Labels: {settings.data_dir / 'labels.csv'}")
    print(f"Wall clock: {time.perf_counter() - started:.0f}s")
    return 0


def _annotate(
    scanned: list[SongProfile],
    titles: dict[str, str],
    extra_labels: list[tuple[str, str]],
) -> list[SongProfile]:
    """Score grids, mark duplicates and hold-out, and store label tags."""
    library_ids = {profile.song_id for profile in scanned}
    stored = {profile.song_id: profile for profile in list_songs()}
    for profile in scanned:
        stored[profile.song_id] = profile
    groups = group_duplicates(list(stored.values()), library_ids=library_ids)
    marked_list = apply_duplicate_groups(list(stored.values()), groups)
    marked = {profile.song_id: profile for profile in marked_list}
    songs = [(marked[profile.song_id].file_hash, titles[profile.song_id]) for profile in scanned]
    songs.extend(extra_labels)
    labels = sync_labels(settings.data_dir / "labels.csv", songs)
    stratum = {
        profile.song_id: labels.get(profile.file_hash, {}).get("language_or_genre", "")
        for profile in scanned
    }
    holdout = assign_holdout([profile.song_id for profile in scanned], stratum)
    updated: list[SongProfile] = []
    for profile in scanned:
        current = marked[profile.song_id]
        quality = beat_quality_score(current)
        current = current.model_copy(
            update={
                "beat_quality": quality,
                "has_usable_grid": has_usable_grid(current),
                "beatmatch_regions": beatmatch_regions(current),
                "tags": labels.get(current.file_hash, {}),
                "holdout": holdout.get(profile.song_id, False),
            }
        )
        save_profile(current)
        updated.append(current)
    for song_id, profile in marked.items():
        if song_id in library_ids:
            continue
        if profile.duplicate_group is None and profile.alias_of is None:
            continue
        save_profile(profile)
    return updated


def _store_embeddings(profiles: list[SongProfile], index: VectorIndex) -> None:
    """Add any stored embedding the index does not already have."""
    changed = False
    for profile in profiles:
        if not profile.embedding or profile.song_id in index.ids:
            continue
        index.add(profile.song_id, np.asarray(profile.embedding, dtype=np.float64))
        changed = True
    if changed:
        index.save()


def _print_song(name: str, already: bool, stage_times: dict[str, float]) -> None:
    """One progress line, including the seconds spent on each stage."""
    if already:
        print(f"{name}  already analyzed", flush=True)
        return
    parts = [f"{stage} {seconds:.1f}s" for stage, seconds in stage_times.items()]
    print(f"{name}  {', '.join(parts)}", flush=True)


_FAILED_LABELS: list[tuple[str, str]] = []


def _remember_failed_label(path: Path) -> None:
    """Keep a blank label row even when analysis did not finish."""
    try:
        _FAILED_LABELS.append((compute_file_hash(path), path.name))
    except OSError:
        logger.exception("could not hash %s for the label sheet", path.name)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
