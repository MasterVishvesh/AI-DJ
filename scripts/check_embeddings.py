"""Print each song's three nearest neighbours, raw and mean-centered."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from aidj.config import settings
from aidj.pipeline import analyze_folder
from aidj.store.database import list_songs
from aidj.store.vector_index import VectorIndex, mean_center_rows, score_span


def main(argv: list[str] | None = None) -> int:
    """Analyze a folder, then print raw and mean-centered neighbours.

    The stored embeddings and the default search stay raw. Mean-centering is
    only applied to the copy used for the second list.
    """
    parser = argparse.ArgumentParser(description="Show nearest songs by vibe embedding.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--backend", default="auto", choices=("auto", "clap", "mfcc"))
    parser.add_argument("--stems", action="store_true", help="Also separate stems. This is slow.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    folder = args.folder.expanduser().resolve()
    profiles = analyze_folder(
        folder,
        stems=args.stems,
        embedding_backend=args.backend,
        force=args.force,
    )
    if not profiles:
        print(f"No songs in {folder}")
        return 1
    index = VectorIndex(settings.data_dir / "embeddings").load()
    if index.vectors is None or index.vectors.size == 0:
        print("No embeddings in the index")
        return 1
    names = {profile.song_id: Path(profile.file_path).name for profile in list_songs()}
    centered = mean_center_rows(index.vectors)
    raw_min, raw_max = score_span(index.vectors)
    centered_min, centered_max = score_span(centered)
    print(f"raw scores: min {raw_min:.2f}  max {raw_max:.2f}")
    print(f"mean-centered scores: min {centered_min:.2f}  max {centered_max:.2f}")
    positions = {song_id: index for index, song_id in enumerate(index.ids)}
    for profile in profiles:
        print(Path(profile.file_path).name)
        position = positions.get(profile.song_id)
        if position is None or not profile.embedding:
            print("  no embedding")
            continue
        print("  raw")
        _print_neighbours(index.ids, index.vectors, position, names)
        print("  mean-centered")
        _print_neighbours(index.ids, centered, position, names)
    return 0


def _print_neighbours(
    ids: list[str],
    vectors: np.ndarray,
    position: int,
    names: dict[str, str],
) -> None:
    """Print the three closest other songs for one row of ``vectors``."""
    scores = vectors @ vectors[position]
    order = np.argsort(scores)[::-1]
    shown = 0
    for index in order:
        if int(index) == position:
            continue
        song_id = ids[int(index)]
        print(f"    {float(scores[int(index)]):.2f}  {names.get(song_id, song_id)}")
        shown += 1
        if shown >= 3:
            break
    if shown == 0:
        print("    no neighbours yet")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
