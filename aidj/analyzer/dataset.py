"""Dataset intake: beat quality, duplicates, labels, hold-out, and the report.

The fast-tier run itself lives in the pipeline. This module only scores and
groups profiles that are already stored.
"""

from __future__ import annotations

import csv
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aidj.analyzer.beat_grid import find_beat_faults
from aidj.config import settings
from aidj.schemas import SongProfile, TimeSpan
from aidj.store.vector_index import VectorIndex, mean_center_rows

logger = logging.getLogger(__name__)

AUDIO_SUFFIXES = {".mp3", ".wav", ".flac", ".m4a"}
LABEL_COLUMNS = (
    "file_hash",
    "title",
    "language_or_genre",
    "mood",
    "has_beat",
    "notes",
)
TAG_FIELDS = ("language_or_genre", "mood", "has_beat", "notes")
DUPLICATE_SIMILARITY = 0.97
DUPLICATE_DURATION_SECONDS = 2.0
DUPLICATE_BPM_FRACTION = 0.01
_RESIDUAL_ZERO_MS = 40.0
_FAULT_RATE_ZERO = 0.25
_CLUSTER_SIMILARITY = 0.25
_STEM_FILES = 5
_STEM_REALTIME_FACTOR = 8.0
_STEM_CLIP_SECONDS = 135.0
_SKIP_STEMS = (".beat-check", ".grid-check", ".grid-extrapolated", ".instrumental")


@dataclass(frozen=True)
class DuplicateGroup:
    """One near-duplicate set. ``canonical_id`` is the song the aliases point at."""

    canonical_id: str
    member_ids: tuple[str, ...]


def resolve_song_folder(raw_tracks: Path, requested: Path | None = None) -> Path:
    """Return the new-song folder. The name contains a space.

    ``new song`` is preferred. ``new songe`` is accepted when that is the
    folder on disk.
    """
    if requested is not None:
        folder = requested.expanduser()
        if not folder.is_dir():
            folder = raw_tracks / requested
        if not folder.is_dir():
            raise FileNotFoundError(f"song folder not found: {requested}")
        return folder.resolve()
    for name in ("new song", "new songe"):
        candidate = raw_tracks / name
        if candidate.is_dir():
            return candidate.resolve()
    matches = [
        path
        for path in raw_tracks.iterdir()
        if path.is_dir() and path.name.lower().startswith("new song")
    ]
    if len(matches) == 1:
        return matches[0].resolve()
    raise FileNotFoundError(f"no new-song folder under {raw_tracks}")


def scan_songs(folder: Path) -> list[Path]:
    """Audio files under ``folder``, including subfolders. Check files are skipped."""
    found: list[Path] = []
    for path in folder.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in AUDIO_SUFFIXES:
            continue
        if path.stem.endswith(_SKIP_STEMS):
            continue
        found.append(path)
    return sorted(found)


def beat_quality_score(profile: SongProfile) -> float:
    """Score the grid from 0 to 1.

    The three parts are the share of the song inside reliable segments, how
    small the typical grid error is, and how few beats are doubled or missing.
    """
    if profile.duration <= 0 or len(profile.beat_times) < 2:
        return 0.0
    share = reliable_share(profile)
    if profile.grid_residual_ms is None:
        error_score = 0.0
    else:
        error_score = _unit(1.0 - float(profile.grid_residual_ms) / _RESIDUAL_ZERO_MS)
    fault_score = _unit(1.0 - _fault_rate(profile) / _FAULT_RATE_ZERO)
    return _unit((share + error_score + fault_score) / 3.0)


def reliable_share(profile: SongProfile) -> float:
    """Fraction of ``profile`` covered by reliable grid segments."""
    if profile.duration <= 0:
        return 0.0
    covered = 0.0
    for region in profile.grid_reliable_regions:
        start = max(0.0, region.start)
        end = min(profile.duration, region.end)
        if end > start:
            covered += end - start
    return _unit(covered / profile.duration)


def beatmatch_regions(profile: SongProfile) -> list[TimeSpan]:
    """Reliable stretches of at least 16 bars. Those are long enough to lock a mix."""
    found: list[TimeSpan] = []
    for region in profile.grid_reliable_regions:
        bpm = region.local_bpm or profile.grid_bpm or profile.bpm
        if bpm is None or bpm <= 0:
            continue
        bars = (region.end - region.start) * float(bpm) / 240.0
        if bars + 1e-6 >= 16.0:
            found.append(region)
    return found


def has_usable_grid(profile: SongProfile, *, share_minimum: float | None = None) -> bool:
    """True when most of the song is reliable and one stretch can hold a mix.

    The share bar is 0.6, and the song also needs one reliable stretch of
    16 bars or more. A high share with only short stretches does not qualify.
    """
    minimum = settings.usable_grid_quality if share_minimum is None else share_minimum
    if reliable_share(profile) + 1e-9 < minimum:
        return False
    return len(beatmatch_regions(profile)) >= 1


def group_duplicates(
    profiles: list[SongProfile],
    *,
    library_ids: set[str] | None = None,
) -> list[DuplicateGroup]:
    """Group songs that are the same recording in a different file.

    A pair matches when the embedding cosine is at least 0.97, the durations
    are within 2 seconds, and the tempos are within 1 percent. The canonical
    song is an older library copy when one exists, otherwise the copy that
    already has stems.
    """
    usable = [profile for profile in profiles if profile.embedding and _tempo(profile)]
    parent = {profile.song_id: profile.song_id for profile in usable}
    by_id = {profile.song_id: profile for profile in usable}

    def find(song_id: str) -> str:
        while parent[song_id] != song_id:
            parent[song_id] = parent[parent[song_id]]
            song_id = parent[song_id]
        return song_id

    for left_index, left in enumerate(usable):
        for right in usable[left_index + 1 :]:
            if not _is_duplicate(left, right):
                continue
            parent[find(left.song_id)] = find(right.song_id)
    grouped: dict[str, list[str]] = defaultdict(list)
    for song_id in by_id:
        grouped[find(song_id)].append(song_id)
    incoming = library_ids or set()
    groups: list[DuplicateGroup] = []
    for member_ids in grouped.values():
        if len(member_ids) < 2:
            continue
        members = [by_id[song_id] for song_id in member_ids]
        canonical = min(members, key=lambda profile: _canonical_rank(profile, incoming))

        def _order(song_id: str) -> tuple[bool, str]:
            return (song_id != canonical.song_id, song_id)

        ordered = tuple(sorted(member_ids, key=_order))
        groups.append(DuplicateGroup(canonical.song_id, ordered))
    groups.sort(key=lambda group: group.canonical_id)
    return groups


def apply_duplicate_groups(
    profiles: list[SongProfile],
    groups: list[DuplicateGroup],
) -> list[SongProfile]:
    """Copy ``profiles`` with canonical and alias marks. Files are not removed."""
    by_id = {profile.song_id: profile for profile in profiles}
    grouped: set[str] = set()
    for group in groups:
        grouped.update(group.member_ids)
        for song_id in group.member_ids:
            if song_id not in by_id:
                continue
            alias = None if song_id == group.canonical_id else group.canonical_id
            by_id[song_id] = by_id[song_id].model_copy(
                update={"duplicate_group": group.canonical_id, "alias_of": alias}
            )
    for song_id, profile in list(by_id.items()):
        if song_id in grouped:
            continue
        if profile.duplicate_group is None and profile.alias_of is None:
            continue
        by_id[song_id] = profile.model_copy(
            update={"duplicate_group": None, "alias_of": None}
        )
    return [by_id.get(profile.song_id, profile) for profile in profiles]


def sync_labels(path: Path, songs: list[tuple[str, str]]) -> dict[str, dict[str, str]]:
    """Create or extend the label sheet. Cells that already exist are kept.

    ``songs`` is ``(file_hash, title)``. The returned map is keyed by file hash.
    """
    existing_rows, fieldnames = _read_label_rows(path)
    known_hashes = {row.get("file_hash", "") for row in existing_rows}
    known_titles = {row.get("title", ""): row for row in existing_rows if not row.get("file_hash")}
    appended: list[dict[str, str]] = []
    for file_hash, title in songs:
        if file_hash in known_hashes:
            continue
        titled = known_titles.get(title)
        if titled is not None and not titled.get("file_hash"):
            titled["file_hash"] = file_hash
            known_hashes.add(file_hash)
            continue
        blank = {column: "" for column in LABEL_COLUMNS}
        blank["file_hash"] = file_hash
        blank["title"] = title
        appended.append(blank)
        known_hashes.add(file_hash)
    rows = existing_rows + appended
    columns = list(fieldnames)
    for column in LABEL_COLUMNS:
        if column not in columns:
            columns.append(column)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})
    labels: dict[str, dict[str, str]] = {}
    for row in rows:
        file_hash = row.get("file_hash", "")
        if not file_hash:
            continue
        labels[file_hash] = {field: row.get(field, "") for field in TAG_FIELDS}
    return labels


def assign_holdout(
    song_ids: list[str],
    stratum_by_id: dict[str, str],
    *,
    fraction: float | None = None,
    seed: int | None = None,
) -> dict[str, bool]:
    """Mark about 25 percent of ``song_ids`` as hold-out.

    The draw is fixed by ``seed``. When labels exist, each language or genre
    is drawn separately. The same ids and seed always give the same flags.
    """
    share = settings.holdout_fraction if fraction is None else fraction
    draw = np.random.default_rng(settings.holdout_seed if seed is None else seed)
    groups: dict[str, list[str]] = defaultdict(list)
    for song_id in sorted(song_ids):
        groups[stratum_by_id.get(song_id, "") or ""].append(song_id)
    flags = {song_id: False for song_id in song_ids}
    for members in groups.values():
        count = int(round(len(members) * share))
        if count <= 0:
            continue
        count = min(count, len(members))
        chosen = draw.choice(np.array(members), size=count, replace=False)
        for song_id in np.atleast_1d(chosen):
            flags[str(song_id)] = True
    return flags


def cluster_ids(profiles: list[SongProfile]) -> dict[str, int]:
    """Complete-linkage clusters on mean-centered embeddings.

    A cluster is kept only when every pair inside it has cosine similarity of
    at least 0.25. That stops a chain of mild matches from becoming one group.
    Ids are stable for a given set of vectors.
    """
    usable = [profile for profile in profiles if profile.embedding]
    if not usable:
        return {}
    matrix = np.vstack([np.asarray(profile.embedding, dtype=np.float64) for profile in usable])
    scores = mean_center_rows(matrix) @ mean_center_rows(matrix).T
    members: dict[int, list[int]] = {index: [index] for index in range(len(usable))}
    active = set(members)
    while len(active) > 1:
        best: tuple[int, int] | None = None
        best_score = -2.0
        ids = sorted(active)
        for left_at, left in enumerate(ids):
            for right in ids[left_at + 1 :]:
                rows = members[left]
                cols = members[right]
                pair = scores[np.ix_(rows, cols)]
                score = float(np.min(pair))
                if score > best_score:
                    best_score = score
                    best = (left, right)
        if best is None or best_score < _CLUSTER_SIMILARITY:
            break
        left, right = best
        members[left].extend(members[right])
        active.remove(right)
    def _first_id(indexes: list[int]) -> str:
        return usable[min(indexes)].song_id

    ordered = sorted((members[index] for index in active), key=_first_id)
    mapping: dict[str, int] = {}
    for number, indexes in enumerate(ordered, start=1):
        for index in indexes:
            mapping[usable[index].song_id] = number
    return mapping


def report_rows(
    profiles: list[SongProfile],
    *,
    index: VectorIndex,
    clusters: dict[str, int],
    titles: dict[str, str],
) -> list[dict[str, object]]:
    """One report row per song, including the three nearest neighbours."""
    rows: list[dict[str, object]] = []
    for profile in profiles:
        neighbours = []
        if profile.embedding:
            hits = index.search(np.asarray(profile.embedding), k=3, exclude_ids={profile.song_id})
            neighbours = [
                f"{titles.get(song_id, song_id)} {score:.3f}" for song_id, score in hits
            ]
        quality = profile.beat_quality
        if quality is None:
            quality = beat_quality_score(profile)
        rows.append(
            {
                "title": titles.get(profile.song_id, _song_title(profile)),
                "duration": round(profile.duration, 2),
                "grid_bpm": "" if profile.grid_bpm is None else profile.grid_bpm,
                "tempo_segments": len(profile.local_tempo_map),
                "reliable_share": round(reliable_share(profile), 3),
                "beat_quality": round(quality, 3),
                "has_usable_grid": profile.has_usable_grid,
                "key": profile.key or "",
                "key_confidence": _round(profile.key_confidence),
                "mean_energy": _mean_energy(profile),
                "cluster_id": clusters.get(profile.song_id, ""),
                "neighbours": "; ".join(neighbours),
                "duplicate_group": titles.get(profile.duplicate_group or "", ""),
                "tags": _tag_text(profile.tags),
                "analysis_seconds": round(_fast_seconds(profile), 2),
            }
        )
    return rows


def write_report(path: Path, rows: list[dict[str, object]]) -> None:
    """Write ``dataset_report.csv``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "title",
        "duration",
        "grid_bpm",
        "tempo_segments",
        "reliable_share",
        "beat_quality",
        "has_usable_grid",
        "key",
        "key_confidence",
        "mean_energy",
        "cluster_id",
        "neighbours",
        "duplicate_group",
        "tags",
        "analysis_seconds",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_summary(
    *,
    scanned: int,
    already: int,
    fresh: int,
    failed: list[str],
    profiles: list[SongProfile],
    groups: list[DuplicateGroup],
    titles: dict[str, str],
    clusters: dict[str, int],
    run_seconds: float,
    folder: Path,
) -> str:
    """The text summary printed after the report is written."""
    durations = [profile.duration for profile in profiles if profile.duration > 0]
    lines = [
        f"Folder: {folder}",
        f"Songs: {scanned}  already analyzed: {already}  new: {fresh}  failed: {len(failed)}",
    ]
    if durations:
        lines.append(
            "Durations: "
            f"min {_clock(float(np.min(durations)))}  "
            f"median {_clock(float(np.median(durations)))}  "
            f"max {_clock(float(np.max(durations)))}  "
            f"total {_clock(float(np.sum(durations)))}"
        )
    lines.append("grid_bpm")
    lines.extend(_histogram([profile.grid_bpm for profile in profiles if profile.grid_bpm], 10.0))
    lines.append("beat_quality")
    qualities = [
        profile.beat_quality if profile.beat_quality is not None else 0.0 for profile in profiles
    ]
    lines.extend(_histogram(qualities, 0.2, start=0.0, stop=1.0))
    usable = sum(1 for profile in profiles if profile.has_usable_grid)
    lines.append(f"Usable grids: {usable} of {len(profiles)}")
    lines.append("key_confidence")
    lines.extend(
        _histogram(
            [profile.key_confidence for profile in profiles if profile.key_confidence is not None],
            0.25,
            start=0.0,
            stop=1.0,
        )
    )
    lines.extend(_cluster_lines(profiles, clusters, titles))
    lines.extend(_duplicate_lines(groups, titles))
    lines.append(f"Analysis time this run: {_clock(run_seconds)}")
    if failed:
        lines.append("Failed: " + "; ".join(failed))
    return "\n".join(lines)


def label_neighbour_report(profiles: list[SongProfile]) -> str:
    """Precision and within-tag similarity. Blank labels produce no rows."""
    usable = [profile for profile in profiles if profile.embedding]
    if len(usable) < 2:
        return "Labels: not enough embedded songs to score neighbours."
    lines: list[str] = []
    matrix = np.vstack([np.asarray(profile.embedding, dtype=np.float64) for profile in usable])
    raw = _unit_rows(matrix)
    centered = mean_center_rows(matrix)
    for field in ("language_or_genre", "mood", "has_beat"):
        values = [profile.tags.get(field, "").strip() for profile in usable]
        if not any(values):
            continue
        for value in sorted({item for item in values if item}):
            indexes = [index for index, item in enumerate(values) if item == value]
            lines.append(f"tag {field}={value}  n={len(indexes)}")
            lines.append(f"  precision@3 {_precision(raw, values, value, 3)}")
            lines.append(f"  precision@5 {_precision(raw, values, value, 5)}")
            within_raw, between_raw = _pair_means(raw, values, value)
            within_centered, between_centered = _pair_means(centered, values, value)
            lines.append(f"  within raw {within_raw}  centered {within_centered}")
            lines.append(f"  between raw {between_raw}  centered {between_centered}")
    if not lines:
        return (
            "Labels: no language, mood, or beat labels yet, "
            "so neighbour precision was not computed."
        )
    return "\n".join(lines)


def estimate_stems(profiles: list[SongProfile], sample_rate: int = 44100) -> str:
    """Time and disk for Demucs on this folder. Separation is not started.

    Disk is five float32 stereo wavs per song. Time uses a measured stems
    factor when one is stored, and otherwise 8 seconds of compute per second
    of audio at the project's 2 threads.
    """
    factor = _measured_stem_factor(profiles)
    assumed = factor is None
    rate = _STEM_REALTIME_FACTOR if factor is None else factor
    bytes_per_second = sample_rate * 2 * 4 * _STEM_FILES
    full_seconds = float(sum(profile.duration for profile in profiles))
    clip_seconds = float(sum(min(profile.duration, _STEM_CLIP_SECONDS) for profile in profiles))
    source = "assumed 8x realtime, 2 threads" if assumed else f"measured {rate:.2f}x realtime"
    return "\n".join(
        [
            f"Stem estimate ({source}), not run:",
            f"  full songs: {_clock(full_seconds)} audio, "
            f"about {_clock(full_seconds * rate)} compute, "
            f"{_gigabytes(full_seconds * bytes_per_second)} disk",
            f"  first {_STEM_CLIP_SECONDS:.0f}s: {_clock(clip_seconds)} audio, "
            f"about {_clock(clip_seconds * rate)} compute, "
            f"{_gigabytes(clip_seconds * bytes_per_second)} disk",
        ]
    )


def song_title(profile: SongProfile) -> str:
    """The file name, which is what the label sheet shows."""
    return _song_title(profile)


def _is_duplicate(left: SongProfile, right: SongProfile) -> bool:
    """True when cosine, duration, and tempo all agree."""
    if abs(left.duration - right.duration) > DUPLICATE_DURATION_SECONDS:
        return False
    if not _tempos_close(_tempo(left), _tempo(right)):
        return False
    return _cosine(left.embedding or [], right.embedding or []) >= DUPLICATE_SIMILARITY


def _tempos_close(left: float | None, right: float | None) -> bool:
    """True when two tempos are within 1 percent."""
    if left is None or right is None or left <= 0 or right <= 0:
        return False
    return abs(left - right) / max(left, right) <= DUPLICATE_BPM_FRACTION


def _tempo(profile: SongProfile) -> float | None:
    """Grid tempo when it exists, otherwise the display tempo."""
    if profile.grid_bpm:
        return float(profile.grid_bpm)
    if profile.bpm:
        return float(profile.bpm)
    return None


def _canonical_rank(profile: SongProfile, library_ids: set[str]) -> tuple[bool, int, str]:
    """Sort key. An older library copy outranks a file from this intake."""
    return (profile.song_id in library_ids, 0 if profile.stem_paths else 1, profile.song_id)


def _cosine(left: list[float], right: list[float]) -> float:
    """Cosine of two embeddings. A zero vector scores 0."""
    first = np.asarray(left, dtype=np.float64)
    second = np.asarray(right, dtype=np.float64)
    denom = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denom < 1e-12 or first.size != second.size:
        return 0.0
    return float(np.dot(first, second) / denom)


def _fault_rate(profile: SongProfile) -> float:
    """Doubled beats plus missing beats, divided by the detected beat count."""
    faults = find_beat_faults(profile.beat_times)
    count = 0
    for fault in faults:
        count += 1 if fault.kind == "doubled" else fault.missing_count
    return count / max(len(profile.beat_times), 1)


def _read_label_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    """Existing label rows. A missing file contributes none."""
    if not path.is_file():
        return [], list(LABEL_COLUMNS)
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = [{key: value or "" for key, value in row.items()} for row in reader]
    return rows, fieldnames


def _precision(vectors: np.ndarray, values: list[str], value: str, k: int) -> str:
    """Mean fraction of the ``k`` nearest songs that share ``value``."""
    scores: list[float] = []
    similarity = vectors @ vectors.T
    for index, item in enumerate(values):
        if item != value:
            continue
        order = np.argsort(similarity[index])[::-1]
        neighbours = [int(other) for other in order if int(other) != index][:k]
        if len(neighbours) < k:
            continue
        hits = sum(1 for other in neighbours if values[other] == value)
        scores.append(hits / k)
    if not scores:
        return "n/a"
    return f"{float(np.mean(scores)):.3f}"


def _pair_means(vectors: np.ndarray, values: list[str], value: str) -> tuple[str, str]:
    """Mean cosine inside ``value`` and between ``value`` and other labels."""
    similarity = vectors @ vectors.T
    within: list[float] = []
    between: list[float] = []
    indexes = [index for index, item in enumerate(values) if item == value]
    others = [index for index, item in enumerate(values) if item and item != value]
    for left_index, left in enumerate(indexes):
        for right in indexes[left_index + 1 :]:
            within.append(float(similarity[left, right]))
        for right in others:
            between.append(float(similarity[left, right]))
    return _mean_text(within), _mean_text(between)


def _histogram(
    values: list[float | None],
    width: float,
    *,
    start: float | None = None,
    stop: float | None = None,
) -> list[str]:
    """A one-character-per-song text histogram."""
    numbers = [float(value) for value in values if value is not None]
    if not numbers:
        return ["  (none)"]
    low = start if start is not None else np.floor(min(numbers) / width) * width
    high = stop if stop is not None else np.ceil(max(numbers) / width) * width
    if high <= low:
        high = low + width
    lines: list[str] = []
    edge = float(low)
    while edge < float(high) - 1e-9:
        nxt = edge + width
        count = sum(1 for value in numbers if edge <= value < nxt or (nxt >= high and value == nxt))
        if width >= 1:
            label = f"{edge:.0f}-{nxt:.0f}"
        else:
            label = f"{edge:.2f}-{nxt:.2f}"
        lines.append(f"  {label:>12}  {count:4d}  {'#' * count}")
        edge = nxt
    return lines


def _cluster_lines(
    profiles: list[SongProfile],
    clusters: dict[str, int],
    titles: dict[str, str],
) -> list[str]:
    """Cluster sizes. Singletons are counted, not listed."""
    members: dict[int, list[str]] = defaultdict(list)
    for profile in profiles:
        cluster = clusters.get(profile.song_id)
        if cluster is None:
            continue
        members[cluster].append(titles.get(profile.song_id, profile.song_id))
    lines = ["Clusters:"]
    singles = 0
    for cluster, names in sorted(members.items()):
        if len(names) == 1:
            singles += 1
            continue
        listed = "; ".join(sorted(names))
        lines.append(f"  {cluster}  {len(names)} songs  {listed}")
    lines.append(f"  singletons: {singles}")
    return lines


def _duplicate_lines(groups: list[DuplicateGroup], titles: dict[str, str]) -> list[str]:
    """One line per near-duplicate group."""
    if not groups:
        return ["Duplicates: none"]
    lines = ["Duplicates:"]
    for group in groups:
        names = [titles.get(song_id, song_id) for song_id in group.member_ids]
        canonical = titles.get(group.canonical_id, group.canonical_id)
        lines.append(f"  canonical {canonical}: {'; '.join(names)}")
    return lines


def _mean_energy(profile: SongProfile) -> float | str:
    """Mean of the stored energy curve."""
    if not profile.energy_curve:
        return ""
    return round(float(np.mean(profile.energy_curve)), 3)


def _fast_seconds(profile: SongProfile) -> float:
    """Stored fast-tier seconds. Stem time is not included."""
    names = ("ingest", "beats", "key", "energy", "structure", "embedding")
    return float(sum(profile.stage_times.get(name, 0.0) for name in names))


def _tag_text(tags: dict[str, str]) -> str:
    """Non-empty tags as ``field=value`` pairs."""
    parts = [f"{field}={tags[field]}" for field in TAG_FIELDS if tags.get(field, "").strip()]
    return "; ".join(parts)


def _song_title(profile: SongProfile) -> str:
    """File name from the stored path."""
    return profile.file_path.replace("\\", "/").rsplit("/", 1)[-1]


def _measured_stem_factor(profiles: list[SongProfile]) -> float | None:
    """Median compute-seconds per audio-second, ignoring cache hits under 5 seconds."""
    ratios: list[float] = []
    for profile in profiles:
        spent = profile.stage_times.get("stems", 0.0)
        if spent < 5.0 or profile.duration <= 0:
            continue
        ratios.append(spent / profile.duration)
    if not ratios:
        return None
    return float(np.median(ratios))


def _unit_rows(vectors: np.ndarray) -> np.ndarray:
    """Make each row unit length."""
    matrix = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def _unit(value: float) -> float:
    """Clamp ``value`` to the 0–1 range."""
    return float(min(1.0, max(0.0, value)))


def _round(value: float | None) -> float | str:
    """Three decimal places, or a blank cell."""
    if value is None:
        return ""
    return round(value, 3)


def _mean_text(values: list[float]) -> str:
    """A short mean, or ``n/a`` when there are no pairs."""
    if not values:
        return "n/a"
    return f"{float(np.mean(values)):.3f}"


def _clock(seconds: float) -> str:
    """Format seconds as hours, minutes, and seconds."""
    total = max(0, int(round(seconds)))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def _gigabytes(size: float) -> str:
    """Format a byte count in gigabytes."""
    return f"{size / (1024 ** 3):.2f} GB"
