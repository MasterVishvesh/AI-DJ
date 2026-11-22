"""Run ingestion and every analysis stage for one song or a folder."""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np

from aidj.analyzer.beat_tracker import analyze_beats, track_file
from aidj.analyzer.embeddings import EmbeddingBackend, embed_song
from aidj.analyzer.energy import analyze_energy
from aidj.analyzer.key_detector import analyze_key
from aidj.analyzer.stems import analyze_stems
from aidj.analyzer.structure import analyze_structure
from aidj.config import Settings, settings
from aidj.decision.interface import DecisionEngine
from aidj.ingest.loader import ingest
from aidj.schemas import MixPlan, SongProfile
from aidj.store.database import save_profile
from aidj.store.vector_index import VectorIndex

logger = logging.getLogger(__name__)

_AUDIO_SUFFIXES = {".mp3", ".wav", ".flac", ".m4a", ".ogg"}
FAST_TIER_STAGES = ("ingest", "beats", "key", "energy", "structure", "embedding")


def fast_tier_seconds(profile: SongProfile) -> float:
    """Return the stored fast-tier time. Stem separation is not included."""
    return float(sum(profile.stage_times.get(name, 0.0) for name in FAST_TIER_STAGES))


def analyze_song(
    path: str | Path,
    *,
    force: bool = False,
    stems: bool = True,
    beats: bool = True,
    key: bool = True,
    energy: bool = True,
    structure: bool = True,
    embedding: bool = True,
    embedding_backend: str | EmbeddingBackend = "auto",
    beat_backend: str = "auto",
    config: Settings | None = None,
    index: VectorIndex | None = None,
) -> SongProfile:
    """Ingest ``path`` and fill the profile. A finished profile is reused unless ``force``."""
    cfg = config or settings
    times: dict[str, float] = {}
    started = time.perf_counter()
    result = ingest(path, cfg)
    times["ingest"] = time.perf_counter() - started
    profile = result.profile
    if not force and profile.embedding:
        logger.info("reusing analysis for %s", profile.song_id)
        return profile

    audio = result.audio
    sample_rate = result.sample_rate
    if beats:
        profile = _timed(
            times,
            "beats",
            profile,
            lambda: track_file(path, beat_backend, cfg)[0],
        )
    if key:
        profile = _timed(times, "key", profile, lambda: analyze_key(audio, sample_rate, profile))
    if energy:
        profile = _timed(
            times,
            "energy",
            profile,
            lambda: analyze_energy(audio, sample_rate, profile),
        )
    if structure:
        profile = _timed(
            times,
            "structure",
            profile,
            lambda: analyze_structure(audio, sample_rate, profile),
        )
    if stems:
        profile = _timed(
            times,
            "stems",
            profile,
            lambda: analyze_stems(profile, audio, sample_rate),
        )
    if embedding:
        profile = _timed(
            times,
            "embedding",
            profile,
            lambda: _embed(profile, audio, sample_rate, embedding_backend, cfg, index),
        )
    profile = profile.model_copy(update={"stage_times": {**profile.stage_times, **times}})
    save_profile(profile, cfg.database_path)
    return profile


class FastTierRun(NamedTuple):
    """One fast-tier pass. ``already_analyzed`` means the models were not run."""

    profile: SongProfile
    already_analyzed: bool
    stage_times: dict[str, float]


def pending_fast_stages(profile: SongProfile) -> tuple[str, ...]:
    """Fast-tier stages still missing.

    A stored embedding does not hide a missing grid. A stage listed in
    ``stage_times`` was already attempted, including a beat track that found
    no pulse, so a restart does not repeat it.
    """
    pending: list[str] = []
    beats_done = bool(profile.beat_times) and profile.grid_bpm is not None
    beats_done = beats_done and bool(profile.local_tempo_map)
    if not beats_done and "beats" not in profile.stage_times:
        pending.append("beats")
    if profile.key is None and "key" not in profile.stage_times:
        pending.append("key")
    if not profile.energy_curve and "energy" not in profile.stage_times:
        pending.append("energy")
    if "structure" not in profile.stage_times:
        pending.append("structure")
    if not profile.embedding and "embedding" not in profile.stage_times:
        pending.append("embedding")
    return tuple(pending)


def resume_fast_tier(
    path: str | Path,
    *,
    embedding_backend: str | EmbeddingBackend = "auto",
    beat_backend: str = "auto",
    config: Settings | None = None,
    index: VectorIndex | None = None,
) -> FastTierRun:
    """Run the fast tier from the first missing stage. Stems are not run.

    Each finished stage is saved, so a later run continues there. A song that
    already has an embedding is returned as already analyzed.
    """
    cfg = config or settings
    result = ingest(path, cfg)
    profile = result.profile
    if not pending_fast_stages(profile):
        logger.info("already analyzed %s", profile.song_id)
        return FastTierRun(profile, True, {})
    audio = result.audio
    sample_rate = result.sample_rate
    ran: dict[str, float] = {}
    stored = index if index is not None else VectorIndex(cfg.data_dir / "embeddings").load()
    for stage in pending_fast_stages(profile):
        started = time.perf_counter()
        if stage == "beats":
            profile = analyze_beats(audio, sample_rate, profile, beat_backend)
        elif stage == "key":
            profile = analyze_key(audio, sample_rate, profile)
        elif stage == "energy":
            profile = analyze_energy(audio, sample_rate, profile)
        elif stage == "structure":
            profile = analyze_structure(audio, sample_rate, profile)
        elif stage == "embedding":
            profile = _embed(profile, audio, sample_rate, embedding_backend, cfg, stored)
        else:
            raise ValueError(f"unknown fast-tier stage: {stage}")
        ran[stage] = time.perf_counter() - started
        logger.info("stage %s took %.2fs for %s", stage, ran[stage], Path(path).name)
        profile = profile.model_copy(update={"stage_times": {**profile.stage_times, **ran}})
        save_profile(profile, cfg.database_path)
    return FastTierRun(profile, False, ran)


def measure_fast_tier(
    path: str | Path,
    *,
    embedding_backend: str | EmbeddingBackend = "auto",
    beat_backend: str = "auto",
    config: Settings | None = None,
) -> dict[str, float]:
    """Time the fast tier without replacing the saved musical analysis.

    Stem separation is not run. Call this to fill stage times for a song
    that was analyzed before timings were stored.
    """
    cfg = config or settings
    times: dict[str, float] = {}
    started = time.perf_counter()
    result = ingest(path, cfg)
    times["ingest"] = time.perf_counter() - started
    audio = result.audio
    sample_rate = result.sample_rate
    profile = result.profile

    def stamp(name: str, action: Callable[[], object]) -> None:
        """Record seconds for one stage and keep going if it fails."""
        stage_started = time.perf_counter()
        try:
            action()
        except Exception:
            logger.exception("stage %s failed during timing", name)
        times[name] = time.perf_counter() - stage_started

    stamp("beats", lambda: track_file(path, beat_backend, cfg))
    stamp("key", lambda: analyze_key(audio, sample_rate, profile))
    stamp("energy", lambda: analyze_energy(audio, sample_rate, profile))
    stamp("structure", lambda: analyze_structure(audio, sample_rate, profile))
    stamp("embedding", lambda: embed_song(audio, sample_rate, embedding_backend))
    return times


def analyze_folder(folder: str | Path, **kwargs: object) -> list[SongProfile]:
    """Analyze every song directly inside ``folder``. One failure does not stop the rest."""
    root = Path(folder).expanduser().resolve()
    songs = sorted(
        path
        for path in root.iterdir()
        if path.is_file()
        and path.suffix.lower() in _AUDIO_SUFFIXES
        and not path.stem.endswith(
            (".beat-check", ".grid-check", ".grid-extrapolated", ".instrumental")
        )
    )
    profiles: list[SongProfile] = []
    for number, source in enumerate(songs, start=1):
        logger.info("song %s of %s: %s", number, len(songs), source.name)
        try:
            profiles.append(analyze_song(source, **kwargs))
        except Exception:
            logger.exception("analysis failed for %s", source.name)
    return profiles


def auto_mix(
    folder: str | Path,
    destination: Path | None = None,
    engine: DecisionEngine | None = None,
) -> tuple[list[SongProfile], list[MixPlan]]:
    """Choose the next song one at a time for the songs in ``folder``, then render.

    This is a listening check of the same rule the live DJ uses. Songs that
    have not been analyzed yet are skipped. Stems are not run.
    """
    from aidj.decision.rules_v0 import RulesV0, chain_next
    from aidj.engine.offline_render import render_mix
    from aidj.ingest.loader import compute_file_hash
    from aidj.store.database import get_profile_by_hash

    root = Path(folder).expanduser().resolve()
    profiles: list[SongProfile] = []
    for source in sorted(path for path in root.iterdir() if path.suffix.lower() in _AUDIO_SUFFIXES):
        profile = get_profile_by_hash(compute_file_hash(source))
        if profile is None:
            logger.warning("skipping %s; it has no analysis yet", source.name)
            continue
        if any(saved.song_id == profile.song_id for saved in profiles):
            continue
        profiles.append(profile)
    if len(profiles) < 2:
        raise ValueError(f"{root} does not have two analyzed songs")
    chooser = engine if engine is not None else RulesV0()
    order, plans = chain_next(chooser, profiles)
    target = destination or (settings.data_dir / "output" / "mix.wav")
    render_mix([song.song_id for song in order], plans, target)
    logger.info("wrote %s from %s songs", target, len(order))
    return order, plans


def main(argv: list[str] | None = None) -> int:
    """Analyze a file, or render a folder one song at a time."""
    parser = argparse.ArgumentParser(description="Analyze songs or render a mix.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    analyze = subparsers.add_parser("analyze", help="Analyze one file or one folder.")
    analyze.add_argument("path", type=Path)
    analyze.add_argument("--no-stems", action="store_true")
    analyze.add_argument("--force", action="store_true")
    analyze.add_argument("--backend", default="auto", choices=("auto", "clap", "mfcc"))
    analyze.add_argument("--beat-backend", default="auto", choices=("auto", "beat_this", "librosa"))
    mix = subparsers.add_parser("mix", help="Choose each next song, then render a wav.")
    mix.add_argument("folder", type=Path)
    mix.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.command == "mix":
        order, _plans = auto_mix(args.folder, args.out)
        print(f"Mixed {len(order)} songs")
        return 0
    target = args.path.expanduser().resolve()
    options = {
        "force": args.force,
        "stems": not args.no_stems,
        "embedding_backend": args.backend,
        "beat_backend": args.beat_backend,
    }
    if target.is_dir():
        profiles = analyze_folder(target, **options)
        print(f"Analyzed {len(profiles)} songs in {target}")
        if args.no_stems:
            for profile in profiles:
                _print_fast_tier(profile)
        return 0
    profile = analyze_song(target, **options)
    print(f"{target.name}")
    print(f"  id: {profile.song_id}")
    print(f"  bpm: {profile.bpm}")
    print(f"  key: {profile.key}  {profile.camelot_code}")
    print(f"  embedding: {0 if profile.embedding is None else len(profile.embedding)} values")
    if args.no_stems:
        _print_fast_tier(profile)
    return 0


def _print_fast_tier(profile: SongProfile) -> None:
    """Print the fast-tier seconds stored on ``profile``."""
    if not profile.stage_times:
        print(f"{Path(profile.file_path).name}  fast tier: cached")
        return
    print(f"{Path(profile.file_path).name}  fast tier: {fast_tier_seconds(profile):.2f}s")


def _timed(
    times: dict[str, float],
    name: str,
    profile: SongProfile,
    action: Callable[[], SongProfile],
) -> SongProfile:
    """Run one stage, store its seconds, and keep the previous profile if it fails."""
    started = time.perf_counter()
    try:
        updated = action()
    except Exception:
        logger.exception("stage %s failed", name)
        updated = profile
    times[name] = time.perf_counter() - started
    return updated


def _embed(
    profile: SongProfile,
    audio: np.ndarray,
    sample_rate: int,
    backend: str | EmbeddingBackend,
    config: Settings,
    index: VectorIndex | None,
) -> SongProfile:
    """Store the vibe vector on the profile and in the on-disk index."""
    vector = embed_song(audio, sample_rate, backend)
    stored = index if index is not None else VectorIndex(config.data_dir / "embeddings").load()
    stored.add(profile.song_id, vector)
    stored.save()
    return profile.model_copy(update={"embedding": vector.tolist()})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
