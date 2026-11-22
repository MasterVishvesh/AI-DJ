"""Write a 30-second context and a full chain for each listening transition.

The overlap inside these files uses the vocal-aware plan. ``--ticks`` adds a
very quiet click at the start and end of the overlap.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import soundfile

from aidj.analyzer.structure import choose_play_window
from aidj.analyzer.transition import build_mix_plan
from aidj.analyzer.transition_map import format_position_map
from aidj.config import settings
from aidj.engine.offline_render import render_context, render_full_chain
from aidj.ingest.loader import compute_file_hash, load_audio
from aidj.listening import LISTENING_PAIRS
from aidj.schemas import SongProfile
from aidj.store.database import get_profile_by_hash


def main(argv: list[str] | None = None) -> int:
    """Render the six context files and the six full-chain files."""
    parser = argparse.ArgumentParser(description="Render transition context and full chains.")
    parser.add_argument(
        "--ticks",
        action="store_true",
        help="Add a very quiet tick at the overlap start and end.",
    )
    args = parser.parse_args(argv)
    songs = _load_pairs()
    destination = settings.data_dir / "output"
    destination.mkdir(parents=True, exist_ok=True)
    for outgoing_name, incoming_name, stem in LISTENING_PAIRS:
        outgoing = songs[outgoing_name]
        incoming = songs[incoming_name]
        _render_one(outgoing, incoming, destination / stem, ticks=args.ticks)
    return 0


def _render_one(
    outgoing: tuple[SongProfile, np.ndarray],
    incoming: tuple[SongProfile, np.ndarray],
    stem: Path,
    *,
    ticks: bool,
) -> None:
    """Write ``stem-context.wav`` and ``stem-fullchain.flac`` and print the map."""
    out_profile, out_audio = outgoing
    in_profile, in_audio = incoming
    out_entry, out_exit = choose_play_window(out_profile, settings.min_played_fraction)
    in_entry, in_exit = choose_play_window(in_profile, settings.min_played_fraction)
    plan = build_mix_plan(
        out_profile,
        in_profile,
        out_exit.time,
        in_entry.time,
        beatmatch_a=out_exit.beatmatch_ok,
        beatmatch_b=in_entry.beatmatch_ok,
        overlap_bars=4,
        a_entry=out_entry.time,
    )
    context = render_context(
        out_profile,
        in_profile,
        plan,
        out_audio,
        in_audio,
        settings.sample_rate,
        ticks=ticks,
    )
    context_path = stem.with_name(stem.name + "-context.wav")
    _write_wav(context_path, context.audio)
    b_stop = in_exit.time if in_exit.beatmatch_ok else in_profile.duration
    full = render_full_chain(
        out_profile,
        in_profile,
        plan,
        out_audio,
        in_audio,
        settings.sample_rate,
        a_entry=out_entry.time,
        b_stop=b_stop,
        ticks=ticks,
    )
    full_path = stem.with_name(stem.name + "-fullchain.flac")
    _write_flac(full_path, full.audio)
    print(
        format_position_map(
            out_profile,
            in_profile,
            plan,
            pre_seconds=context.pre_seconds,
            overlap_seconds=context.overlap_seconds,
            post_seconds=context.post_seconds,
        ),
        flush=True,
    )
    print(f"  wrote {context_path.name} and {full_path.name}", flush=True)


def _write_wav(path: Path, audio: np.ndarray) -> None:
    """Write channel-first audio as wav."""
    soundfile.write(path, np.asarray(audio.T, dtype=np.float32), settings.sample_rate)


def _write_flac(path: Path, audio: np.ndarray) -> None:
    """Write channel-first audio as 16-bit flac."""
    soundfile.write(
        path,
        np.asarray(audio.T, dtype=np.float32),
        settings.sample_rate,
        format="FLAC",
        subtype="PCM_16",
    )


def _load_pairs() -> dict[str, tuple[SongProfile, np.ndarray]]:
    """Profiles and cached audio for the songs named by the listening pairs."""
    wanted = {name for pair in LISTENING_PAIRS for name in pair[:2]}
    found: dict[str, tuple[SongProfile, np.ndarray]] = {}
    folders = [settings.raw_tracks_dir / "New folder", settings.raw_tracks_dir]
    for folder in folders:
        if not folder.is_dir():
            continue
        for path in folder.glob("*.mp3"):
            label = next((name for name in wanted if name.lower() in path.name.lower()), None)
            if label is None or label in found:
                continue
            profile = get_profile_by_hash(compute_file_hash(path))
            if profile is None:
                continue
            cache = settings.cache_dir / f"{profile.file_hash}.wav"
            source = cache if cache.is_file() else path
            audio, _sr = load_audio(source, sr=settings.sample_rate, mono=False)
            found[label] = (profile, audio)
    missing = wanted - set(found)
    if missing:
        raise FileNotFoundError(f"missing songs: {', '.join(sorted(missing))}")
    return found


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    raise SystemExit(main())
