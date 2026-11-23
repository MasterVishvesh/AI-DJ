"""Render the six listening pairs and four library pairs with the move chooser.

Files are named with ``-moves`` so the earlier stem renders stay where they are.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import soundfile

from aidj.analyzer.structure import choose_play_window
from aidj.analyzer.transition_map import format_position_map
from aidj.config import settings
from aidj.decision.moves import plan_between
from aidj.engine.offline_render import render_context
from aidj.ingest.loader import compute_file_hash, load_audio
from aidj.listening import LISTENING_PAIRS
from aidj.schemas import SongProfile, TransitionType
from aidj.store.database import get_profile_by_hash, list_songs


def main(argv: list[str] | None = None) -> int:
    """Write one context file per pair and print the position map."""
    del argv
    songs = _load_named()
    destination = settings.data_dir / "output"
    destination.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for outgoing_name, incoming_name, stem in LISTENING_PAIRS:
        text = _render_named(
            songs[outgoing_name],
            songs[incoming_name],
            destination / f"{stem.replace('-stems', '')}-moves",
        )
        lines.append(text)
    library = _library_pairs(songs)
    for index, (outgoing, incoming) in enumerate(library, start=7):
        slug = f"{index:02d}_{_slug(outgoing)}-into-{_slug(incoming)}-moves"
        lines.append(_render_profile(outgoing, incoming, destination / slug))
    report = destination / "moves_8b.txt"
    report.write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    print("\n\n".join(lines))
    print(f"Report: {report}")
    return 0


def _render_named(
    outgoing: tuple[SongProfile, np.ndarray],
    incoming: tuple[SongProfile, np.ndarray],
    stem: Path,
) -> str:
    """Render one named listening pair."""
    return _render_profile(outgoing[0], incoming[0], stem, outgoing[1], incoming[1])


def _render_profile(
    outgoing: SongProfile,
    incoming: SongProfile,
    stem: Path,
    outgoing_audio: np.ndarray | None = None,
    incoming_audio: np.ndarray | None = None,
) -> str:
    """Choose the move, write the context wav, and return the position map."""
    out_audio = outgoing_audio if outgoing_audio is not None else _cached(outgoing)
    in_audio = incoming_audio if incoming_audio is not None else _cached(incoming)
    out_entry, out_exit = choose_play_window(outgoing, settings.min_played_fraction)
    in_entry, _in_exit = choose_play_window(incoming, settings.min_played_fraction)
    plan = plan_between(outgoing, incoming, out_exit.time, in_entry.time)
    context = render_context(
        outgoing,
        incoming,
        plan,
        out_audio,
        in_audio,
        settings.sample_rate,
    )
    path = stem.with_name(stem.name + "-context.wav")
    soundfile.write(path, np.asarray(context.audio.T, dtype=np.float32), settings.sample_rate)
    text = format_position_map(
        outgoing,
        incoming,
        plan,
        pre_seconds=context.pre_seconds,
        overlap_seconds=context.overlap_seconds,
        post_seconds=context.post_seconds,
    )
    peak = float(np.max(np.abs(context.audio))) if context.audio.size else 0.0
    block = f"{text}\n  peak {peak:.3f}\n  wrote {path.name}"
    print(block, flush=True)
    return block


def _library_pairs(
    named: dict[str, tuple[SongProfile, np.ndarray]],
) -> list[tuple[SongProfile, SongProfile]]:
    """Four songs the chooser treats differently from each other."""
    used = {pair[0].song_id for pair in named.values()}
    ready = [
        song
        for song in list_songs()
        if song.song_id not in used and _cache(song).is_file() and (song.grid_bpm or song.bpm)
    ]
    ready.sort(key=lambda song: song.song_id)
    picked: list[tuple[SongProfile, SongProfile]] = []
    spare: list[tuple[SongProfile, SongProfile]] = []
    seen: set[TransitionType] = set()
    used_out: set[str] = set()
    for outgoing in ready:
        if len(picked) >= 4:
            break
        for incoming in ready:
            if incoming.song_id == outgoing.song_id:
                continue
            if outgoing.duplicate_group and outgoing.duplicate_group == incoming.duplicate_group:
                continue
            plan = plan_between(outgoing, incoming, _exit(outgoing), _entry(incoming))
            pair = (outgoing, incoming)
            if plan.transition_type in seen or outgoing.song_id in used_out:
                if len(spare) < 8:
                    spare.append(pair)
                continue
            picked.append(pair)
            seen.add(plan.transition_type)
            used_out.add(outgoing.song_id)
            break
    for pair in spare:
        if len(picked) >= 4:
            break
        if pair[0].song_id in {song.song_id for song, _other in picked} and pair in picked:
            continue
        picked.append(pair)
    return picked[:4]


def _exit(profile: SongProfile) -> float:
    """A late bar, or three quarters of the song when the grid is missing."""
    if profile.grid_reliable_regions:
        return max(region.end for region in profile.grid_reliable_regions) * 0.85
    return profile.duration * 0.7 if profile.duration else 30.0


def _entry(profile: SongProfile) -> float:
    """The first reliable bar, or the start of the song."""
    if profile.grid_reliable_regions:
        return min(region.start for region in profile.grid_reliable_regions)
    return 0.0


def _load_named() -> dict[str, tuple[SongProfile, np.ndarray]]:
    """Profiles and cached audio for the six listening songs."""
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
            found[label] = (profile, _cached(profile, path))
    missing = wanted - set(found)
    if missing:
        raise FileNotFoundError(f"missing songs: {', '.join(sorted(missing))}")
    return found


def _cached(profile: SongProfile, fallback: Path | None = None) -> np.ndarray:
    """Load the normalized cache, or the original file when the cache is missing."""
    path = _cache(profile)
    source = path if path.is_file() else fallback or Path(profile.file_path)
    audio, _sr = load_audio(source, sr=settings.sample_rate, mono=False)
    return audio


def _cache(profile: SongProfile) -> Path:
    """The normalized wav for one song."""
    return settings.cache_dir / f"{profile.file_hash}.wav"


def _slug(profile: SongProfile) -> str:
    """A short file-name piece."""
    stem = Path(profile.file_path).stem
    cleaned = "".join(ch.lower() if ch.isalnum() else "-" for ch in stem)
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    return cleaned.strip("-")[:28]


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    raise SystemExit(main())
