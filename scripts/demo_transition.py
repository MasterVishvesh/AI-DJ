"""Render real transitions so they can be listened to.

Uses the stored analysis. Stem files are used only when they already exist.
A song with no local tempo map is analyzed on the fast tier first, without Demucs.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import soundfile

from aidj.analyzer.local_tempo import build_local_tempo_map, get_local_tempo, reliable_regions
from aidj.analyzer.structure import choose_play_window
from aidj.analyzer.transition import build_mix_plan
from aidj.config import settings
from aidj.engine.offline_render import render_transition
from aidj.ingest.loader import compute_file_hash, load_audio
from aidj.schemas import SongProfile
from aidj.store.database import get_profile_by_hash, save_profile

_PAIRS = (
    ("SOLID BODY", "UDI UDI", "01_solid_into_udi.wav"),
    ("Hero Honda", "SOLID BODY", "02_hero_into_solid.wav"),
    ("Fortuner", "Gori Nache", "03_fortuner_into_gori.wav"),
    ("52 GAJ", "SOLID BODY", "04_52gaj_into_solid.wav"),
    ("Fortuner", "Hero Honda", "05_fortuner_into_hero.wav"),
    ("SOLID BODY", "Abhi Toh Party", "06_solid_into_abhi.wav"),
)


def main(argv: list[str] | None = None) -> int:
    """Write one wav per pair into data/output and print the transition."""
    folder = Path(argv[1] if argv and len(argv) > 1 else "data/raw_tracks/New folder")
    songs = _load_songs(folder)
    if not songs:
        print(f"No analyzed songs in {folder}")
        return 1
    destination = settings.data_dir / "output"
    destination.mkdir(parents=True, exist_ok=True)
    failed = False
    for outgoing_name, incoming_name, filename in _PAIRS:
        outgoing = _find(songs, outgoing_name)
        incoming = _find(songs, incoming_name)
        if outgoing is None or incoming is None:
            print(f"Missing {outgoing_name} or {incoming_name}")
            return 1
        if not _render_pair(outgoing, incoming, destination / filename):
            failed = True
    return 1 if failed else 0


def _render_pair(
    outgoing: tuple[SongProfile, np.ndarray],
    incoming: tuple[SongProfile, np.ndarray],
    destination: Path,
) -> bool:
    """Build the plan from the chain cues and write the overlap plus any glide."""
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
    )
    audio = render_transition(
        out_profile,
        in_profile,
        plan,
        out_audio,
        in_audio,
        settings.sample_rate,
    )
    soundfile.write(destination, np.asarray(audio.T, dtype=np.float32), settings.sample_rate)
    ratio = plan.tempo_ratio if plan.tempo_ratio is not None else 1.0
    a_point = plan.a_exit or out_exit.time
    if plan.a_overlap_start is not None and plan.a_exit is not None:
        a_point = (plan.a_overlap_start + plan.a_exit) / 2.0
    a_bpm = _local_bpm(out_profile, a_point)
    b_bpm = _local_bpm(in_profile, plan.b_entry or in_entry.time)
    overlap_seconds = 0.0
    if plan.a_exit is not None and plan.a_overlap_start is not None:
        overlap_seconds = plan.a_exit - plan.a_overlap_start
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    percent = abs(ratio - 1.0) * 100.0
    warning = "  WARNING over 12 percent" if percent > 12.0 else ""
    print(
        f"{Path(out_profile.file_path).name} -> {Path(in_profile.file_path).name}\n"
        f"  local BPM {a_bpm:.2f} -> {b_bpm:.2f}  ratio {ratio:.4f} "
        f"({plan.tempo_strategy.value}){warning}\n"
        f"  A_exit {plan.a_exit:.2f}s  B_entry {plan.b_entry:.2f}s  "
        f"{plan.overlap_bars} bars  {overlap_seconds:.2f}s  beatmatch {plan.beatmatch_ok}\n"
        f"  {_vocal_note(plan)}  glide {plan.glide_bars} bars\n"
        f"  played {Path(out_profile.file_path).stem} "
        f"{_played(out_profile, out_entry.time, out_exit.time):.2f}  "
        f"{Path(in_profile.file_path).stem} "
        f"{_played(in_profile, in_entry.time, in_exit.time):.2f}\n"
        f"  peak {peak:.3f}  wrote {destination}"
    )
    return bool(plan.beatmatch_ok) and peak < 1.0


def _local_bpm(profile: SongProfile, time: float) -> float:
    """Local tempo at ``time``, or just before it when the cue sits on a segment edge."""
    tempo = get_local_tempo(profile, time)
    if tempo is None and time > 0:
        tempo = get_local_tempo(profile, max(time - 0.25, 0.0))
    if tempo is None and profile.grid_bpm:
        return float(profile.grid_bpm)
    return float(tempo or 0.0)


def _vocal_note(plan: object) -> str:
    """What the vocal-aware path did for this plan."""
    notes: list[str] = []
    if getattr(plan, "fade_outgoing_vocals", False):
        notes.append("vocal fade")
    if getattr(plan, "incoming_vocal_fraction", 0.0) > 0:
        notes.append("instrumental entry")
    if getattr(plan, "lowpass_outgoing", False):
        notes.append("low-pass fade")
    return ", ".join(notes) if notes else "no vocal change"


def _played(profile: SongProfile, entry: float, exit_time: float) -> float:
    """Fraction of the song between its chain entrance and its chain exit."""
    if profile.duration <= 0:
        return 0.0
    return (exit_time - entry) / profile.duration


def _load_songs(folder: Path) -> list[tuple[SongProfile, np.ndarray]]:
    """Stored profiles plus the cached mix for the songs the pairs name."""
    loaded: list[tuple[SongProfile, np.ndarray]] = []
    seen: set[str] = set()
    for path in _audio_files(folder):
        if not _is_wanted(path):
            continue
        profile = _ensure_tempo_map(path)
        if profile is None or not profile.beat_times or profile.file_hash in seen:
            continue
        seen.add(profile.file_hash)
        cache = settings.cache_dir / f"{profile.file_hash}.wav"
        source = cache if cache.is_file() else path
        audio, _sr = load_audio(source, sr=settings.sample_rate, mono=False)
        loaded.append((profile, audio))
    return loaded


def _is_wanted(path: Path) -> bool:
    """True when this file is one of the songs in the listening pairs."""
    name = path.name.lower()
    return any(song.lower() in name for _pair in _PAIRS for song in _pair[:2])


def _audio_files(folder: Path) -> list[Path]:
    """Mp3s in the requested folder and in the raw-tracks root."""
    folders = [folder]
    if settings.raw_tracks_dir.is_dir() and settings.raw_tracks_dir.resolve() != folder.resolve():
        folders.append(settings.raw_tracks_dir)
    found: list[Path] = []
    for root in folders:
        found.extend(path for path in sorted(root.glob("*.mp3")) if path.is_file())
    return found


def _ensure_tempo_map(path: Path) -> SongProfile | None:
    """Return a profile that has a local tempo map, running the fast tier if needed."""
    from aidj.analyzer.beat_tracker import track_file
    from aidj.analyzer.structure import analyze_structure
    from aidj.pipeline import analyze_song

    profile = get_profile_by_hash(compute_file_hash(path))
    audio = None
    sample_rate = settings.sample_rate
    if profile is None or not profile.embedding:
        profile = analyze_song(path, stems=False)
    if profile is None or not profile.beat_times:
        profile, audio, sample_rate = track_file(path, "auto", settings)
        save_profile(profile)
    if not profile.local_tempo_map and profile.beat_times:
        segments = build_local_tempo_map(profile.beat_times)
        profile = profile.model_copy(
            update={
                "local_tempo_map": segments,
                "grid_reliable_regions": reliable_regions(profile.beat_times, segments),
            }
        )
        save_profile(profile)
    if profile.beat_times and not profile.phrase_boundaries:
        if audio is None:
            cache = settings.cache_dir / f"{profile.file_hash}.wav"
            source = cache if cache.is_file() else path
            audio, sample_rate = load_audio(source, sr=settings.sample_rate, mono=False)
        profile = analyze_structure(audio, sample_rate, profile)
        save_profile(profile)
    return profile


def _find(
    songs: list[tuple[SongProfile, np.ndarray]],
    name: str,
) -> tuple[SongProfile, np.ndarray] | None:
    """The song whose file name contains ``name``."""
    for profile, audio in songs:
        if name.lower() in Path(profile.file_path).name.lower():
            return profile, audio
    return None


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    raise SystemExit(main(sys.argv))
