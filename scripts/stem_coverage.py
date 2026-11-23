"""Print the stem job size, convert WAV stems to FLAC, and check the vocal estimate.

This does not run Demucs. Songs that still need stems are separated later,
while a set is playing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile

from aidj.analyzer.stems import compute_vocal_activity, convert_wav_stems
from aidj.analyzer.vocal_estimate import (
    ESTIMATE_F1,
    estimate_vocal_activity,
    frame_scores,
    macro_f1,
    save_acceptance,
    vocal_mode,
)
from aidj.config import settings
from aidj.schemas import SongProfile
from aidj.session.dryrun import library_from_playlist, plan_minutes
from aidj.session.stem_queue import library_estimate, stems_ready
from aidj.store.database import save_profile


def main() -> None:
    """Estimate the job, convert finished WAVs, then count vocal handling."""
    sys.stdout.reconfigure(encoding="utf-8")
    songs = library_from_playlist(settings.raw_tracks_dir)
    summary = library_estimate(songs)
    print(
        f"stem job: {int(summary['missing'])} of {int(summary['songs'])} songs still need stems, "
        f"about {summary['hours']:.1f} hours and {summary['gigabytes']:.1f} GB of FLAC"
    )
    converted = _convert_existing()
    print(f"converted {converted} stem folders from wav to flac")
    songs = [_retarget(song) for song in songs]
    truth, guess, compared = _compare(songs)
    accepted = False
    payload: dict[str, object]
    if not truth:
        payload = {"accepted": False, "songs": 0, "reason": "no stem songs to compare"}
        print("vocal estimate was not checked: no songs with stem vocals to compare")
        print("the estimate will not be used")
    else:
        scores = frame_scores(truth, guess)
        score = macro_f1(scores)
        accepted = score >= ESTIMATE_F1
        payload = {
            "accepted": accepted,
            "songs": compared,
            "frames": len(truth),
            "f1": score,
            "on": scores["on"],
            "off": scores["off"],
        }
        print(
            f"vocal estimate on {compared} songs, {len(truth)} frames of 0.5 s: "
            f"on P {scores['on']['precision']:.2f} R {scores['on']['recall']:.2f} "
            f"F1 {scores['on']['f1']:.2f}; "
            f"off P {scores['off']['precision']:.2f} R {scores['off']['recall']:.2f} "
            f"F1 {scores['off']['f1']:.2f}; macro F1 {score:.2f}"
        )
        if accepted:
            print("macro F1 is at least 0.7, so songs without stems can use the estimate")
        else:
            print("macro F1 is under 0.7, so the estimate will not be used")
    save_acceptance(payload)
    stored = _store_estimates(songs) if accepted else 0
    if accepted:
        print(f"stored a vocal estimate for {stored} songs")
    fresh = library_from_playlist(settings.raw_tracks_dir)
    _report(fresh)


def _convert_existing() -> int:
    """Turn every stored WAV stem into FLAC after a round-trip check."""
    if not settings.stems_dir.is_dir():
        return 0
    converted = 0
    for folder in sorted(settings.stems_dir.iterdir()):
        if not folder.is_dir() or not any(folder.glob("*.wav")):
            continue
        written = convert_wav_stems(folder)
        if written:
            converted += 1
            print(f"flac {folder.name}: {len(written)} files")
    return converted


def _retarget(song: SongProfile) -> SongProfile:
    """Point stem paths at the FLAC when the WAV has been removed."""
    paths: dict[str, str] = {}
    changed = False
    for name, value in song.stem_paths.items():
        path = Path(value)
        flac = path.with_suffix(".flac")
        if path.suffix.lower() == ".wav" and not path.is_file() and flac.is_file():
            paths[name] = str(flac)
            changed = True
        else:
            paths[name] = value
    if not changed:
        return song
    updated = song.model_copy(update={"stem_paths": paths, "vocal_estimated": False})
    save_profile(updated)
    return updated


def _compare(songs: list[SongProfile]) -> tuple[list[float], list[float], int]:
    """Stack stem activity and the stereo estimate for every song that has both."""
    truth: list[float] = []
    guess: list[float] = []
    compared = 0
    for song in songs:
        reference = _stem_activity(song)
        if not reference:
            continue
        audio = _load_mix(song)
        if audio is None:
            continue
        samples, sample_rate = audio
        estimated = estimate_vocal_activity(samples, sample_rate)
        width = min(len(reference), len(estimated))
        if width == 0:
            continue
        truth.extend(reference[:width])
        guess.extend(estimated[:width])
        compared += 1
        print(f"compared {Path(song.file_path).name}")
    return truth, guess, compared


def _stem_activity(song: SongProfile) -> list[float]:
    """Stem-measured vocal activity. An old estimate is not the reference."""
    if not stems_ready(song) and not _vocal_file(song):
        return []
    if song.vocal_activity and not song.vocal_estimated:
        return list(song.vocal_activity)
    vocal = _vocal_file(song)
    if vocal is None:
        return []
    audio, sample_rate = soundfile.read(vocal, always_2d=True)
    return compute_vocal_activity(np.asarray(audio).T, int(sample_rate))


def _vocal_file(song: SongProfile) -> Path | None:
    """The vocal stem, preferring the path stored on the profile."""
    stored = song.stem_paths.get("vocals")
    if stored and Path(stored).is_file():
        return Path(stored)
    for folder in (settings.stems_dir / song.song_id, settings.stems_dir / song.file_hash):
        for name in ("vocals.flac", "vocals.wav"):
            path = folder / name
            if path.is_file():
                return path
    return None


def _load_mix(song: SongProfile) -> tuple[np.ndarray, int] | None:
    """The cached mix when it exists, otherwise the source file."""
    cache = settings.cache_dir / f"{song.file_hash}.wav"
    path = cache if cache.is_file() else Path(song.file_path)
    try:
        audio, sample_rate = soundfile.read(path, always_2d=True)
    except Exception:
        return None
    return np.asarray(audio), int(sample_rate)


def _store_estimates(songs: list[SongProfile]) -> int:
    """Save the stereo estimate for songs that do not have stems."""
    stored = 0
    for song in songs:
        if stems_ready(song) or _vocal_file(song) is not None:
            continue
        audio = _load_mix(song)
        if audio is None:
            continue
        samples, sample_rate = audio
        activity = estimate_vocal_activity(samples, sample_rate)
        if not activity:
            continue
        save_profile(
            song.model_copy(update={"vocal_activity": activity, "vocal_estimated": True})
        )
        stored += 1
        print(f"estimate {stored}: {Path(song.file_path).name}")
    return stored


def _report(songs: list[SongProfile]) -> None:
    """How many songs have stems, an estimate, or neither, and which joins used each."""
    stems = 0
    estimate = 0
    neither = 0
    for song in songs:
        if stems_ready(song) or _vocal_file(song) is not None:
            stems += 1
        elif song.vocal_estimated and vocal_mode(song) == "estimate":
            estimate += 1
        else:
            neither += 1
    plays = plan_minutes(songs, minutes=20, seed=8)
    joins = {"stems": 0, "estimate": 0, "none": 0}
    for play in plays[1:]:
        kind = play.vocal_mode if play.vocal_mode in joins else "none"
        joins[kind] += 1
    print(f"songs with stems: {stems}")
    print(f"songs with an estimate: {estimate}")
    print(f"songs with neither: {neither}")
    print(
        "20-minute joins: "
        f"stems {joins['stems']}, estimate {joins['estimate']}, neither {joins['none']}"
    )


if __name__ == "__main__":
    main()
