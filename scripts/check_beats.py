"""Overlay detected beats on a song so a person can check them by ear.

A normal click marks each beat. A higher click marks each downbeat.
The command writes the tracker's beats and the refined grid as two files.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile

from aidj.analyzer.beat_grid import (
    format_faults,
    format_stability,
    refine_beat_grid,
    snap_beats_to_onsets,
)
from aidj.analyzer.beat_tracker import format_report, stored_profile, track_file
from aidj.ingest.loader import load_audio


def _add_tone(
    audio: np.ndarray,
    sample_rate: int,
    at_time: float,
    frequency: float,
    amplitude: float,
) -> None:
    """Add a short tone in place. ``audio`` is 1-D or (channels, samples)."""
    length = int(0.03 * sample_rate)
    start = int(round(at_time * sample_rate))
    frames = audio.shape[-1]
    if start >= frames or length <= 0:
        return
    end = min(start + length, frames)
    times = np.arange(end - start, dtype=np.float32) / sample_rate
    window = np.hanning(end - start).astype(np.float32)
    tone = (amplitude * np.sin(2.0 * np.pi * frequency * times) * window).astype(np.float32)
    if audio.ndim == 1:
        audio[start:end] += tone
        return
    audio[:, start:end] += tone


def overlay_clicks(
    audio: np.ndarray,
    sample_rate: int,
    beat_times: list[float],
    downbeat_times: list[float],
) -> np.ndarray:
    """Return a copy of ``audio`` with beat and downbeat clicks mixed in."""
    mixed = np.array(audio, dtype=np.float32, copy=True)
    downbeats = set(np.round(downbeat_times, 3))
    for beat_time in beat_times:
        if round(beat_time, 3) in downbeats:
            continue
        _add_tone(mixed, sample_rate, beat_time, frequency=1000.0, amplitude=0.35)
    for beat_time in downbeat_times:
        _add_tone(mixed, sample_rate, beat_time, frequency=2500.0, amplitude=0.55)
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak > 0.98:
        mixed *= 0.98 / peak
    return mixed


def main(argv: list[str] | None = None) -> int:
    """Analyze one file, print the tempo, and write raw and grid click tracks."""
    parser = argparse.ArgumentParser(description="Write a beat click track over a song.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--backend", default="auto", choices=("auto", "beat_this", "librosa"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--snap",
        action="store_true",
        help="Compare beats snapped to onsets within 20 ms. Does not replace the click files.",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Run Beat This! on the normalized cache. The default reads stored beats.",
    )
    parser.add_argument(
        "--extrapolate",
        action="store_true",
        help="Also write a click track of the constant-tempo grid across the whole song.",
    )
    args = parser.parse_args(argv)
    source = args.file.expanduser().resolve()
    audio, sample_rate = load_audio(source, sr=44100, mono=False)
    frames = audio.shape[-1] if audio.ndim == 2 else audio.shape[0]
    duration = frames / sample_rate
    if args.recompute:
        profile, _, _ = track_file(source, backend=args.backend)
        print("Recomputed on the normalized cache. Stored beats were not replaced.")
    else:
        profile = stored_profile(source)
        if profile is None:
            print("No stored beats. Re-run with --recompute.")
            return 1
        print("Using stored beats.")
    raw_output = args.out or source.with_name(f"{source.stem}.beat-check.wav")
    _write_clicks(audio, sample_rate, profile.beat_times, profile.downbeat_times, raw_output)
    fit = refine_beat_grid(profile.beat_times, duration)
    grid_times = fit.grid_times(0.0, duration)
    grid_downbeats = _grid_downbeats(grid_times, profile.downbeat_times)
    grid_output = source.with_name(f"{source.stem}.grid-check.wav")
    if grid_times:
        _write_clicks(audio, sample_rate, grid_times, grid_downbeats, grid_output)
    print(format_report(profile))
    print(
        f"grid bpm {fit.grid_bpm}  offset {fit.grid_offset}  "
        f"residual {fit.grid_residual_ms} ms  stable {fit.tempo_stable}"
    )
    print("\n".join(format_faults(source.name, fit)))
    print("\n".join(format_stability(source.name, fit)))
    print("Largest disagreements between the tracker and the grid:")
    for line in _disagreement_lines(profile.beat_times, grid_times):
        print(line)
    if args.extrapolate:
        extra = source.with_name(f"{source.stem}.grid-extrapolated.wav")
        _write_clicks(audio, sample_rate, grid_times, grid_downbeats, extra)
        print(
            f"Constant tempo {fit.grid_bpm} BPM from 0 to {duration:.1f}s. Wrote {extra}"
        )
    if args.snap:
        _print_snap(audio, sample_rate, profile.beat_times, duration)
    print(f"Wrote {raw_output}")
    if grid_times:
        print(f"Wrote {grid_output}")
    return 0


def _write_clicks(
    audio: np.ndarray,
    sample_rate: int,
    beat_times: list[float],
    downbeat_times: list[float],
    output: Path,
) -> None:
    """Write one click overlay next to the song."""
    mixed = overlay_clicks(audio, sample_rate, beat_times, downbeat_times)
    interleaved = mixed.T if mixed.ndim == 2 else mixed
    soundfile.write(output, np.asarray(interleaved, dtype=np.float32), sample_rate)


def _grid_downbeats(grid_times: list[float], downbeat_times: list[float]) -> list[float]:
    """Keep the tracker's downbeat phase on the fitted grid."""
    if not grid_times or not downbeat_times:
        return []
    grid = np.asarray(grid_times, dtype=float)
    phases = [int(np.argmin(np.abs(grid - beat))) % 4 for beat in downbeat_times]
    phase = max(set(phases), key=phases.count)
    return [beat for index, beat in enumerate(grid_times) if index % 4 == phase]


def _disagreement_lines(beat_times: list[float], grid_times: list[float]) -> list[str]:
    """The tracker beats that sit farthest from the fitted grid."""
    if not beat_times or not grid_times:
        return ["  no grid"]
    grid = np.asarray(grid_times, dtype=float)
    ranked: list[tuple[float, float, float]] = []
    for beat in beat_times:
        nearest = float(grid[int(np.argmin(np.abs(grid - beat)))])
        delta_ms = (beat - nearest) * 1000.0
        ranked.append((abs(delta_ms), beat, delta_ms))
    ranked.sort(reverse=True)
    return [f"  {beat:.2f}s  {delta:+.1f} ms" for _size, beat, delta in ranked[:8]]


def _print_snap(
    audio: np.ndarray,
    sample_rate: int,
    beat_times: list[float],
    duration: float,
) -> None:
    """Print how far beats move when snapped to an onset, and the grid that follows."""
    snapped, moved = snap_beats_to_onsets(audio, sample_rate, beat_times)
    shifts = np.abs(np.asarray(moved, dtype=float))
    before = refine_beat_grid(beat_times, duration)
    after = refine_beat_grid(snapped, duration)
    print(
        "Onset snap within 20 ms: "
        f"median {float(np.median(shifts)):.1f} ms, "
        f"max {float(np.max(shifts)):.1f} ms"
    )
    print(f"  grid bpm without snap {before.grid_bpm}")
    print(f"  grid bpm with snap {after.grid_bpm}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
