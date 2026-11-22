"""Write 30-second clips around the proposed takeover and end for ten songs.

The clips use the current default start rule. They are for annotation.
Nothing in this script changes a rule.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import soundfile

from aidj.analyzer.window_options import window_options
from aidj.config import settings
from aidj.schemas import SongProfile
from aidj.store.database import list_songs

_PACK = (
    ("high-heels", "HIGH HEELS OFFICIAL", "Punjabi", True),
    ("laal-peeli", "Laal Peeli Akhiyaan", "Bollywood romantic", True),
    ("chikni-chameli", "Chikni Chameli", "Bollywood", True),
    ("suthri-si-chhori", "Suthri Si Chhori", "Haryanvi", True),
    ("amplifier", "Amplifier", "English", False),
    ("jalebi-baby", "Jalebi Baby", "English", False),
    ("dilruba", "Dilruba", "romantic", False),
    ("bolo-ta-ra-ra", "Bolo Ta Ra Ra", "Punjabi", False),
    ("lambi-lambi-chhori", "Lambi Lambi Chhori", "Haryanvi", False),
    ("london-thumakda", "London Thumakda", "Bollywood", False),
)
_HALF = 15.0
_TICK_SECONDS = 0.02
_TICK_HZ = 880.0
_TICK_LEVEL = 0.05


def main() -> int:
    """Write the clips and proposals.csv. Returns 1 when a song has no window."""
    songs = list(list_songs())
    folder = settings.data_dir / "output" / "annotation_pack"
    folder.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    missing: list[str] = []
    for slug, needle, style, _expect_holdout in _PACK:
        profile = _find(songs, needle)
        if profile is None:
            missing.append(needle)
            continue
        windows = window_options(profile)
        if not windows or not windows[0].end_candidates:
            missing.append(needle)
            continue
        window = windows[0]
        end = float(window.end_candidates[0])
        start_name = f"{slug}-start.wav"
        end_name = f"{slug}-end.wav"
        _clip(profile, window.main_start, folder / start_name)
        _clip(profile, end, folder / end_name)
        rows.append(
            {
                "song": Path(profile.file_path).name,
                "holdout": "yes" if profile.holdout else "no",
                "style": style,
                "entry_point": f"{window.entry_point:.2f}",
                "main_start": f"{window.main_start:.2f}",
                "end": f"{end:.2f}",
                "rule": settings.main_start_rule,
                "start_wav": start_name,
                "end_wav": end_name,
            }
        )
        print(f"{slug}  takeover {window.main_start:.2f}  end {end:.2f}  holdout {profile.holdout}")
    path = folder / "proposals.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "song",
                "holdout",
                "style",
                "entry_point",
                "main_start",
                "end",
                "rule",
                "start_wav",
                "end_wav",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} songs to {path}")
    if missing:
        print("missing: " + ", ".join(missing))
        return 1
    return 0


def _find(songs: list[SongProfile], needle: str) -> SongProfile | None:
    """The song whose file name contains ``needle``."""
    hits = [song for song in songs if needle.lower() in Path(song.file_path).name.lower()]
    if len(hits) != 1:
        return None
    return hits[0]


def _clip(profile: SongProfile, cue: float, path: Path) -> None:
    """15 seconds each side of ``cue``, with a quiet tick on the cue."""
    source = settings.cache_dir / f"{profile.file_hash}.wav"
    info = soundfile.info(source)
    begin = max(0.0, cue - _HALF)
    finish = min(float(info.duration), cue + _HALF)
    audio, rate = soundfile.read(
        source,
        start=int(round(begin * info.samplerate)),
        stop=int(round(finish * info.samplerate)),
        dtype="float32",
        always_2d=True,
    )
    mono = np.mean(audio, axis=1).astype(np.float32)
    at = int(round((cue - begin) * rate))
    count = max(1, int(round(_TICK_SECONDS * rate)))
    count = min(count, mono.shape[0] - at) if at < mono.shape[0] else 0
    if count > 0:
        times = np.arange(count, dtype=np.float32) / rate
        window = np.hanning(count).astype(np.float32)
        tick = (_TICK_LEVEL * np.sin(2.0 * np.pi * _TICK_HZ * times) * window).astype(np.float32)
        mono[at : at + count] += tick
    mono = np.clip(mono, -1.0, 1.0)
    soundfile.write(path, mono, rate)


if __name__ == "__main__":
    sys.exit(main())
