"""Write a demo playlist of songs with a strong grid, grouped by tempo.

The list is 20 to 30 songs when the library has that many. Each one has
beat quality of at least 0.8 and a usable grid.
"""

from __future__ import annotations

import sys
from pathlib import Path

from aidj.decision.rules_v0 import _ready
from aidj.schemas import SongProfile
from aidj.store.database import list_songs

_BANDS = ((100.0, 115.0), (120.0, 135.0), (135.0, 150.0))
_QUALITY = 0.8


def select_curated(
    songs: list[SongProfile],
    *,
    minimum: int = 20,
    maximum: int = 30,
) -> list[SongProfile]:
    """Songs that meet the demo bar, mixed across tempo bands."""
    usable = [song for song in songs if _demo_song(song)]
    buckets: list[list[SongProfile]] = [[] for _band in _BANDS]
    for song in usable:
        bpm = float(song.grid_bpm or song.bpm or 0.0)
        for index, (low, high) in enumerate(_BANDS):
            if low <= bpm <= high:
                buckets[index].append(song)
                break
    chosen: list[SongProfile] = []
    seen: set[str] = set()
    while len(chosen) < maximum:
        grew = False
        for bucket in buckets:
            if not bucket or len(chosen) >= maximum:
                continue
            song = bucket.pop(0)
            if song.song_id in seen or _too_close(song, chosen):
                continue
            seen.add(song.song_id)
            chosen.append(song)
            grew = True
        if not grew:
            break
    if len(chosen) < minimum:
        for song in usable:
            if song.song_id in seen or len(chosen) >= maximum:
                continue
            seen.add(song.song_id)
            chosen.append(song)
    return chosen[:maximum]


def write_m3u(songs: list[SongProfile], path: Path) -> None:
    """One absolute path per line, with an m3u header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["#EXTM3U"]
    for song in songs:
        lines.append(str(Path(song.file_path)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _demo_song(song: SongProfile) -> bool:
    """A strong grid and a tempo that was actually measured."""
    quality = 0.0 if song.beat_quality is None else float(song.beat_quality)
    bpm = song.grid_bpm or song.bpm or 0.0
    return quality >= _QUALITY and song.has_usable_grid and bpm > 0 and _ready(song)


def _too_close(song: SongProfile, chosen: list[SongProfile]) -> bool:
    """True when this song's embedding sits on top of one already chosen."""
    if not song.embedding:
        return False
    for other in chosen[-3:]:
        if not other.embedding or len(other.embedding) != len(song.embedding):
            continue
        if _cosine(song.embedding, other.embedding) >= 0.98:
            return True
    return False


def _cosine(left: list[float], right: list[float]) -> float:
    """Cosine similarity. Zero when either vector is empty."""
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    left_norm = sum(value * value for value in left) ** 0.5
    right_norm = sum(value * value for value in right) ** 0.5
    if left_norm <= 1e-9 or right_norm <= 1e-9:
        return 0.0
    return dot / (left_norm * right_norm)


def main() -> int:
    """Write ``data/output/demo.m3u`` and print BPM, key confidence, and beat quality."""
    sys.stdout.reconfigure(encoding="utf-8")
    chosen = select_curated([song for song in list_songs() if _ready(song)])
    path = Path("data/output/demo.m3u")
    write_m3u(chosen, path)
    print(f"{len(chosen)} songs  {path}")
    for song in chosen:
        bpm = song.grid_bpm or song.bpm or 0.0
        key = 0.0 if song.key_confidence is None else song.key_confidence
        quality = 0.0 if song.beat_quality is None else song.beat_quality
        print(f"{bpm:6.1f}  key {key:.2f}  beat {quality:.2f}  {Path(song.file_path).name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
