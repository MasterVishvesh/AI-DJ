"""The demo playlist only keeps songs with a strong, usable grid."""

from __future__ import annotations

from aidj.schemas import SongProfile
from scripts.make_curated_playlist import select_curated


def _song(index: int, bpm: float, quality: float, usable: bool) -> SongProfile:
    """One candidate. The embedding is its own axis so neighbours stay apart."""
    vector = [1.0 if slot == index else 0.0 for slot in range(8)]
    return SongProfile(
        song_id=f"demo-{index}",
        file_path=f"demo-{index}.wav",
        file_hash=f"demo-{index}",
        bpm=bpm,
        grid_bpm=bpm,
        beat_quality=quality,
        has_usable_grid=usable,
        embedding=vector,
        status="ready_fast",
    )


def test_the_curated_list_rejects_a_weak_grid() -> None:
    """Beat quality under 0.8, or an unusable grid, stays off the demo."""
    songs = [_song(index, 108.0 + index, 0.9, True) for index in range(6)]
    songs.append(_song(6, 128.0, 0.4, True))
    songs.append(_song(7, 140.0, 0.95, False))
    chosen = select_curated(songs, minimum=1, maximum=30)
    assert all((song.beat_quality or 0) >= 0.8 and song.has_usable_grid for song in chosen)
    assert {song.song_id for song in chosen} == {f"demo-{index}" for index in range(6)}
