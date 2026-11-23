"""Duplicate grouping, beat quality, labels, and the hold-out split."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from aidj.analyzer.dataset import (
    assign_holdout,
    beat_quality_score,
    group_duplicates,
    has_usable_grid,
    reliable_share,
    sync_labels,
)
from aidj.decision.rules_v0 import profiles_for_fitting
from aidj.pipeline import pending_fast_stages
from aidj.schemas import SongProfile, TimeSpan


def test_a_clean_grid_scores_higher_than_a_doubled_one() -> None:
    """Reliable beats score above 0.8. Thirty seconds is still under 16 bars."""
    clean = _song("clean", _regular_beats(), residual_ms=5.0, regions=[(0.0, 30.0)])
    clean_score = beat_quality_score(clean)
    assert clean_score > 0.8
    assert has_usable_grid(clean) is False

    doubled = _song("doubled", _doubled_beats(), residual_ms=40.0, regions=[])
    doubled_score = beat_quality_score(doubled)
    assert doubled_score < clean_score
    assert doubled_score < 0.6
    assert has_usable_grid(doubled) is False

    empty = _song("empty", [], residual_ms=None, regions=[])
    assert beat_quality_score(empty) == 0.0


def test_usable_grid_needs_share_and_one_long_stretch() -> None:
    """A 0.6 share qualifies only together with one stretch of 16 bars."""
    shared = _song("shared", _regular_beats(), duration=100.0, regions=[(0.0, 60.0)])
    assert has_usable_grid(shared)

    short_share = _song("short-share", _regular_beats(), duration=100.0, regions=[(0.0, 60.0)])
    short_share = short_share.model_copy(
        update={"grid_reliable_regions": [TimeSpan(start=0.0, end=8.0)]}
    )
    assert reliable_share(short_share) < 0.6 or has_usable_grid(short_share) is False

    share_only = _song("share-only", _regular_beats(), duration=40.0, regions=[(0.0, 24.0)])
    assert reliable_share(share_only) >= 0.6
    assert has_usable_grid(share_only) is False

    two_short_of_share = _song(
        "two",
        _regular_beats(),
        duration=200.0,
        regions=[(0.0, 32.0), (100.0, 132.0)],
    )
    assert has_usable_grid(two_short_of_share) is False


def test_near_duplicates_pick_one_canonical_song() -> None:
    """Same embedding, duration, and tempo form one group. A different tempo stays out."""
    vector = _unit(np.ones(8))
    other = _unit(np.arange(1, 9, dtype=np.float64))
    old = _song("old", [], embedding=vector, duration=180.0, bpm=120.0)
    old = old.model_copy(update={"stem_paths": {"vocals": "vocals.wav"}})
    fresh = _song("fresh", [], embedding=vector, duration=181.0, bpm=120.5)
    other_tempo = _song("tempo", [], embedding=vector, duration=180.5, bpm=140.0)
    far = _song("far", [], embedding=other, duration=180.0, bpm=120.0)
    groups = group_duplicates([old, fresh, other_tempo, far], library_ids={"fresh"})
    assert len(groups) == 1
    assert groups[0].canonical_id == "old"
    assert set(groups[0].member_ids) == {"old", "fresh"}


def test_labels_keep_existing_edits_and_append_new_songs(tmp_path: Path) -> None:
    """A filled mood stays put when a later song is added."""
    path = tmp_path / "labels.csv"
    path.write_text(
        "file_hash,title,language_or_genre,mood,has_beat,notes\n"
        "aaa,First.mp3,Punjabi,energetic,yes,keep me\n",
        encoding="utf-8",
    )
    labels = sync_labels(path, [("aaa", "First.mp3"), ("bbb", "Second.mp3")])
    text = path.read_text(encoding="utf-8")
    assert "energetic" in text
    assert "keep me" in text
    assert "Second.mp3" in text
    assert labels["aaa"]["mood"] == "energetic"
    assert labels["bbb"]["mood"] == ""
    again = sync_labels(path, [("aaa", "First.mp3"), ("bbb", "Second.mp3")])
    assert again["aaa"]["notes"] == "keep me"
    assert text.count("Second.mp3") == path.read_text(encoding="utf-8").count("Second.mp3")


def test_holdout_is_stable_and_stratified() -> None:
    """The same seed marks the same quarter, separately inside each genre."""
    ids = [f"song-{index}" for index in range(8)]
    stratum = {song_id: "haryanvi" if song_id[-1] in "0123" else "soft" for song_id in ids}
    first = assign_holdout(ids, stratum, fraction=0.25, seed=6)
    second = assign_holdout(ids, stratum, fraction=0.25, seed=6)
    assert first == second
    assert sum(first.values()) == 2
    haryanvi = [song_id for song_id in ids if stratum[song_id] == "haryanvi"]
    assert sum(first[song_id] for song_id in haryanvi) == 1


def test_fitting_skips_holdout_songs() -> None:
    """Rule fitting does not see a song marked hold-out."""
    train = _song("train", [])
    held = _song("held", []).model_copy(update={"holdout": True})
    chosen = profiles_for_fitting([train, held])
    assert [profile.song_id for profile in chosen] == ["train"]


def test_a_finished_song_has_no_pending_fast_stages() -> None:
    """An embedding means a restart will not run the fast tier again."""
    done = _song("done", _regular_beats(), embedding=_unit(np.ones(4)))
    done = done.model_copy(
        update={
            "local_tempo_map": [
                {
                    "start": 0.0,
                    "end": 30.0,
                    "local_bpm": 120.0,
                    "local_offset": 0.0,
                    "local_residual_ms": 5.0,
                }
            ],
            "key": "C major",
            "energy_curve": [0.2],
            "stage_times": {"structure": 0.1},
        }
    )
    assert pending_fast_stages(done) == ()
    embedded_only = _song("embedded", [], embedding=_unit(np.ones(4)), bpm=None)
    assert "beats" in pending_fast_stages(embedded_only)
    assert "embedding" not in pending_fast_stages(embedded_only)
    partial = _song("partial", _regular_beats(), bpm=120.0)
    partial = partial.model_copy(
        update={
            "grid_bpm": 120.0,
            "local_tempo_map": [],
            "key": "C major",
            "energy_curve": [0.2],
            "stage_times": {"structure": 0.1},
        }
    )
    assert "beats" in pending_fast_stages(partial)
    partial = partial.model_copy(
        update={
            "local_tempo_map": [
                {
                    "start": 0.0,
                    "end": 30.0,
                    "local_bpm": 120.0,
                    "local_offset": 0.0,
                    "local_residual_ms": 5.0,
                }
            ]
        }
    )
    assert pending_fast_stages(partial) == ("embedding",)


def test_an_old_empty_tag_list_still_loads() -> None:
    """Profiles saved before tags became a map still open."""
    payload = _song("old", []).model_dump(mode="json")
    payload["tags"] = []
    loaded = SongProfile.model_validate(payload)
    assert loaded.tags == {}


def _regular_beats() -> list[float]:
    """Thirty seconds of a steady 120 BPM pulse."""
    return [index * 0.5 for index in range(60)]


def _doubled_beats() -> list[float]:
    """The same pulse with an extra hit just after every beat."""
    times: list[float] = []
    for beat in _regular_beats():
        times.append(beat)
        times.append(beat + 0.05)
    return times


def _song(
    song_id: str,
    beats: list[float],
    *,
    residual_ms: float | None = 5.0,
    regions: list[tuple[float, float]] | None = None,
    embedding: list[float] | None = None,
    duration: float = 30.0,
    bpm: float | None = 120.0,
) -> SongProfile:
    """A profile with just the fields the dataset checks read."""
    spans = [TimeSpan(start=start, end=end) for start, end in (regions or [])]
    return SongProfile(
        song_id=song_id,
        file_path=f"{song_id}.mp3",
        file_hash=song_id,
        duration=duration,
        bpm=bpm,
        grid_bpm=bpm,
        grid_residual_ms=residual_ms,
        beat_times=beats,
        grid_reliable_regions=spans,
        embedding=embedding,
    )


def _unit(values: np.ndarray) -> list[float]:
    """A unit-length vector as a plain list."""
    vector = np.asarray(values, dtype=np.float64)
    return (vector / np.linalg.norm(vector)).tolist()
