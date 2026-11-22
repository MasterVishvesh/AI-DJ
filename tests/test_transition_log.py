"""The transition rating log can be written, read back, and exported."""

from __future__ import annotations

from pathlib import Path

from aidj.store.transition_log import export_csv, list_ratings, save_rating


def test_a_rating_is_stored_read_back_and_exported(tmp_path: Path) -> None:
    """Two ratings of one pair both remain, and the CSV carries the features."""
    database = tmp_path / "features.db"
    features = {
        "from_song": "song-a",
        "to_song": "song-b",
        "from_bpm": 120.0,
        "to_bpm": 126.0,
        "tempo_ratio": 1.05,
        "key_score": 0.8,
        "vibe_score": 0.7,
        "vibe_relative": 0.9,
        "overlap_bars": 4,
        "overlap_seconds": 8.0,
        "a_exit": 40.0,
        "b_entry": 2.0,
        "played_from": 0.8,
        "played_to": 0.7,
        "glide_bars": 8,
        "vocal_path": "vocal_fade+instrumental_entry",
        "settings": {"overlap_bars": 4},
    }
    save_rating(
        features,
        tags=["smooth_beats", "too_short_to_judge"],
        note="first listen",
        rating=4,
        database_path=database,
    )
    save_rating(
        features,
        tags=["cut_mid_word"],
        note="second listen",
        rating=2,
        source="user",
        database_path=database,
    )
    rows = list_ratings(database)
    assert len(rows) == 2
    assert rows[0].rating == 4
    assert rows[0].tags == ["smooth_beats", "too_short_to_judge"]
    assert rows[0].features["tempo_ratio"] == 1.05
    assert rows[1].note == "second listen"
    assert rows[0].id != rows[1].id

    csv_path = export_csv(tmp_path / "transition_log.csv", database)
    text = csv_path.read_text(encoding="utf-8")
    assert "tempo_ratio" in text
    assert "vocal_path" in text
    assert "smooth_beats" in text
    assert "cut_mid_word" in text
    assert "first listen" in text
