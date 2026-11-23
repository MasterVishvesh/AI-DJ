"""Diagnostics added in Step 6B stay optional and do not change defaults."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile

from aidj.analyzer.key_detector import detect_key, load_bass_other_audio
from aidj.analyzer.stems import demucs_thread_count, start_stem_process
from aidj.config import Settings
from aidj.pipeline import analyze_song, fast_tier_seconds
from aidj.schemas import SongProfile, TempoCandidate
from aidj.store.vector_index import VectorIndex, mean_center_rows, score_span

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from report_analysis import report_row, write_report  # noqa: E402


def _settings(tmp_path: Path) -> Settings:
    """Settings that keep the test database and cache inside tmp_path."""
    data = tmp_path / "data"
    return Settings(
        data_dir=data,
        raw_tracks_dir=data / "raw_tracks",
        cache_dir=data / "cache",
        stems_dir=data / "stems",
        database_path=data / "features.db",
    )


def test_fast_tier_time_leaves_out_stems() -> None:
    """The fast-tier total is every stored stage except stem separation."""
    profile = SongProfile(
        song_id="song",
        file_path="song.wav",
        file_hash="song",
        stage_times={"ingest": 1.0, "beats": 2.0, "embedding": 3.5, "stems": 100.0},
    )

    assert fast_tier_seconds(profile) == 6.5


def test_analyze_song_records_fast_tier_times(tmp_path: Path) -> None:
    """A stem-free analysis stores a time for each fast-tier stage."""
    sample_rate = 22050
    frames = 5 * sample_rate
    times = np.arange(frames, dtype=np.float32) / sample_rate
    tone = (0.2 * np.sin(2.0 * np.pi * 440.0 * times)).astype(np.float32)
    source = tmp_path / "tone.wav"
    soundfile.write(source, tone, sample_rate)
    config = _settings(tmp_path)

    profile = analyze_song(
        source,
        stems=False,
        embedding_backend="mfcc",
        beat_backend="librosa",
        config=config,
        index=VectorIndex(config.data_dir / "embeddings"),
    )

    expected = {"ingest", "beats", "key", "energy", "structure", "embedding"}
    assert set(profile.stage_times) == expected
    assert all(value >= 0.0 for value in profile.stage_times.values())
    assert "stems" not in profile.stage_times


def test_report_csv_has_the_analysis_columns(tmp_path: Path) -> None:
    """The report writer saves one header and the musical columns."""
    profile = SongProfile(
        song_id="song",
        file_path="Hero Honda.mp3",
        file_hash="song",
        duration=120.0,
        bpm=120.1234,
        tempo_candidates=[TempoCandidate(bpm=120.12, confidence=1.0)],
        beat_times=[0.5, 1.0],
        key="C major",
        camelot_code="8B",
        key_confidence=0.456,
        stage_times={"ingest": 0.2, "beats": 1.25},
    )
    destination = tmp_path / "analysis_report.csv"

    write_report([report_row(profile)], destination)
    text = destination.read_text(encoding="utf-8")

    assert "title,duration_seconds,bpm," in text.splitlines()[0]
    assert "Hero Honda.mp3" in text
    assert "120.12" in text
    assert "8B" in text


def test_bass_other_key_is_optional_and_default_still_reads_the_mix(tmp_path: Path) -> None:
    """Missing stems leave the experiment empty. detect_key still reads the array it is given."""
    sample_rate = 22050
    frames = sample_rate
    times = np.arange(frames, dtype=np.float32) / sample_rate
    tone = (0.2 * np.sin(2.0 * np.pi * 440.0 * times)).astype(np.float32)
    config = _settings(tmp_path)
    assert load_bass_other_audio("missing-song", sample_rate) is None

    folder = config.stems_dir / "present"
    folder.mkdir(parents=True)
    soundfile.write(folder / "bass.wav", tone, sample_rate, subtype="FLOAT")
    soundfile.write(folder / "other.wav", tone * 0.5, sample_rate, subtype="FLOAT")
    mixed = load_bass_other_audio("present", sample_rate, stems_dir=config.stems_dir)

    assert mixed is not None
    estimate = detect_key(mixed, sample_rate)
    assert estimate.camelot_code


def test_mean_centering_does_not_change_the_stored_index() -> None:
    """Centered rows are a copy. The index search still uses the raw vectors."""
    index = VectorIndex()
    index.add("a", np.array([1.0, 0.0]))
    index.add("b", np.array([0.8, 0.2]))
    index.add("c", np.array([0.0, 1.0]))
    stored = np.array(index.vectors)
    centered = mean_center_rows(stored)
    low, high = score_span(centered)

    assert index.search(stored[0], k=1, exclude_ids={"a"})[0][0] == "b"
    assert np.allclose(index.vectors, stored)
    assert centered.shape == stored.shape
    assert low < high


def test_stem_process_starts_below_normal_with_two_threads(monkeypatch) -> None:
    """The stem helper launches a separate process limited to the default 2 threads."""
    captured: dict[str, object] = {}

    def fake_popen(command: list[str], creationflags: int = 0) -> object:
        """Record the command instead of starting Demucs."""
        captured["command"] = command
        captured["flags"] = creationflags
        return object()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    start_stem_process(Path("song.mp3"))

    command = captured["command"]
    assert isinstance(command, list)
    assert "--low-priority" in command
    assert command[command.index("--threads") + 1] == "2"
    assert demucs_thread_count() == 2
    if sys.platform == "win32":
        assert captured["flags"] == 0x00004000
