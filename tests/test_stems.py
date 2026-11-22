"""Vocal activity does not need Demucs. The real separation is marked slow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile

from aidj.analyzer.stems import (
    analyze_stems,
    compute_vocal_activity,
    convert_wav_stems,
    separate_stems,
    vocals_active_between,
    write_instrumental,
)
from aidj.schemas import SongProfile


def _profile(**updates: object) -> SongProfile:
    """A profile with optional analysis fields filled in."""
    data: dict[str, object] = {
        "song_id": "song",
        "file_path": "song.wav",
        "file_hash": "song",
    }
    data.update(updates)
    return SongProfile(**data)


def test_vocal_activity_rises_after_silence() -> None:
    """Silence followed by a tone is near 0, then near 1."""
    sr = 8000
    half = sr
    times = np.arange(half, dtype=np.float32) / sr
    tone = (0.4 * np.sin(2.0 * np.pi * 440.0 * times)).astype(np.float32)
    vocals = np.concatenate([np.zeros(half, dtype=np.float32), tone])
    activity = compute_vocal_activity(vocals, sr)

    assert activity
    assert all(0.0 <= value <= 1.0 for value in activity)
    assert max(activity[: len(activity) // 2]) < 0.05
    assert min(activity[len(activity) // 2 :]) > 0.8

    profile = _profile(vocal_activity=activity, duration=2.0)
    assert vocals_active_between(profile, 0.0, 0.4) is False
    assert vocals_active_between(profile, 1.0, 2.0) is True


def test_existing_stem_files_are_reused(tmp_path: Path) -> None:
    """Four existing WAVs are returned without running Demucs."""
    silence = np.zeros(160, dtype=np.float32)
    for name in ("vocals", "drums", "bass", "other"):
        soundfile.write(tmp_path / f"{name}.wav", silence, 8000)
    paths = separate_stems(np.zeros(800, dtype=np.float32), 8000, tmp_path)
    assert set(paths) == {"vocals", "drums", "bass", "other", "instrumental"}
    profile = analyze_stems(_profile(), np.zeros(800, dtype=np.float32), 8000, out_dir=tmp_path)
    assert profile.stem_paths == paths
    assert profile.vocal_activity == [0.0]


def test_instrumental_mixes_everything_except_vocals(tmp_path: Path) -> None:
    """Drums, bass, and other add together. The vocal stem stays out of the mix."""
    drums = np.full(8, 0.20, dtype=np.float32)
    bass = np.full(8, 0.10, dtype=np.float32)
    other = np.full(8, 0.05, dtype=np.float32)
    vocals = np.full(8, 0.90, dtype=np.float32)
    for name, audio in (
        ("drums", drums),
        ("bass", bass),
        ("other", other),
        ("vocals", vocals),
    ):
        soundfile.write(tmp_path / f"{name}.wav", audio, 8000, subtype="FLOAT")

    path = write_instrumental(tmp_path)
    mixed, sample_rate = soundfile.read(path)

    assert sample_rate == 8000
    assert np.allclose(mixed, 0.35)
    assert write_instrumental(tmp_path) == path


def test_a_stereo_instrumental_keeps_two_channels(tmp_path: Path) -> None:
    """The no-vocal mix stays stereo. Frames and channels are not swapped."""
    left = np.full(16, 0.20, dtype=np.float32)
    right = np.full(16, 0.10, dtype=np.float32)
    stereo = np.column_stack((left, right))
    for name in ("drums", "bass", "other", "vocals"):
        soundfile.write(tmp_path / f"{name}.wav", stereo, 8000, subtype="FLOAT")

    path = write_instrumental(tmp_path)
    info = soundfile.info(path)
    audio, sample_rate = soundfile.read(path, always_2d=True)

    assert info.channels == 2
    assert info.frames == 16
    assert sample_rate == 8000
    assert audio.shape == (16, 2)


def test_wav_stems_convert_to_flac_and_the_wavs_are_removed(tmp_path: Path) -> None:
    """A verified FLAC replaces each WAV. The samples stay within 24-bit error."""
    sr = 8000
    times = np.arange(160, dtype=np.float32) / sr
    tone = (0.25 * np.sin(2.0 * np.pi * 440.0 * times)).astype(np.float32)
    for name in ("vocals", "drums", "bass", "other", "instrumental"):
        soundfile.write(tmp_path / f"{name}.wav", tone, sr, subtype="FLOAT")

    converted = convert_wav_stems(tmp_path)

    assert len(converted) == 5
    assert not list(tmp_path.glob("*.wav"))
    restored, sample_rate = soundfile.read(tmp_path / "vocals.flac")
    assert sample_rate == sr
    assert np.max(np.abs(restored - tone)) < 1.0 / 2**20
    paths = separate_stems(tone, sr, tmp_path)
    assert paths["vocals"].endswith(".flac")
    assert Path(paths["instrumental"]).suffix == ".flac"


@pytest.mark.slow
def test_demucs_separates_a_short_clip(tmp_path: Path) -> None:
    """Run htdemucs on a two-second tone when the package and model are present."""
    pytest.importorskip("demucs")
    try:
        from demucs.pretrained import get_model

        get_model("htdemucs")
    except Exception as exc:
        pytest.skip(f"demucs model unavailable: {exc}")

    sr = 44100
    times = np.arange(sr * 2, dtype=np.float32) / sr
    tone = (0.2 * np.sin(2.0 * np.pi * 220.0 * times)).astype(np.float32)
    audio = np.stack([tone, tone])
    paths = separate_stems(audio, sr, tmp_path)
    assert set(paths) == {"vocals", "drums", "bass", "other", "instrumental"}
    assert all(Path(path).is_file() for path in paths.values())
