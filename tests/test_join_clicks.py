"""Click files and the join-audit shares. No library audio is required."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from aidj.schemas import Play, SongProfile
from scripts.join_clicks import (
    JoinFacts,
    format_audit,
    is_risky,
    pick_examples,
    render_join_files,
)
from scripts.lag_audit import format_table


def _song(name: str) -> SongProfile:
    """A short click track with a steady grid and no stems."""
    beats = [index * 0.5 for index in range(16)]
    return SongProfile(
        song_id=name,
        file_path=f"{name}.wav",
        file_hash=name,
        duration=8.0,
        bpm=120.0,
        grid_bpm=120.0,
        beat_times=beats,
        downbeat_times=beats[::4],
        grid_reliable_regions=[],
        status="ready_fast",
    )


def _fact(move: str, seconds: float, vocals: str, risky: bool) -> JoinFacts:
    """One audit row with the fields the share table reads."""
    return JoinFacts(
        index=1,
        outgoing="a",
        incoming="b",
        outgoing_bpm=120.0,
        incoming_bpm=120.0,
        stretch_outgoing=0.0,
        stretch_incoming=0.0,
        move=move,
        seconds=seconds,
        bars=seconds / 2.0,
        tempo_mode="own_tempo",
        outgoing_reliable=True,
        incoming_reliable=False,
        outgoing_vocals=vocals,
        incoming_vocals=vocals,
        beat_lock_max_ms=0.0,
        beat_lock_median_ms=0.0,
        exit_clock="01:00",
        exit_percent=40.0,
        entry_clock="00:10",
        entry_percent=5.0,
        downgraded=False,
        risky=risky,
        tempo_gap=0.02,
        both_vocals_no_stems=False,
    )


def test_a_long_crossfade_is_risky_and_a_short_drop_is_not() -> None:
    """Unknown vocals can take a short drop. A long fade cannot."""
    assert is_risky("long_crossfade", 8.0, True, 0.0)
    assert is_risky("lowcut_layer_bass_swap", 12.0, False, 0.0)
    assert not is_risky("echo_cut_drop", 12.0, False, 0.0)
    assert not is_risky("lowcut_layer_bass_swap", 3.0, False, 0.0)


def test_the_audit_names_the_risky_share() -> None:
    """One risky join in four is 25 percent."""
    facts = [
        _fact("long_crossfade", 12.0, "none", True),
        _fact("echo_cut_drop", 4.0, "none", False),
        _fact("echo_cut_drop", 4.0, "stems", False),
        _fact("lowcut_layer_bass_swap", 8.0, "stems", False),
    ]
    text = format_audit("demo", facts)
    assert "risky" in text
    assert "1 of 4 (25%)" in text
    assert "long_crossfade  1 of 4 (25%)" in text
    assert "unknown vocals  2 of 4 (50%)" in text


def test_pick_examples_takes_two_of_each_kind() -> None:
    """Beat-matched, echo, and long crossfade each contribute two joins."""
    facts = [
        _fact("lowcut_layer_bass_swap", 8.0, "stems", False),
        _fact("filter_sweep_bass_kill_drop", 4.0, "stems", False),
        _fact("buildup_drop", 12.0, "stems", False),
        _fact("echo_cut_drop", 4.0, "none", False),
        _fact("echo_cut_drop", 4.0, "none", False),
        _fact("long_crossfade", 12.0, "none", True),
        _fact("long_crossfade", 12.0, "none", True),
    ]
    chosen = pick_examples(facts)
    assert [item.move for item in chosen].count("echo_cut_drop") == 2
    assert [item.move for item in chosen].count("long_crossfade") == 2
    beatmatched = {"lowcut_layer_bass_swap", "filter_sweep_bass_kill_drop"}
    assert sum(item.move in beatmatched for item in chosen) == 2


def test_click_file_is_forty_seconds_and_differs_from_the_plain_file(tmp_path: Path) -> None:
    """The overlay adds the grids. Both files are 40 seconds."""
    outgoing = _song("out")
    incoming = _song("in")
    out_play = Play(
        song_id="out",
        window_start=0.0,
        window_end=8.0,
        move="",
        transition_seconds=0.0,
    )
    in_play = Play(
        song_id="in",
        window_start=0.0,
        window_end=8.0,
        move="echo_cut_drop",
        transition_seconds=2.0,
    )
    tone = np.sin(2.0 * np.pi * 440.0 * np.arange(8 * 8000) / 8000).astype(np.float32) * 0.2
    plain, clicks = render_join_files(
        outgoing,
        incoming,
        out_play,
        in_play,
        tmp_path,
        "01_echo_cut_drop",
        audio_for={"out": tone, "in": tone},
        sample_rate=8000,
    )
    assert plain.name.endswith("_plain.wav")
    assert clicks.name.endswith("_clicks.wav")
    import soundfile

    plain_audio, rate = soundfile.read(plain)
    click_audio, click_rate = soundfile.read(clicks)
    assert rate == 8000
    assert click_rate == 8000
    assert plain_audio.shape[0] == 40 * 8000
    assert click_audio.shape[0] == 40 * 8000
    assert not np.allclose(plain_audio, click_audio)


def test_lag_table_lines_up() -> None:
    """Each measurement gets its own row."""
    text = format_table([("state bytes", "1200"), ("play next state ms", "40")])
    assert "state bytes" in text
    assert "1200" in text
