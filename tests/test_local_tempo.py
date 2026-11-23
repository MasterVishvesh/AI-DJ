"""Local tempo segments, overlap length, and the 35 percent cue fallback."""

from __future__ import annotations

from aidj.analyzer.local_tempo import (
    build_local_tempo_map,
    get_local_grid,
    get_local_tempo,
    max_overlap_bars,
    reliable_regions,
    transition_tempo_ratio,
)
from aidj.analyzer.structure import find_mix_in_candidates, find_mix_out_candidates
from aidj.schemas import Section, SongProfile, TimeSpan


def test_a_tempo_change_splits_into_two_segments() -> None:
    """A song that switches from 120 BPM to 150 BPM keeps both tempos."""
    slow = [index * 0.5 for index in range(64)]
    fast = [slow[-1] + 0.4 + index * 0.4 for index in range(64)]

    segments = build_local_tempo_map(slow + fast)

    assert len(segments) == 2
    assert abs(segments[0].local_bpm - 120.0) < 1.0
    assert abs(segments[1].local_bpm - 150.0) < 1.0
    assert segments[0].end <= segments[1].start + 0.5
    assert get_local_tempo(_profile(slow + fast, segments), slow[10]) == segments[0].local_bpm
    grid = get_local_grid(_profile(slow + fast, segments), fast[10])
    assert grid is not None
    assert abs(grid.local_bpm - 150.0) < 1.0


def test_windows_within_half_a_percent_merge() -> None:
    """120.0 BPM and 120.4 BPM are one segment. 120 BPM and 125 BPM are two."""
    steady = [index * 0.5 for index in range(48)]
    close = [steady[-1] + 60.0 / 120.4 + index * (60.0 / 120.4) for index in range(48)]
    other = [index * (60.0 / 125.0) for index in range(48)]
    jump = [other[-1] + 0.5 + index * 0.5 for index in range(48)]

    merged = build_local_tempo_map(steady + close)
    split = build_local_tempo_map(other + jump)

    assert len(merged) == 1
    assert abs(merged[0].local_bpm - 120.2) < 0.5
    assert len(split) == 2
    assert abs(split[0].local_bpm - 125.0) < 1.0
    assert abs(split[1].local_bpm - 120.0) < 1.0


def test_overlap_counts_bars_forward_and_backward() -> None:
    """Sixteen bars at 120 BPM is 32 seconds, counted from the mix point."""
    region = TimeSpan(start=0.0, end=32.0, local_bpm=120.0, local_offset=0.0)
    profile = _profile([], [], regions=[region], duration=64.0)

    assert max_overlap_bars(profile, 0.0, "in") >= 16.0
    assert max_overlap_bars(profile, 32.0, "out") >= 16.0
    assert abs(max_overlap_bars(profile, 16.0, "out") - 8.0) < 0.2
    assert max_overlap_bars(profile, 40.0, "in") == 0.0


def test_an_early_exit_falls_back_to_the_outro() -> None:
    """A reliable exit that leaves most of the song unplayed is not beatmatched."""
    region = TimeSpan(start=0.0, end=20.0, local_bpm=120.0, local_offset=0.0)
    profile = _profile(
        [index * 0.5 for index in range(200)],
        [],
        regions=[region],
        duration=100.0,
        sections=[
            Section(label="intro", start=0.0, end=8.0),
            Section(label="outro", start=80.0, end=100.0),
        ],
    )

    mix_out = find_mix_out_candidates(profile)

    assert len(mix_out) == 1
    assert mix_out[0].beatmatch_ok is False
    assert abs(mix_out[0].time - 80.0) < 1e-6


def test_a_late_entrance_falls_back_to_the_intro() -> None:
    """A reliable entrance past 35 percent of the song is not beatmatched."""
    region = TimeSpan(start=50.0, end=90.0, local_bpm=120.0, local_offset=50.0)
    profile = _profile(
        [index * 0.5 for index in range(200)],
        [],
        regions=[region],
        duration=100.0,
        sections=[
            Section(label="intro", start=0.0, end=8.0),
            Section(label="outro", start=80.0, end=100.0),
        ],
    )

    mix_in = find_mix_in_candidates(profile)

    assert len(mix_in) == 1
    assert mix_in[0].beatmatch_ok is False
    assert abs(mix_in[0].time - 0.0) < 1e-6


def test_local_regions_are_reliable_on_their_own_grid() -> None:
    """Each half of a tempo change is reliable at its own BPM."""
    slow = [index * 0.5 for index in range(64)]
    fast = [slow[-1] + 0.4 + index * 0.4 for index in range(64)]
    times = slow + fast
    segments = build_local_tempo_map(times)

    regions = reliable_regions(times, segments)

    assert len(regions) == 2
    assert abs((regions[0].local_bpm or 0) - 120.0) < 1.0
    assert abs((regions[1].local_bpm or 0) - 150.0) < 1.0
    outgoing = _profile(times, segments, regions, duration=times[-1])
    incoming = _profile(fast, [segments[1]], [regions[1]], duration=fast[-1])
    ratio = transition_tempo_ratio(
        outgoing,
        regions[0].start + 1.0,
        incoming,
        regions[1].start + 1.0,
    )
    assert ratio is not None
    assert abs(ratio - 150.0 / 120.0) < 0.02


def _profile(
    beat_times: list[float],
    segments: list,
    regions: list[TimeSpan] | None = None,
    duration: float = 60.0,
    sections: list[Section] | None = None,
) -> SongProfile:
    """A profile carrying only the fields the local-tempo helpers read."""
    return SongProfile(
        song_id="local",
        file_path="local.wav",
        file_hash="local",
        duration=duration,
        bpm=120.0,
        beat_times=beat_times,
        local_tempo_map=segments,
        grid_reliable_regions=regions or [],
        sections=sections or [],
    )
