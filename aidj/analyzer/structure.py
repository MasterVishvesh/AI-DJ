"""Phrase grid and rough song sections, snapped to downbeats."""

from __future__ import annotations

import logging

import librosa
import numpy as np

from aidj.analyzer.beat_tracker import to_mono
from aidj.analyzer.energy import measure_energy
from aidj.analyzer.local_tempo import Direction, max_overlap_bars
from aidj.schemas import CuePoint, Section, SongProfile, TimeSpan

logger = logging.getLogger(__name__)

_HOP_LENGTH = 512
_MIN_SECTION_BEATS = 4
_LATE_FRACTION = 0.35
_LONG_OVERLAP_BARS = 16.0
_SHORT_OVERLAP_BARS = 8.0


def analyze_structure(audio: np.ndarray, sr: int, profile: SongProfile) -> SongProfile:
    """Fill phrase boundaries and sections on a copy of ``profile``.

    Phrases are every 8 bars from the first downbeat. Sixteen-bar and
    32-bar points land on that same grid. Section edges snap to downbeats.
    If the clustering does not look reliable, sections fall back to 16-bar blocks.
    """
    downbeats = [float(time) for time in profile.downbeat_times]
    if len(downbeats) < 2:
        logger.warning("not enough downbeats to find phrases")
        return profile

    duration = profile.duration if profile.duration > 0 else _audio_duration(audio, sr)
    energy_curve = list(profile.energy_curve)
    if not energy_curve:
        energy_curve = measure_energy(audio, sr).energy_curve

    phrases = phrase_boundaries(downbeats)
    sections = _sections_from_audio(
        audio,
        sr,
        profile.beat_times,
        downbeats,
        duration,
        energy_curve,
    )
    if not sections:
        logger.info("structure confidence is low; using 16-bar blocks")
        sections = _fixed_blocks(downbeats, energy_curve, duration, bars=16)

    return profile.model_copy(
        update={
            "duration": duration,
            "energy_curve": energy_curve,
            "phrase_boundaries": phrases,
            "sections": sections,
        }
    )


def phrase_boundaries(downbeat_times: list[float]) -> list[float]:
    """Return downbeat times at every 8th bar, starting at the first downbeat."""
    return [float(downbeat_times[index]) for index in range(0, len(downbeat_times), 8)]


def find_mix_in_candidates(profile: SongProfile) -> list[CuePoint]:
    """Earliest reliable phrase, using the intro when that intro is reliable.

    Sixteen bars ahead is preferred, then eight. The intro is skipped only
    when it has no such phrase. A point later than 35 percent of the song is
    replaced by the intro, with beatmatching off.
    """
    fallback = _fallback_mix_in(profile)
    if not profile.grid_reliable_regions:
        return [CuePoint(time=time, beatmatch_ok=False) for time in fallback]
    ranked = _ranked_bars(profile, "in", earliest=_mix_in_earliest(profile), choose=min)
    if not ranked:
        return [CuePoint(time=time, beatmatch_ok=False) for time in fallback]
    duration = _profile_duration(profile)
    for chosen in ranked:
        if duration <= 0 or chosen <= duration * _LATE_FRACTION + 1e-9:
            return [CuePoint(time=chosen, beatmatch_ok=True)]
    return [CuePoint(time=_natural_intro(profile), beatmatch_ok=False)]


def find_mix_out_candidates(profile: SongProfile) -> list[CuePoint]:
    """Latest reliable bar that still has 8 bars of this tempo behind it.

    Sixteen bars is preferred. If that exit would leave more than 35 percent
    of the song unplayed, the outro is returned with beatmatching off.
    """
    fallback = _fallback_mix_out(profile)
    if not profile.grid_reliable_regions:
        return [CuePoint(time=time, beatmatch_ok=False) for time in fallback]
    ranked = _ranked_bars(profile, "out", earliest=None, choose=max)
    if not ranked:
        return [CuePoint(time=time, beatmatch_ok=False) for time in fallback]
    duration = _profile_duration(profile)
    for chosen in ranked:
        unplayed = (duration - chosen) / duration if duration > 0 else 1.0
        if unplayed <= _LATE_FRACTION + 1e-9:
            return [CuePoint(time=chosen, beatmatch_ok=True)]
    return [CuePoint(time=_natural_outro(profile), beatmatch_ok=False)]


def _fallback_mix_in(profile: SongProfile) -> list[float]:
    """Phrase times in the first quarter. Used when the grid is not reliable."""
    duration = _profile_duration(profile)
    if duration <= 0:
        return []
    window = [time for time in profile.phrase_boundaries if time <= duration * 0.25 + 1e-6]
    intro_starts = [section.start for section in profile.sections if section.label == "intro"]
    preferred = [time for time in intro_starts if time in window or _near_any(time, window)]
    ordered = _unique_times(preferred + window)
    return [time for time in ordered if _is_phrase_time(time, profile)]


def _fallback_mix_out(profile: SongProfile) -> list[float]:
    """Phrase times in the last quarter, lowest energy first."""
    duration = _profile_duration(profile)
    if duration <= 0:
        return []
    window = [time for time in profile.phrase_boundaries if time >= duration * 0.75 - 1e-6]
    return sorted(window, key=lambda time: (_energy_at(profile, time), -time))


def choose_play_window(
    profile: SongProfile,
    min_played_fraction: float = 0.35,
) -> tuple[CuePoint, CuePoint]:
    """Entrance and exit this song would use in the middle of a chain.

    Played time is the exit minus the entrance. ``min_played_fraction`` is a
    preference: a shorter window is logged, and beatmatching stays on when
    the cues themselves are reliable.
    """
    mix_in = find_mix_in_candidates(profile)
    mix_out = find_mix_out_candidates(profile)
    entry = mix_in[0] if mix_in else CuePoint(time=_natural_intro(profile), beatmatch_ok=False)
    exit_point = mix_out[0] if mix_out else CuePoint(time=_play_end(profile), beatmatch_ok=False)
    duration = _profile_duration(profile)
    played = (exit_point.time - entry.time) / duration if duration > 0 else 0.0
    logger.info(
        "played fraction %.2f for %s (preference %.2f)",
        played,
        profile.song_id[:8],
        min_played_fraction,
    )
    if exit_point.time <= entry.time:
        return (
            CuePoint(time=_natural_intro(profile), beatmatch_ok=False),
            CuePoint(time=_play_end(profile), beatmatch_ok=False),
        )
    if played + 1e-9 < min_played_fraction:
        logger.info("played fraction is under the preference; beatmatch stays on")
    return entry, exit_point


def _ranked_bars(
    profile: SongProfile,
    direction: Direction,
    earliest: float | None,
    choose,
) -> list[float]:
    """The best 16-bar point, then the best 8-bar point.

    Mix-in uses phrase boundaries. Mix-out uses every bar of the local grid.
    Callers drop a point that fails the 35 percent rule, so a late 16-bar
    entrance does not hide an earlier 8-bar one.
    """
    long_bars: list[float] = []
    short_bars: list[float] = []
    times = _search_times(profile) if direction == "in" else _all_bar_times(profile)
    for time in times:
        if earliest is not None and time < earliest - 1e-6:
            continue
        bars = max_overlap_bars(profile, time, direction)
        if bars + 1e-6 >= _LONG_OVERLAP_BARS:
            long_bars.append(time)
        elif bars + 1e-6 >= _SHORT_OVERLAP_BARS:
            short_bars.append(time)
    ranked: list[float] = []
    if long_bars:
        ranked.append(float(choose(long_bars)))
    if short_bars:
        ranked.append(float(choose(short_bars)))
    return ranked


def _bar_times(region: TimeSpan, profile: SongProfile) -> list[float]:
    """Bar lines of this region's own grid, including its edges."""
    bpm = region.local_bpm or profile.bpm or profile.grid_bpm
    if bpm is None or bpm <= 0:
        return [region.start]
    bar = 240.0 / bpm
    offset = region.local_offset if region.local_offset is not None else region.start
    first = int(np.ceil((region.start - offset) / bar - 1e-9))
    last = int(np.floor((region.end - offset) / bar + 1e-9))
    times = [offset + index * bar for index in range(first, last + 1)]
    period = 60.0 / bpm
    closing = offset + (last + 1) * bar
    if region.end < closing <= region.end + period + 1e-6:
        times.append(closing)
    return [time for time in times if region.start - 1e-6 <= time <= region.end + period + 1e-6]


def _natural_intro(profile: SongProfile) -> float:
    """Where a non-beatmatched entrance should start."""
    for section in profile.sections:
        if section.label == "intro":
            return float(section.start)
    if profile.phrase_boundaries:
        return float(profile.phrase_boundaries[0])
    return 0.0


def _natural_outro(profile: SongProfile) -> float:
    """Where a non-beatmatched exit should start."""
    for section in profile.sections:
        if section.label == "outro":
            return float(section.start)
    if profile.phrase_boundaries:
        return float(profile.phrase_boundaries[-1])
    return _profile_duration(profile)


def _mix_in_earliest(profile: SongProfile) -> float:
    """Where the mix-in search starts. The intro is skipped only when unreliable."""
    if _intro_is_unreliable(profile):
        end = _intro_end(profile)
        return 0.0 if end is None else end
    for section in profile.sections:
        if section.label == "intro":
            return float(section.start)
    return 0.0


def _intro_is_unreliable(profile: SongProfile) -> bool:
    """True when the intro has no phrase with 8 reliable bars ahead of it."""
    end = _intro_end(profile)
    if end is None:
        return False
    start = _natural_intro(profile)
    for time in _search_times(profile):
        if time < start - 1e-6 or time >= end - 1e-3:
            continue
        if max_overlap_bars(profile, time, "in") + 1e-6 >= _SHORT_OVERLAP_BARS:
            return False
    return True


def _search_times(profile: SongProfile) -> list[float]:
    """Phrase boundaries, or bar lines when the song has no phrase grid."""
    if profile.phrase_boundaries:
        return [float(time) for time in profile.phrase_boundaries]
    return _all_bar_times(profile)


def _all_bar_times(profile: SongProfile) -> list[float]:
    """Every bar line of every reliable region."""
    times: list[float] = []
    for region in profile.grid_reliable_regions:
        times.extend(_bar_times(region, profile))
    return times


def _play_end(profile: SongProfile) -> float:
    """The end of the outro, or the end of the song when it has no outro."""
    for section in profile.sections:
        if section.label == "outro":
            return float(section.end)
    return _profile_duration(profile)


def _intro_end(profile: SongProfile) -> float | None:
    """End time of the intro section, when the song has one."""
    for section in profile.sections:
        if section.label == "intro":
            return float(section.end)
    return None


def _sections_from_audio(
    audio: np.ndarray,
    sr: int,
    beat_times: list[float],
    downbeats: list[float],
    duration: float,
    energy_curve: list[float],
) -> list[Section]:
    """Cluster beat-synchronous features. Return nothing when the split looks weak."""
    beats = [float(time) for time in beat_times] or downbeats
    try:
        features, beat_index = _beat_features(audio, sr, beats)
        segment_count = int(np.clip(round(len(downbeats) / 16), 2, 8))
        segment_count = min(segment_count, features.shape[1])
        if segment_count < 2:
            return []
        indices = librosa.segment.agglomerative(features, segment_count)
        if not _clustering_is_confident(features, indices):
            return []
        boundary_times = [beats[int(index)] for index in indices if int(index) < len(beats)]
    except Exception as exc:
        logger.warning("structure clustering failed: %s", exc)
        return []
    return _sections_between(
        _snap_all(boundary_times, downbeats),
        downbeats,
        energy_curve,
        duration,
    )


def _beat_features(
    audio: np.ndarray,
    sr: int,
    beat_times: list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Chroma and loudness, one column per beat, plus the beat-frame index."""
    mono = to_mono(audio)
    chroma = librosa.feature.chroma_cqt(y=mono, sr=sr, hop_length=_HOP_LENGTH)
    loudness = librosa.feature.rms(y=mono, hop_length=_HOP_LENGTH)
    frame_count = chroma.shape[1]
    beat_frames = librosa.time_to_frames(beat_times, sr=sr, hop_length=_HOP_LENGTH)
    beat_frames = np.unique(np.clip(beat_frames, 0, frame_count - 1))
    if beat_frames.size < 2:
        raise ValueError("not enough beat frames to segment")
    chroma_sync = _average_between(chroma, beat_frames)
    loudness_sync = _average_between(loudness, beat_frames)
    peak = float(np.max(loudness_sync))
    if peak > 0:
        loudness_sync = loudness_sync / peak
    features = np.vstack([chroma_sync, loudness_sync])
    return features, beat_frames


def _average_between(feature: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Average ``feature`` inside each span from one beat frame to the next."""
    columns: list[np.ndarray] = []
    for start, end in zip(frames[:-1], frames[1:], strict=False):
        if end <= start:
            columns.append(feature[:, int(start)])
            continue
        columns.append(np.mean(feature[:, int(start) : int(end)], axis=1))
    return np.stack(columns, axis=1)


def _clustering_is_confident(features: np.ndarray, indices: np.ndarray) -> bool:
    """True when segments are long enough and neighbors are less similar than themselves."""
    bounds = [int(index) for index in indices]
    if len(bounds) < 2 or min(np.diff(bounds)) < _MIN_SECTION_BEATS:
        return False
    recurrence = librosa.segment.recurrence_matrix(features, mode="affinity", sym=True)
    contrasts: list[float] = []
    spans = list(zip(bounds, bounds[1:], strict=False))
    for (left, right), (right_start, nxt) in zip(spans, spans[1:], strict=False):
        inside = recurrence[left:right, left:right]
        across = recurrence[left:right, right_start:nxt]
        if inside.size == 0 or across.size == 0:
            continue
        contrasts.append(float(np.mean(inside) - np.mean(across)))
    if not contrasts:
        return True
    return float(np.median(contrasts)) > 0.0


def _fixed_blocks(
    downbeats: list[float],
    energy_curve: list[float],
    duration: float,
    bars: int,
) -> list[Section]:
    """Cut the song into equal bar blocks starting at the first downbeat."""
    starts = [downbeats[index] for index in range(0, len(downbeats), bars)]
    return _sections_between(starts, downbeats, energy_curve, duration)


def _sections_between(
    starts: list[float],
    downbeats: list[float],
    energy_curve: list[float],
    duration: float,
) -> list[Section]:
    """Build labeled sections whose edges are downbeats."""
    snapped = _unique_times(_snap_all(starts, downbeats))
    if not snapped:
        return []
    if snapped[-1] < downbeats[-1] - 1e-6:
        snapped.append(downbeats[-1])
    elif snapped[-1] != downbeats[-1]:
        snapped[-1] = downbeats[-1]
    edges = _unique_times(snapped)
    if len(edges) < 2:
        edges = [downbeats[0], downbeats[-1]]
    sections: list[Section] = []
    count = len(edges) - 1
    for index, (start, end) in enumerate(zip(edges, edges[1:], strict=False)):
        if end <= start:
            continue
        sections.append(
            Section(
                label=_label(index, count, start, end, energy_curve, duration),
                start=float(start),
                end=float(end),
            )
        )
    return sections


def _label(
    index: int,
    count: int,
    start: float,
    end: float,
    energy_curve: list[float],
    duration: float,
) -> str:
    """Name a section from its position and its energy. Labels are approximate."""
    if index == 0:
        return "intro"
    if index == count - 1:
        return "outro"
    values = _slice_energy(energy_curve, duration, start, end)
    if len(values) < 2:
        return "verse"
    slope = float(values[-1] - values[0])
    mean = float(np.mean(values))
    song_mean = float(np.mean(energy_curve)) if energy_curve else mean
    if slope > 0.15:
        return "build"
    if mean >= song_mean:
        return "drop"
    return "verse"


def _snap_all(times: list[float], downbeats: list[float]) -> list[float]:
    """Move every time onto the nearest downbeat."""
    return [_nearest_downbeat(time, downbeats) for time in times]


def _nearest_downbeat(time: float, downbeats: list[float]) -> float:
    """Return the downbeat closest to ``time``."""
    grid = np.asarray(downbeats, dtype=float)
    return float(grid[int(np.argmin(np.abs(grid - time)))])


def _slice_energy(
    energy_curve: list[float],
    duration: float,
    start: float,
    end: float,
) -> np.ndarray:
    """Return the energy samples that fall inside ``start`` and ``end``."""
    if not energy_curve or duration <= 0:
        return np.asarray([], dtype=float)
    positions = np.linspace(0.0, duration, len(energy_curve), endpoint=False)
    selected = [
        value
        for value, position in zip(energy_curve, positions, strict=False)
        if start <= position < end
    ]
    return np.asarray(selected, dtype=float)


def _energy_at(profile: SongProfile, time: float) -> float:
    """Read one point on the stored energy curve."""
    curve = profile.energy_curve
    duration = _profile_duration(profile)
    if not curve or duration <= 0:
        return 0.0
    index = int(time / duration * len(curve))
    index = min(max(index, 0), len(curve) - 1)
    return float(curve[index])


def _profile_duration(profile: SongProfile) -> float:
    """Best available length for a profile that may not have been fully analyzed."""
    if profile.duration > 0:
        return profile.duration
    if profile.sections:
        return max(section.end for section in profile.sections)
    if profile.downbeat_times:
        return float(profile.downbeat_times[-1])
    return 0.0


def _audio_duration(audio: np.ndarray, sr: int) -> float:
    """Return the length of ``audio`` in seconds."""
    frames = audio.shape[-1] if audio.ndim == 2 else audio.shape[0]
    return float(frames) / float(sr)


def _is_phrase_time(time: float, profile: SongProfile) -> bool:
    """True when ``time`` is one of the stored phrase boundaries."""
    return any(abs(time - boundary) <= 1e-3 for boundary in profile.phrase_boundaries)


def _near_any(time: float, times: list[float]) -> bool:
    """True when ``time`` is within a millisecond of one stored time."""
    return any(abs(time - other) <= 1e-3 for other in times)


def _unique_times(times: list[float]) -> list[float]:
    """Sort times and drop duplicates closer than one millisecond."""
    unique: list[float] = []
    for time in sorted(float(time) for time in times):
        if not unique or time - unique[-1] > 1e-3:
            unique.append(time)
    return unique
