"""Where a transition sits in each song, and the features stored with a rating."""

from __future__ import annotations

import json

import numpy as np

from aidj.analyzer.key_detector import camelot_distance
from aidj.analyzer.stems import VOCAL_THRESHOLD, vocals_active_between
from aidj.analyzer.transition import vocal_energy
from aidj.config import settings
from aidj.schemas import MixPlan, SongProfile
from aidj.store.vector_index import VectorIndex

FEATURE_KEYS: tuple[str, ...] = (
    "from_song",
    "to_song",
    "from_name",
    "to_name",
    "from_bpm",
    "to_bpm",
    "tempo_ratio",
    "key_score",
    "from_key_confidence",
    "to_key_confidence",
    "vibe_score",
    "vibe_relative",
    "energy_exit",
    "energy_entry",
    "vocal_exit",
    "vocal_entry",
    "section_exit",
    "section_entry",
    "overlap_bars",
    "overlap_seconds",
    "a_exit",
    "b_entry",
    "played_from",
    "played_to",
    "glide_bars",
    "vocal_path",
    "exit_vocal_energy",
    "quieter_exit_found",
    "spoken_intro",
    "settings",
)


def collect_features(
    outgoing: SongProfile,
    incoming: SongProfile,
    plan: MixPlan,
    *,
    a_entry: float,
    b_exit: float,
    index: VectorIndex | None = None,
) -> dict[str, object]:
    """The musical facts stored beside a rating."""
    a_exit = float(plan.a_exit if plan.a_exit is not None else plan.mix_out_time)
    b_entry = float(plan.b_entry if plan.b_entry is not None else plan.mix_in_time)
    overlap = 0.0
    if plan.a_overlap_start is not None:
        overlap = a_exit - plan.a_overlap_start
    raw, relative = _vibe(outgoing, incoming, index)
    key_score = None
    if outgoing.camelot_code and incoming.camelot_code:
        key_score = camelot_distance(outgoing.camelot_code, incoming.camelot_code)
    return {
        "from_song": outgoing.song_id,
        "to_song": incoming.song_id,
        "from_name": _song_name(outgoing),
        "to_name": _song_name(incoming),
        "from_bpm": _local_bpm(outgoing, _midpoint(plan, a_exit)),
        "to_bpm": _local_bpm(incoming, b_entry),
        "tempo_ratio": plan.tempo_ratio,
        "key_score": key_score,
        "from_key_confidence": outgoing.key_confidence,
        "to_key_confidence": incoming.key_confidence,
        "vibe_score": raw,
        "vibe_relative": relative,
        "energy_exit": _energy_at(outgoing, a_exit),
        "energy_entry": _energy_at(incoming, b_entry),
        "vocal_exit": _vocals_at_exit(outgoing, a_exit),
        "vocal_entry": _vocals_at_entry(incoming, b_entry),
        "section_exit": section_at(outgoing, a_exit),
        "section_entry": section_at(incoming, b_entry),
        "overlap_bars": plan.overlap_bars,
        "overlap_seconds": overlap,
        "a_exit": a_exit,
        "b_entry": b_entry,
        "played_from": _played(outgoing, a_entry, a_exit),
        "played_to": _played(incoming, b_entry, b_exit),
        "glide_bars": plan.glide_bars,
        "vocal_path": plan.vocal_path,
        "exit_vocal_energy": plan.exit_vocal_energy,
        "quieter_exit_found": plan.quieter_exit_found,
        "spoken_intro": spoken_intro(incoming, b_entry),
        "settings": {
            "overlap_bars": settings.overlap_bars,
            "max_overlap_seconds": settings.max_overlap_seconds,
            "min_played_fraction": settings.min_played_fraction,
            "glide_bars": settings.glide_bars,
            "glide_skip_ratio": settings.glide_skip_ratio,
            "vocal_threshold": VOCAL_THRESHOLD,
            "exit_search_phrases": 2,
        },
    }


def format_position_map(
    outgoing: SongProfile,
    incoming: SongProfile,
    plan: MixPlan,
    *,
    pre_seconds: float | None = None,
    overlap_seconds: float | None = None,
    post_seconds: float | None = None,
) -> str:
    """One transition as times, percentages, sections, vocals, and context offsets."""
    a_exit = float(plan.a_exit if plan.a_exit is not None else plan.mix_out_time)
    b_entry = float(plan.b_entry if plan.b_entry is not None else plan.mix_in_time)
    energy = plan.exit_vocal_energy
    energy_text = "unknown" if energy is None else f"{energy:.3f}"
    quieter = "yes" if plan.quieter_exit_found else "no"
    lines = [
        f"{_song_name(outgoing)} -> {_song_name(incoming)}",
        (
            f"  A exit {_clock(a_exit)} ({_percent(outgoing, a_exit)})  "
            f"section {section_at(outgoing, a_exit)}  "
            f"vocals {'yes' if _vocals_at_exit(outgoing, a_exit) else 'no'}"
        ),
        (
            f"  B entry {_clock(b_entry)} ({_percent(incoming, b_entry)})  "
            f"section {section_at(incoming, b_entry)}  "
            f"vocals {'yes' if _vocals_at_entry(incoming, b_entry) else 'no'}"
        ),
        (
            f"  exit vocal energy {energy_text}  quieter bar found {quieter}  "
            f"path {plan.vocal_path or 'plain'}  "
            f"spoken intro {'yes' if spoken_intro(incoming, b_entry) else 'no'}"
        ),
        (
            f"  move {plan.transition_type.value}  "
            f"stretch A {plan.stretch_outgoing * 100:+.1f}%  "
            f"B {plan.stretch_incoming * 100:+.1f}%  "
            f"meeting {'none' if plan.meeting_bpm is None else f'{plan.meeting_bpm:.1f}'}"
        ),
    ]
    if pre_seconds is not None and overlap_seconds is not None and post_seconds is not None:
        overlap_end = pre_seconds + overlap_seconds
        context_end = overlap_end + post_seconds
        lines.append(
            "  context "
            f"A {_clock(0)} to {_clock(pre_seconds)}, "
            f"overlap {_clock(pre_seconds)} to {_clock(overlap_end)}, "
            f"B {_clock(overlap_end)} to {_clock(context_end)}"
        )
    return "\n".join(lines)


def section_at(profile: SongProfile, time: float) -> str:
    """The structure label covering ``time``, or ``unknown``."""
    for section in profile.sections:
        if section.start - 1e-3 <= time <= section.end + 1e-3:
            return section.label
    return "unknown"


def spoken_intro(profile: SongProfile, entry: float) -> bool:
    """True when the entry falls in a vocal or spoken first eight seconds."""
    if entry >= 8.0 or not profile.vocal_activity:
        return False
    return vocals_active_between(profile, 0.0, min(8.0, profile.duration or 8.0))


def _vocals_at_exit(profile: SongProfile, time: float) -> bool:
    """True when the last beat before ``time`` is above the vocal threshold."""
    bpm = _local_bpm(profile, time)
    beat = 60.0 / bpm if bpm > 0 else 0.5
    return vocal_energy(profile, time - beat, time) >= VOCAL_THRESHOLD


def _vocals_at_entry(profile: SongProfile, time: float) -> bool:
    """True when the beat that starts at ``time`` is above the vocal threshold."""
    bpm = _local_bpm(profile, time)
    beat = 60.0 / bpm if bpm > 0 else 0.5
    return vocals_active_between(profile, time, time + beat)


def _vibe(
    outgoing: SongProfile,
    incoming: SongProfile,
    index: VectorIndex | None,
) -> tuple[float | None, float | None]:
    """Raw cosine similarity, and that score divided by A's best other candidate."""
    if not outgoing.embedding or not incoming.embedding:
        return None, None
    left = np.asarray(outgoing.embedding, dtype=np.float64)
    right = np.asarray(incoming.embedding, dtype=np.float64)
    raw = float(np.dot(left, right))
    if index is None:
        return raw, None
    others = index.search(left, k=max(len(index.ids), 1), exclude_ids={outgoing.song_id})
    best = max((score for _song_id, score in others), default=raw)
    if best <= 1e-9:
        return raw, None
    return raw, raw / best


def _energy_at(profile: SongProfile, time: float) -> float | None:
    """One sample of the stored energy curve."""
    curve = profile.energy_curve
    if not curve or profile.duration <= 0:
        return None
    index = int(time / profile.duration * len(curve))
    index = min(max(index, 0), len(curve) - 1)
    return float(curve[index])


def _local_bpm(profile: SongProfile, time: float) -> float:
    """Local tempo at ``time``, then the grid tempo."""
    from aidj.analyzer.local_tempo import get_local_tempo

    tempo = get_local_tempo(profile, time)
    if tempo is None and time > 0.25:
        tempo = get_local_tempo(profile, time - 0.25)
    if tempo is None and profile.grid_bpm:
        return float(profile.grid_bpm)
    return float(tempo or profile.bpm or 0.0)


def _midpoint(plan: MixPlan, a_exit: float) -> float:
    """A time inside the overlap, so a cue on a segment edge still has a tempo."""
    if plan.a_overlap_start is None:
        return a_exit
    return (plan.a_overlap_start + a_exit) / 2.0


def _played(profile: SongProfile, entry: float, exit_time: float) -> float:
    """Fraction of the song between two cue times."""
    if profile.duration <= 0:
        return 0.0
    return (exit_time - entry) / profile.duration


def _percent(profile: SongProfile, time: float) -> str:
    """``time`` as a percentage of the song."""
    if profile.duration <= 0:
        return "0%"
    return f"{100.0 * time / profile.duration:.0f}%"


def _clock(seconds: float) -> str:
    """Format seconds as m:ss."""
    total = max(0, int(round(seconds)))
    return f"{total // 60}:{total % 60:02d}"


def _song_name(profile: SongProfile) -> str:
    """The file name without its directory."""
    name = profile.file_path.replace("\\", "/").rsplit("/", 1)[-1]
    return name


def features_json(features: dict[str, object]) -> str:
    """Serialize feature values, including the settings object."""
    return json.dumps(features, sort_keys=True)
