"""Turn a planned play into log rows. Nothing here touches the audio callback."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from aidj.decision.rules_v0 import _cosine, _score
from aidj.logs.writer import active
from aidj.schemas import Play, SongProfile

_DROPS = {
    "echo_cut_drop",
    "filter_sweep_bass_kill_drop",
    "buildup_drop",
}


def note_plan(
    *,
    play_index: int,
    current: SongProfile | None,
    chosen: SongProfile,
    play: Play,
    policy: str,
    tempo_mode: str,
    move_reason: str,
    downgraded_from: str,
    downgrade_reason: str,
    match_quality: float,
    candidates: list[dict[str, Any]],
    probability: float,
    draw_index: int,
    previous: Play | None,
    round_index: int,
    postponed: list[str],
    round_started: bool,
) -> None:
    """Write the plan events, the play row, and the join dossier for one choice."""
    run = active()
    if run is None:
        return
    try:
        _write(
            run,
            play_index=play_index,
            current=current,
            chosen=chosen,
            play=play,
            policy=policy,
            tempo_mode=tempo_mode,
            move_reason=move_reason,
            downgraded_from=downgraded_from,
            downgrade_reason=downgrade_reason,
            match_quality=match_quality,
            candidates=candidates,
            probability=probability,
            draw_index=draw_index,
            previous=previous,
            round_index=round_index,
            postponed=postponed,
            round_started=round_started,
        )
    except Exception:
        return


def note_placed(
    play_index: int,
    mix_start: float,
    mix_end: float,
    *,
    previous_index: int | None = None,
    solo_seconds: float = 0.0,
    audible_seconds: float = 0.0,
) -> None:
    """Record that a play reached the master timeline."""
    run = active()
    if run is None:
        return
    try:
        if previous_index:
            run.event(
                "play.ended",
                play=previous_index,
                solo_seconds=round(solo_seconds, 3),
                audible_seconds=round(audible_seconds, 3),
            )
        run.event("play.started", play=play_index, mix_t_start=round(mix_start, 3))
        run.update_play(
            play_index,
            mix_t_start=f"{mix_start:.3f}",
            mix_t_end=f"{mix_end:.3f}",
        )
    except Exception:
        return


def note_rendered(
    play_index: int,
    join_id: str,
    *,
    mix_start: float,
    overlap_seconds: float,
    render_seconds: float,
    audio: np.ndarray | None = None,
    sample_rate: int = 44100,
    lock_max_ms: float | None = None,
    lock_median_ms: float | None = None,
    stage: str = "join",
) -> None:
    """Record a rendered overlap. Called from the producer, never the callback."""
    run = active()
    if run is None or overlap_seconds <= 0 or not join_id:
        return
    try:
        stats = overlap_stats(audio, sample_rate) if audio is not None else {}
        takeover = mix_start + overlap_seconds
        run.event(
            "join.rendered",
            join=join_id,
            play=play_index,
            seconds=round(overlap_seconds, 3),
            render_seconds=round(render_seconds, 3),
        )
        run.event("join.started", join=join_id, play=play_index)
        run.event(
            "join.finished",
            join=join_id,
            play=play_index,
            render_seconds=round(render_seconds, 3),
        )
        run.event(
            "render.timing",
            play=play_index,
            join=join_id,
            stage=stage,
            seconds=round(render_seconds, 3),
            cache_hit=False,
        )
        fields: dict[str, Any] = {
            "mix_t_overlap": round(mix_start, 3),
            "mix_t_takeover": round(takeover, 3),
            "mix_t_exit": round(takeover, 3),
            "render_seconds": round(render_seconds, 3),
        }
        fields.update({f"audio_{key}": value for key, value in stats.items()})
        if lock_max_ms is not None:
            fields["beat_lock_max_ms"] = f"{lock_max_ms:.1f}"
            fields["beat_lock_median_ms"] = f"{(lock_median_ms or 0.0):.1f}"
        run.update_join(join_id, **fields)
    except Exception:
        return


def attach_locks(plays: list[Play], locks: list[Any]) -> None:
    """Copy beat-lock numbers onto the join rows. No-op when nothing is logging."""
    run = active()
    if run is None:
        return
    try:
        for index, lock in enumerate(locks, start=1):
            if index < 2:
                continue
            maximum = getattr(lock, "maximum_ms", None)
            median = getattr(lock, "median_ms", None)
            if maximum is None:
                continue
            run.update_join(
                f"j{index:04d}",
                beat_lock_max_ms=f"{float(maximum):.1f}",
                beat_lock_median_ms=f"{float(median or 0.0):.1f}",
            )
    except Exception:
        return


def note_mix(
    play_index: int,
    join_id: str,
    *,
    mix_start: float,
    mix_end: float,
    overlap_seconds: float,
    render_seconds: float,
    audio: np.ndarray | None = None,
    sample_rate: int = 44100,
) -> None:
    """Record when a planned play and its join reached the timeline."""
    run = active()
    if run is None:
        return
    try:
        run.event(
            "play.started",
            play=play_index,
            mix_t_start=round(mix_start, 3),
        )
        run.update_play(
            play_index,
            mix_t_start=f"{mix_start:.3f}",
            mix_t_end=f"{mix_end:.3f}",
        )
        if overlap_seconds <= 0 or not join_id:
            return
        stats = overlap_stats(audio, sample_rate) if audio is not None else {}
        takeover = mix_start + overlap_seconds
        run.event("join.started", join=join_id, play=play_index, mix_t=round(mix_start, 3))
        run.event(
            "join.finished",
            join=join_id,
            play=play_index,
            mix_t=round(takeover, 3),
            render_seconds=round(render_seconds, 3),
        )
        run.update_join(
            join_id,
            mix_t_overlap=round(mix_start, 3),
            mix_t_takeover=round(takeover, 3),
            mix_t_exit=round(takeover, 3),
            **{f"audio_{key}": value for key, value in stats.items()},
        )
    except Exception:
        return


def overlap_stats(audio: np.ndarray, sample_rate: int) -> dict[str, float | int]:
    """Peak, RMS, clipped samples, and the share of energy under about 200 Hz."""
    data = np.asarray(audio, dtype=np.float64)
    if data.size == 0:
        return {"peak": 0.0, "rms": 0.0, "bass_share": 0.0, "clipped": 0}
    if data.ndim == 2:
        data = np.mean(data, axis=0)
    peak = float(np.max(np.abs(data)))
    rms = float(np.sqrt(np.mean(np.square(data))))
    clipped = int(np.sum(np.abs(data) >= 0.99))
    width = max(1, int(sample_rate / 200))
    kernel = np.ones(width, dtype=np.float64) / width
    low = np.convolve(data, kernel, mode="valid")
    low_rms = float(np.sqrt(np.mean(np.square(low)))) if low.size else 0.0
    share = low_rms / rms if rms > 1e-9 else 0.0
    return {
        "peak": round(peak, 4),
        "rms": round(rms, 4),
        "bass_share": round(share, 4),
        "clipped": clipped,
    }


def candidate_rows(
    current: SongProfile,
    pool: list[SongProfile],
    library: list[SongProfile],
    blocked: set[str],
    chosen_id: str,
    recent_songs: set[str] | None = None,
) -> tuple[list[dict[str, Any]], float, int]:
    """The top five matches, the chosen song's pick probability, and its draw index."""
    rows: list[dict[str, Any]] = []
    for song in pool:
        parts = _score(current, song, library)
        raw = 0.0
        if current.embedding and song.embedding:
            raw = _cosine(current.embedding, song.embedding)
        recent = recent_songs or set()
        rows.append(
            {
                "song": _short(song),
                "title": Path(song.file_path).name,
                "total": round(float(parts.get("total", 0.0)), 4),
                "tempo": round(float(parts.get("tempo", 0.0)), 4),
                "vibe_raw": round(raw, 4),
                "vibe_relative": round(float(parts.get("vibe", 0.0)), 4),
                "energy": round(float(parts.get("energy", 0.0)), 4),
                "key": None if parts.get("key") is None else round(float(parts["key"]), 4),
                "key_confidence": song.key_confidence,
                "penalty_pair": song.song_id in blocked and song.song_id not in recent,
                "penalty_song": song.song_id in recent,
                "penalty_move": False,
                "chosen": song.song_id == chosen_id,
            }
        )
    rows.sort(key=lambda item: item["total"], reverse=True)
    top = rows[:5]
    weights = [math.exp(item["total"] / 0.15) for item in top[:3]]
    total = sum(weights) or 1.0
    chosen_at = next((index for index, item in enumerate(top) if item["chosen"]), 0)
    probability = weights[chosen_at] / total if chosen_at < len(weights) else 0.0
    return top, round(probability, 4), chosen_at


def _write(
    run: Any,
    *,
    play_index: int,
    current: SongProfile | None,
    chosen: SongProfile,
    play: Play,
    policy: str,
    tempo_mode: str,
    move_reason: str,
    downgraded_from: str,
    downgrade_reason: str,
    match_quality: float,
    candidates: list[dict[str, Any]],
    probability: float,
    draw_index: int,
    previous: Play | None,
    round_index: int,
    postponed: list[str],
    round_started: bool,
) -> None:
    """Emit the events and rows for one planned play."""
    if round_started:
        run.event("round.started", round=round_index, postponed=postponed)
    title = Path(chosen.file_path).name
    song = _short(chosen)
    run.event(
        "plan.window",
        play=play_index,
        song=song,
        title=title,
        window_id=play.entry_type,
        entry_type=play.entry_type,
        entry_point=round(play.entry_point, 3),
        main_start=round(play.main_start, 3),
        chosen_end=round(play.planned_end, 3),
        reason=play.end_reason,
        solo_seconds=round(max(0.0, play.planned_end - play.main_start), 3),
        bars=round(play.bars, 3),
    )
    solo = max(0.0, play.planned_end - play.main_start)
    audible = max(0.0, play.planned_end - play.window_start)
    exit_at = play.planned_end + play.transition_seconds
    run.add_play(
        {
            "play": play_index,
            "round": play.round_index,
            "song": song,
            "title": title,
            "window_id": play.entry_type,
            "entry_type": play.entry_type,
            "entry_point": f"{play.entry_point:.3f}",
            "entry_point_clock": _clock(play.entry_point),
            "main_start": f"{play.main_start:.3f}",
            "main_start_clock": _clock(play.main_start),
            "planned_end": f"{play.planned_end:.3f}",
            "planned_end_clock": _clock(play.planned_end),
            "exit": f"{exit_at:.3f}",
            "exit_clock": _clock(exit_at),
            "solo_seconds": f"{solo:.3f}",
            "audible_seconds": f"{audible:.3f}",
            "bars": f"{play.bars:.2f}",
            "entry_ratio": f"{1.0 + play.stretch_incoming:.4f}",
            "exit_ratio": "",
            "mix_t_start": "",
            "mix_t_end": "",
        }
    )
    if current is None:
        return
    join_id = f"j{play_index:04d}"
    run.event(
        "plan.candidates",
        play=play_index,
        round=round_index,
        song=_short(current),
        title=Path(current.file_path).name,
        candidates=candidates,
        chosen=song,
        probability=probability,
        draw_index=draw_index,
    )
    dossier = _dossier(
        join_id,
        play_index,
        current,
        chosen,
        play,
        previous,
        policy,
        tempo_mode,
        move_reason,
        match_quality,
    )
    vocals = dossier["b"]["vocals"]
    reliable = bool(dossier["a"]["reliable"] and dossier["b"]["reliable"])
    run.add_join(
        {
            "join_id": join_id,
            "play_a": play_index - 1,
            "play_b": play_index,
            "title_a": Path(current.file_path).name,
            "title_b": title,
            "song_a": _short(current),
            "song_b": song,
            "move": play.move,
            "policy": policy,
            "tempo_mode": tempo_mode,
            "move_reason": move_reason,
            "length_reason": play.end_reason,
            "length_seconds": f"{play.transition_seconds:.3f}",
            "length_bars": f"{_bars(play.transition_seconds, _bpm(current)):.2f}",
            "tempo_ratio": f"{dossier['pair']['tempo_ratio']:.4f}",
            "beat_lock_max_ms": "",
            "beat_lock_median_ms": "",
            "vocals": vocals,
            "match_quality": f"{match_quality:.3f}",
            "downgraded_from": downgraded_from,
            "downgrade_reason": downgrade_reason,
            "reliable": reliable,
        },
        dossier,
    )
    run.event(
        "join.planned",
        play=play_index,
        join=join_id,
        song=song,
        title=title,
        move=play.move,
        seconds=round(play.transition_seconds, 3),
        reason=move_reason,
        vocals=vocals,
    )
    if downgraded_from:
        run.event(
            "join.downgraded",
            play=play_index,
            join=join_id,
            **{"from": downgraded_from, "to": play.move, "reason": downgrade_reason},
        )


def _dossier(
    join_id: str,
    play_index: int,
    current: SongProfile,
    chosen: SongProfile,
    play: Play,
    previous: Play | None,
    policy: str,
    tempo_mode: str,
    move_reason: str,
    match_quality: float,
) -> dict[str, Any]:
    """The full join record. Beat-lock numbers are filled in when the join is heard."""
    length = play.transition_seconds
    a_start = previous.planned_end if previous is not None else 0.0
    b_start = play.window_start
    b_end = play.main_start
    parts = _score(current, chosen, [current, chosen])
    raw = 0.0
    if current.embedding and chosen.embedding:
        raw = _cosine(current.embedding, chosen.embedding)
    ratio = 1.0 + play.stretch_incoming
    if not play.stretch_incoming:
        ratio = _tempo_ratio(current, chosen)
    return {
        "join_id": join_id,
        "play_a": play_index - 1,
        "play_b": play_index,
        "title_a": Path(current.file_path).name,
        "title_b": Path(chosen.file_path).name,
        "song_a": _short(current),
        "song_b": _short(chosen),
        "song_id_a": current.song_id,
        "song_id_b": chosen.song_id,
        "move": play.move,
        "policy": policy,
        "tempo_mode": tempo_mode,
        "move_reason": move_reason,
        "length_reason": play.end_reason,
        "length_seconds": round(length, 3),
        "length_bars": round(_bars(length, _bpm(current)), 3),
        "mix_t_overlap": None,
        "mix_t_takeover": None,
        "mix_t_exit": None,
        "a": _side(current, a_start, a_start + length, 1.0 + play.stretch_outgoing),
        "b": _side(chosen, b_start, b_end, 1.0 + play.stretch_incoming),
        "pair": {
            "tempo_ratio": round(_tempo_ratio(current, chosen), 4),
            "vibe_raw": round(raw, 4),
            "vibe_relative": round(float(parts.get("vibe", 0.0)), 4),
            "match_quality": round(match_quality, 4),
            "camelot_distance": _camelot_distance(current.camelot_code, chosen.camelot_code),
            "energy_step": round(_energy(chosen) - _energy(current), 4),
        },
        "beats": {
            "a_out_ms": _mapped_beats(
                current, a_start, a_start + length, 1.0 + play.stretch_outgoing
            ),
            "b_out_ms": _mapped_beats(chosen, b_start, b_end, 1.0 + play.stretch_incoming),
            "a_downbeat_out_ms": _first_downbeat(
                current, a_start, a_start + length, 1.0 + play.stretch_outgoing
            ),
            "b_downbeat_out_ms": _first_downbeat(
                chosen, b_start, b_end, 1.0 + play.stretch_incoming
            ),
            "lock_max_ms": None,
            "lock_median_ms": None,
        },
        "audio": {
            "peak": None,
            "rms": None,
            "bass_share": None,
            "clipped": None,
            "render_seconds": None,
        },
        "held_ratio": round(ratio, 4),
    }


def _side(song: SongProfile, start: float, end: float, ratio: float) -> dict[str, Any]:
    """One song's side of the overlap."""
    mean, peak = _vocals(song, start, end)
    return {
        "file_start": round(start, 3),
        "file_end": round(end, 3),
        "section_start": _section(song, start),
        "section_end": _section(song, end),
        "local_bpm": _bpm(song),
        "grid_bpm": song.grid_bpm,
        "stretch_start": round(ratio, 4),
        "stretch_middle": round(ratio, 4),
        "stretch_end": round(ratio, 4),
        "reliable": _reliable(song, start, end),
        "beat_quality": song.beat_quality,
        "vocals": _vocal_label(song),
        "vocal_mean": mean,
        "vocal_max": peak,
        "key": song.key,
        "camelot": song.camelot_code,
        "key_confidence": song.key_confidence,
        "energy": round(_energy(song), 4),
    }


def _mapped_beats(song: SongProfile, start: float, end: float, ratio: float) -> list[float]:
    """Beat times inside the overlap, as milliseconds on the output timeline."""
    rate = ratio if ratio > 1e-6 else 1.0
    times = [beat for beat in song.beat_times if start <= beat <= end]
    return [round((beat - start) / rate * 1000.0, 1) for beat in times[:64]]


def _first_downbeat(song: SongProfile, start: float, end: float, ratio: float) -> float | None:
    """The first downbeat in the overlap, in output milliseconds."""
    rate = ratio if ratio > 1e-6 else 1.0
    for beat in song.downbeat_times:
        if start <= beat <= end:
            return round((beat - start) / rate * 1000.0, 1)
    return None


def _vocals(song: SongProfile, start: float, end: float) -> tuple[float | None, float | None]:
    """Mean and maximum vocal activity inside the span."""
    if end <= start or not song.vocal_activity:
        return None, None
    begin = max(0, int(start / 0.5))
    stop = min(len(song.vocal_activity), int(math.ceil(end / 0.5)))
    chunk = song.vocal_activity[begin:stop]
    if not chunk:
        return None, None
    return round(sum(chunk) / len(chunk), 4), round(max(chunk), 4)


def _vocal_label(song: SongProfile) -> str:
    """``stems``, ``estimate``, or ``unknown``."""
    if song.stem_paths.get("vocals"):
        return "stems"
    if song.vocal_estimated and song.vocal_activity:
        return "estimate"
    return "unknown"


def _reliable(song: SongProfile, start: float, end: float) -> bool:
    """True when the span sits inside one reliable grid region."""
    if end < start:
        start, end = end, start
    return any(region.start <= start and end <= region.end for region in song.grid_reliable_regions)


def _section(song: SongProfile, time: float) -> str:
    """The section label at ``time``, or an empty string."""
    for section in song.sections:
        if section.start <= time <= section.end:
            return section.label
    return ""


def _energy(song: SongProfile) -> float:
    """Mean of the energy curve. Missing curves count as silence."""
    if not song.energy_curve:
        return 0.0
    return sum(song.energy_curve) / len(song.energy_curve)


def _tempo_ratio(current: SongProfile, chosen: SongProfile) -> float:
    """Incoming grid tempo divided by the outgoing grid tempo."""
    outgoing = _bpm(current)
    if outgoing <= 0:
        return 1.0
    return _bpm(chosen) / outgoing


def _bpm(song: SongProfile) -> float:
    """Grid tempo, then the display tempo."""
    if song.grid_bpm:
        return float(song.grid_bpm)
    if song.bpm:
        return float(song.bpm)
    return 120.0


def _bars(seconds: float, bpm: float) -> float:
    """How many bars ``seconds`` is at ``bpm``."""
    if bpm <= 0:
        return 0.0
    return seconds * bpm / 240.0


def _camelot_distance(left: str | None, right: str | None) -> int | None:
    """Steps around the Camelot wheel. A different letter adds one step."""
    if not left or not right or len(left) < 2 or len(right) < 2:
        return None
    try:
        a_number = int(left[:-1])
        b_number = int(right[:-1])
    except ValueError:
        return None
    steps = min((a_number - b_number) % 12, (b_number - a_number) % 12)
    if left[-1] != right[-1]:
        steps += 1
    return steps


def _short(song: SongProfile) -> str:
    """The first 8 characters of the file hash."""
    return (song.file_hash or song.song_id)[:8]


def _clock(seconds: float) -> str:
    """``seconds`` as m:ss."""
    whole = max(0, int(round(seconds)))
    return f"{whole // 60}:{whole % 60:02d}"


def is_blend(move: str) -> bool:
    """True for a join that plays both songs together and is not a drop."""
    return bool(move) and move not in _DROPS


def is_risky(row: dict[str, Any]) -> bool:
    """The joins the report lists as worth hearing again."""
    move = str(row.get("move", ""))
    try:
        length = float(row.get("length_seconds") or 0.0)
    except (TypeError, ValueError):
        length = 0.0
    vocals = str(row.get("vocals", ""))
    try:
        lock = float(row.get("beat_lock_max_ms") or 0.0)
    except (TypeError, ValueError):
        lock = 0.0
    reliable = str(row.get("reliable", "")).lower()
    if move == "long_crossfade" and length > 4:
        return True
    if vocals == "unknown" and is_blend(move) and length > 4:
        return True
    if lock > 10:
        return True
    if row.get("downgraded_from"):
        return True
    return reliable in {"false", "0"}
