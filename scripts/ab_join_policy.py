"""Render the same eight joins under both length policies, for a listening choice.

Each file is 40 seconds of the outgoing song, the join, then 40 seconds of the
incoming song. ``position_map.txt`` gives the times inside that file.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile

from aidj.analyzer.transition_map import format_position_map
from aidj.config import settings
from aidj.decision.moves import JOIN_POLICIES
from aidj.decision.rules_v0 import RulesV0, _ready
from aidj.engine.moves import render_prepared_move
from aidj.schemas import MixPlan, Play, SongProfile, TempoStrategy, TransitionType
from aidj.session.planner import SetPlanner
from aidj.store.database import list_songs

_SEED = 8
_JOINS = 8
_CONTEXT = 40.0


def main() -> int:
    """Write both policies and print the position map."""
    library = [song for song in list_songs() if _ready(song)]
    order = _song_order(library)
    if len(order) < 2:
        print("not enough ready songs")
        return 1
    folder = settings.data_dir / "output" / "ab_join"
    folder.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    by_id = {song.song_id: song for song in library}
    for policy in JOIN_POLICIES:
        plays = _plays(library, order, policy)
        lines.append(policy)
        for index in range(min(_JOINS, len(plays) - 1)):
            outgoing = plays[index]
            incoming = plays[index + 1]
            name = f"{policy}-{index + 1:02d}.wav"
            pre, overlap, post = _render(
                by_id[outgoing.song_id],
                by_id[incoming.song_id],
                outgoing,
                incoming,
                folder / name,
            )
            lines.append(
                _map(
                    by_id[outgoing.song_id],
                    by_id[incoming.song_id],
                    outgoing,
                    incoming,
                    name,
                    pre,
                    overlap,
                    post,
                )
            )
            print(lines[-1])
            print(f"  wrote {name}")
        lines.append("")
    text = "\n".join(lines)
    (folder / "position_map.txt").write_text(text, encoding="utf-8")
    print(f"wrote {folder / 'position_map.txt'}")
    return 0


def _song_order(library: list[SongProfile]) -> list[str]:
    """The song ids from one fixed-seed plan, so both policies use the same pairs."""
    planner = SetPlanner(library, RulesV0(), _SEED)
    planner.set_join_policy("fixed_10_15")
    order: list[str] = []
    while len(order) < _JOINS + 1:
        play = planner.next_play()
        if play is None:
            break
        order.append(play.song_id)
    return order


def _plays(
    library: list[SongProfile],
    order: list[str],
    policy: str,
    tempo_mode: str = "a_master",
) -> list[Play]:
    """Plan ``order`` again under ``policy`` and ``tempo_mode``."""
    planner = SetPlanner(library, RulesV0(), _SEED)
    planner.set_join_policy(policy)
    planner.set_tempo_mode(tempo_mode)
    by_id = {song.song_id: song for song in library}
    plays: list[Play] = []
    for song_id in order:
        play = planner.plan_specific(by_id[song_id])
        if play is None:
            break
        plays.append(play)
    return plays


def _render(
    outgoing: SongProfile,
    incoming: SongProfile,
    out_play: Play,
    in_play: Play,
    path: Path,
) -> tuple[float, float, float]:
    """Write one listening file. Returns the pre, overlap, and post lengths."""
    overlap = max(0.05, in_play.transition_seconds)
    exit_at = out_play.window_end
    overlap_start = max(out_play.window_start, exit_at - overlap)
    entry = in_play.window_start
    pre_from = max(0.0, overlap_start - _CONTEXT)
    post_to = entry + overlap + _CONTEXT
    out_audio, rate = _slice(outgoing, pre_from, exit_at)
    in_audio, in_rate = _slice(incoming, entry, post_to)
    rate = rate or in_rate or settings.sample_rate
    pre = out_audio[: max(1, int(round((overlap_start - pre_from) * rate)))]
    out_join = out_audio[pre.shape[0] :]
    in_join_samples = max(1, int(round(overlap * rate)))
    in_join = in_audio[: min(in_join_samples, in_audio.shape[0])]
    mixed = render_prepared_move(
        _kind(in_play.move),
        out_join,
        in_join,
        rate,
        bpm=outgoing.grid_bpm or outgoing.bpm or 120.0,
        stretch_outgoing=in_play.stretch_outgoing,
        stretch_incoming=in_play.stretch_incoming,
    ).audio
    mixed = _mono(mixed)
    post = in_audio[min(in_join_samples, in_audio.shape[0]) :]
    audio = np.concatenate([_mono(pre), mixed, _mono(post)])
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.99:
        audio = audio * (0.99 / peak)
    soundfile.write(path, np.asarray(audio, dtype=np.float32), rate)
    return pre.shape[0] / rate, mixed.shape[0] / rate, post.shape[0] / rate


def _map(
    outgoing: SongProfile,
    incoming: SongProfile,
    out_play: Play,
    in_play: Play,
    name: str,
    pre: float,
    overlap: float,
    post: float,
) -> str:
    """The position map for one file, plus the policy length."""
    bpm = outgoing.grid_bpm or outgoing.bpm or 120.0
    bar = 240.0 / float(bpm)
    plan = MixPlan(
        from_song=outgoing.song_id,
        to_song=incoming.song_id,
        mix_out_time=out_play.window_end,
        mix_in_time=in_play.window_start,
        duration_bars=max(1, int(round(in_play.transition_seconds / bar))),
        tempo_strategy=TempoStrategy.match,
        transition_type=_kind(in_play.move),
        a_overlap_start=max(
            out_play.window_start,
            out_play.window_end - in_play.transition_seconds,
        ),
        a_exit=out_play.window_end,
        b_entry=in_play.window_start,
        b_overlap_end=in_play.window_start + in_play.transition_seconds,
        overlap_bars=max(1, int(round(in_play.transition_seconds / bar))),
        tempo_ratio=(incoming.grid_bpm or incoming.bpm or bpm) / float(bpm),
        stretch_outgoing=in_play.stretch_outgoing,
        stretch_incoming=in_play.stretch_incoming,
    )
    body = format_position_map(
        outgoing,
        incoming,
        plan,
        pre_seconds=pre,
        overlap_seconds=overlap,
        post_seconds=post,
    )
    header = (
        f"{name}  L {in_play.transition_seconds:.2f}s  "
        f"entry {in_play.entry_point:.2f}  takeover {in_play.main_start:.2f}"
    )
    return header + "\n" + body


def _slice(profile: SongProfile, start: float, end: float) -> tuple[np.ndarray, int]:
    """Mono samples from the cached wav between ``start`` and ``end``."""
    source = settings.cache_dir / f"{profile.file_hash}.wav"
    info = soundfile.info(source)
    begin = max(0, int(round(start * info.samplerate)))
    finish = min(info.frames, max(begin + 1, int(round(end * info.samplerate))))
    audio, rate = soundfile.read(source, start=begin, stop=finish, dtype="float32", always_2d=True)
    return np.mean(audio, axis=1).astype(np.float32), int(rate)


def _mono(audio: np.ndarray) -> np.ndarray:
    """One channel."""
    array = np.asarray(audio, dtype=np.float32)
    if array.ndim == 1:
        return array
    return np.mean(array, axis=0).astype(np.float32)


def _kind(move: str) -> TransitionType:
    """The move name as the mixer enum. An empty move becomes a long crossfade."""
    try:
        return TransitionType(move)
    except ValueError:
        return TransitionType.long_crossfade


if __name__ == "__main__":
    sys.exit(main())
