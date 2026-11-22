"""Click overlays and a join audit. This script does not change any mix rule.

A click file is 40 seconds with the join in the middle. Outgoing beats are a
high tone and incoming beats are a low tone, placed with the same tempo maps
the mixer uses. The plain file is that join with no clicks.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile

from aidj.analyzer.stems import vocals_active_between
from aidj.analyzer.vocal_estimate import vocal_mode
from aidj.analyzer.window_options import span_inside_reliable
from aidj.config import settings
from aidj.decision.rules_v0 import _ready
from aidj.engine.beat_lock import LOCK_LIMIT_MS, BeatLock, correct_planned
from aidj.engine.moves import render_prepared_move
from aidj.engine.time_map import TempoMap, curve_for_stretches, map_window
from aidj.schemas import Play, SongProfile, TransitionType
from aidj.session.dryrun import plan_minutes, plan_rounds, write_set_log
from aidj.store.database import list_songs

logger = logging.getLogger(__name__)

_HIGH_HZ = 1760.0
_LOW_HZ = 220.0
_CLICK_SECONDS = 0.02
_TOTAL_SECONDS = 40.0
_BEATMATCHED = frozenset(
    {
        "lowcut_layer_bass_swap",
        "filter_sweep_bass_kill_drop",
        "buildup_drop",
    }
)
_DROPS = frozenset(
    {
        "echo_cut_drop",
        "filter_sweep_bass_kill_drop",
        "buildup_drop",
    }
)


@dataclass(frozen=True)
class JoinFacts:
    """The numbers printed for one join."""

    index: int
    outgoing: str
    incoming: str
    outgoing_bpm: float
    incoming_bpm: float
    stretch_outgoing: float
    stretch_incoming: float
    move: str
    seconds: float
    bars: float
    tempo_mode: str
    outgoing_reliable: bool
    incoming_reliable: bool
    outgoing_vocals: str
    incoming_vocals: str
    beat_lock_max_ms: float
    beat_lock_median_ms: float
    exit_clock: str
    exit_percent: float
    entry_clock: str
    entry_percent: float
    downgraded: bool
    risky: bool
    tempo_gap: float
    both_vocals_no_stems: bool

    def line(self) -> str:
        """One block of text for the log and the manifest."""
        return "\n".join(
            [
                f"join {self.index}  {self.outgoing} -> {self.incoming}",
                (
                    f"  bpm {self.outgoing_bpm:.1f} -> {self.incoming_bpm:.1f}"
                    f"  gap {self.tempo_gap * 100:.1f}%"
                ),
                (
                    f"  stretch out {self.stretch_outgoing * 100:+.2f}%"
                    f"  in {self.stretch_incoming * 100:+.2f}%"
                ),
                f"  move {self.move or 'none'}",
                f"  length {self.seconds:.2f}s  {self.bars:.2f} bars",
                f"  tempo mode {self.tempo_mode}",
                (
                    f"  reliable out {'yes' if self.outgoing_reliable else 'no'}"
                    f"  in {'yes' if self.incoming_reliable else 'no'}"
                ),
                f"  vocals out {self.outgoing_vocals}  in {self.incoming_vocals}",
                (
                    f"  beat lock max {self.beat_lock_max_ms:.1f} ms"
                    f"  median {self.beat_lock_median_ms:.1f} ms"
                ),
                f"  exit {self.exit_clock} ({self.exit_percent:.0f}%)",
                f"  entry {self.entry_clock} ({self.entry_percent:.0f}%)",
                f"  downgraded {'yes' if self.downgraded else 'no'}",
                f"  risky {'yes' if self.risky else 'no'}",
            ]
        )


def examine(
    plays: list[Play],
    library: dict[str, SongProfile],
) -> tuple[list[Play], list[JoinFacts]]:
    """Correct each join once and describe what would be rendered."""
    if not plays:
        return [], []
    aligned = [plays[0]]
    facts: list[JoinFacts] = []
    for incoming in plays[1:]:
        outgoing = aligned[-1]
        out_song = library.get(outgoing.song_id)
        in_song = library.get(incoming.song_id)
        if out_song is None or in_song is None:
            aligned.append(incoming)
            continue
        corrected, lock = correct_planned(
            outgoing,
            incoming,
            out_song,
            in_song,
            announce=False,
        )
        facts.append(
            _facts(
                len(facts) + 1,
                outgoing,
                corrected,
                out_song,
                in_song,
                lock,
                downgraded=corrected.move != incoming.move,
            )
        )
        aligned.append(corrected)
    return aligned, facts


def format_audit(title: str, facts: list[JoinFacts]) -> str:
    """Shares for one planned set: moves, lengths, vocals, grids, and risk."""
    total = len(facts)
    lines = [title, f"joins {total}"]
    if total == 0:
        lines.append("no joins")
        return "\n".join(lines)
    lines.append("moves  " + _counts(facts, lambda item: item.move or "none"))
    lines.append("lengths  " + _counts(facts, lambda item: f"{_bucket(item.seconds):.1f}s"))
    unknown = sum(1 for item in facts if _unknown_vocals(item))
    reliable = sum(1 for item in facts if item.outgoing_reliable and item.incoming_reliable)
    downgraded = sum(1 for item in facts if item.downgraded)
    long_fade = sum(1 for item in facts if item.move == "long_crossfade")
    vocal_clash = sum(1 for item in facts if item.both_vocals_no_stems)
    risky = sum(1 for item in facts if item.risky)
    gaps = [item.tempo_gap for item in facts]
    lines.append(f"unknown vocals  {_share(unknown, total)}")
    lines.append(f"overlap inside a reliable stretch on both songs  {_share(reliable, total)}")
    lines.append(
        "tempo gap  "
        f"min {min(gaps) * 100:.1f}%  median {_median(gaps) * 100:.1f}%  "
        f"p90 {_percentile(gaps, 0.9) * 100:.1f}%  max {max(gaps) * 100:.1f}%"
    )
    lines.append(f"tempo gap over 3%  {_share(sum(1 for gap in gaps if gap > 0.03), total)}")
    lines.append(f"tempo gap over 6%  {_share(sum(1 for gap in gaps if gap > 0.06), total)}")
    lines.append(f"tempo gap over 8%  {_share(sum(1 for gap in gaps if gap > 0.08), total)}")
    lines.append(f"downgraded by the beat-lock check  {_share(downgraded, total)}")
    lines.append(f"long_crossfade  {_share(long_fade, total)}")
    lines.append(
        "both songs vocal in the overlap and neither has a vocal stem  "
        f"{vocal_clash}"
    )
    lines.append(
        "risky (non-locked long blend, or unknown vocals on a blend longer than 4 s)  "
        f"{_share(risky, total)}"
    )
    return "\n".join(lines)


def is_risky(move: str, seconds: float, vocals_known: bool, beat_lock_max_ms: float) -> bool:
    """A long unlocked blend, or a blend over 4 s when vocals are not from stems."""
    if move == "long_crossfade":
        return True
    if move in _BEATMATCHED and beat_lock_max_ms > LOCK_LIMIT_MS and seconds > 4.0:
        return True
    return (not vocals_known) and move not in _DROPS and seconds > 4.0


def pick_examples(facts: list[JoinFacts]) -> list[JoinFacts]:
    """Two beat-matched joins, two echo cuts, and two long crossfades."""
    chosen: list[JoinFacts] = []
    chosen.extend(_take(facts, lambda item: item.move in _BEATMATCHED, 2))
    chosen.extend(_take(facts, lambda item: item.move == "echo_cut_drop", 2))
    chosen.extend(_take(facts, lambda item: item.move == "long_crossfade", 2))
    return chosen


def collect_examples(
    groups: list[tuple[list[Play], list[JoinFacts]]],
) -> list[tuple[list[Play], JoinFacts]]:
    """Six joins, preferring the earlier group when a kind is already filled."""
    selected: list[tuple[list[Play], JoinFacts]] = []
    seen: set[tuple[str, str, str]] = set()
    quotas = (
        (lambda item: item.move in _BEATMATCHED, 2),
        (lambda item: item.move == "echo_cut_drop", 2),
        (lambda item: item.move == "long_crossfade", 2),
    )
    for test, count in quotas:
        got = 0
        for plays, facts in groups:
            for fact in facts:
                if got >= count or not test(fact):
                    continue
                key = (fact.outgoing, fact.incoming, fact.move)
                if key in seen:
                    continue
                seen.add(key)
                selected.append((plays, fact))
                got += 1
    return selected


def render_join_files(
    outgoing: SongProfile,
    incoming: SongProfile,
    out_play: Play,
    in_play: Play,
    folder: Path,
    stem: str,
    *,
    audio_for: dict[str, np.ndarray] | None = None,
    sample_rate: int | None = None,
) -> tuple[Path, Path]:
    """Write the plain 40 s join and the same join with beat clicks."""
    rate = settings.sample_rate if sample_rate is None else sample_rate
    out_audio = _window_audio(outgoing, out_play, audio_for, rate)
    in_audio = _window_audio(incoming, in_play, audio_for, rate)
    out_curve = curve_for_stretches(
        out_audio.shape[0] / rate,
        _bpm_at(outgoing, out_play.window_end),
        out_play.stretch_incoming,
        in_play.stretch_outgoing,
        out_play.transition_seconds,
        in_play.transition_seconds,
    )
    in_curve = curve_for_stretches(
        in_audio.shape[0] / rate,
        _bpm_at(incoming, in_play.window_start),
        in_play.stretch_incoming,
        0.0,
        in_play.transition_seconds,
        0.0,
    )
    out_mapped = map_window(out_audio, rate, out_curve)
    in_mapped = map_window(in_audio, rate, in_curve)
    overlap = min(
        out_mapped.exit_samples or int(in_play.transition_seconds * rate),
        in_mapped.entry_samples or int(in_play.transition_seconds * rate),
        out_mapped.audio.shape[0],
        in_mapped.audio.shape[0],
    )
    overlap = max(1, overlap)
    mixed = render_prepared_move(
        _kind(in_play.move),
        out_mapped.audio[-overlap:],
        in_mapped.audio[:overlap],
        rate,
        bpm=_bpm_at(outgoing, out_play.window_end),
    ).audio
    mixed = np.asarray(mixed, dtype=np.float32).reshape(-1)
    plain, overlap_at = _center(out_mapped.audio, mixed, in_mapped.audio, overlap, rate)
    high = _file_times(
        outgoing, out_play, out_curve, out_mapped.audio.shape[0], overlap, overlap_at, rate
    )
    low = _file_times(incoming, in_play, in_curve, 0, overlap, overlap_at, rate)
    clicks = _click_bed(plain.shape[0], rate, high, low)
    clicked = _limit(plain + clicks)
    plain = _limit(plain)
    folder.mkdir(parents=True, exist_ok=True)
    plain_path = folder / f"{stem}_plain.wav"
    click_path = folder / f"{stem}_clicks.wav"
    soundfile.write(plain_path, plain, rate)
    soundfile.write(click_path, clicked, rate)
    return plain_path, click_path


def _facts(
    index: int,
    outgoing: Play,
    incoming: Play,
    out_song: SongProfile,
    in_song: SongProfile,
    lock: BeatLock,
    *,
    downgraded: bool,
) -> JoinFacts:
    """Numbers for the join that enters ``incoming``."""
    out_bpm = _bpm_at(out_song, outgoing.window_end)
    in_bpm = _bpm_at(in_song, incoming.window_start)
    gap = abs(_aligned_ratio(out_bpm, in_bpm) - 1.0)
    bar = 240.0 / out_bpm if out_bpm > 0 else 2.0
    out_span = (outgoing.window_end - incoming.transition_seconds, outgoing.window_end)
    in_span = (incoming.window_start, incoming.window_start + incoming.transition_seconds)
    out_vocals = vocal_mode(out_song)
    in_vocals = vocal_mode(in_song)
    known = out_vocals == "stems" and in_vocals == "stems"
    both_hot = vocals_active_between(out_song, out_span[0], out_span[1]) and vocals_active_between(
        in_song, in_span[0], in_span[1]
    )
    no_stem_file = not out_song.stem_paths.get("vocals") and not in_song.stem_paths.get("vocals")
    return JoinFacts(
        index=index,
        outgoing=Path(out_song.file_path).name,
        incoming=Path(in_song.file_path).name,
        outgoing_bpm=out_bpm,
        incoming_bpm=in_bpm,
        stretch_outgoing=incoming.stretch_outgoing,
        stretch_incoming=incoming.stretch_incoming,
        move=incoming.move,
        seconds=incoming.transition_seconds,
        bars=incoming.transition_seconds / bar,
        tempo_mode=_tempo_mode(incoming),
        outgoing_reliable=span_inside_reliable(out_song, out_span[0], out_span[1]),
        incoming_reliable=span_inside_reliable(in_song, in_span[0], in_span[1]),
        outgoing_vocals=out_vocals,
        incoming_vocals=in_vocals,
        beat_lock_max_ms=lock.maximum_ms,
        beat_lock_median_ms=lock.median_ms,
        exit_clock=_clock(outgoing.window_end),
        exit_percent=_percent(outgoing.window_end, out_song.duration),
        entry_clock=_clock(incoming.window_start),
        entry_percent=_percent(incoming.window_start, in_song.duration),
        downgraded=downgraded,
        risky=is_risky(incoming.move, incoming.transition_seconds, known, lock.maximum_ms),
        tempo_gap=gap,
        both_vocals_no_stems=both_hot and no_stem_file,
    )


def _tempo_mode(play: Play) -> str:
    """The current engine meets in the middle whenever either song is stretched."""
    if abs(play.stretch_outgoing) > 0.001 or abs(play.stretch_incoming) > 0.001:
        return "meet_middle"
    return "own_tempo"


def _unknown_vocals(item: JoinFacts) -> bool:
    """True when either song has no stem-based vocal activity."""
    return item.outgoing_vocals != "stems" or item.incoming_vocals != "stems"


def _aligned_ratio(outgoing_bpm: float, incoming_bpm: float) -> float:
    """Incoming tempo over outgoing tempo, after the closer half or double."""
    if outgoing_bpm <= 0 or incoming_bpm <= 0:
        return 1.0
    best = incoming_bpm / outgoing_bpm
    best_distance = abs(best - 1.0)
    for factor in (0.5, 2.0):
        ratio = (incoming_bpm * factor) / outgoing_bpm
        distance = abs(ratio - 1.0)
        if distance < best_distance:
            best, best_distance = ratio, distance
    return best


def _center(
    outgoing: np.ndarray,
    mixed: np.ndarray,
    incoming: np.ndarray,
    overlap: int,
    sample_rate: int,
) -> tuple[np.ndarray, float]:
    """Forty seconds with the overlap in the middle. Silence pads a short side."""
    overlap_seconds = mixed.shape[0] / sample_rate
    side = max(0.0, (_TOTAL_SECONDS - overlap_seconds) / 2.0)
    side_n = int(round(side * sample_rate))
    pre_have = outgoing.shape[0] - overlap
    post_have = max(0, incoming.shape[0] - overlap)
    pre = outgoing[max(0, pre_have - side_n) : pre_have]
    post = incoming[overlap : overlap + min(side_n, post_have)]
    pad_before = np.zeros(max(0, side_n - pre.shape[0]), dtype=np.float32)
    pad_after = np.zeros(max(0, side_n - post.shape[0]), dtype=np.float32)
    audio = np.concatenate([pad_before, pre, mixed, post, pad_after]).astype(np.float32)
    target = int(round(_TOTAL_SECONDS * sample_rate))
    if audio.shape[0] < target:
        audio = np.pad(audio, (0, target - audio.shape[0]))
    return audio[:target], pad_before.shape[0] / sample_rate + pre.shape[0] / sample_rate


def _file_times(
    song: SongProfile,
    play: Play,
    curve: TempoMap,
    outgoing_samples: int,
    overlap: int,
    overlap_at: float,
    sample_rate: int,
) -> list[float]:
    """Beat times in the 40 s file. ``outgoing_samples`` is 0 for the incoming song."""
    beats = song.beat_times or song.downbeat_times
    times: list[float] = []
    if outgoing_samples:
        tail = (outgoing_samples - overlap) / sample_rate
        origin = overlap_at - tail
    else:
        origin = overlap_at
    for beat in beats:
        if beat < play.window_start - 1e-3 or beat > play.window_end + 1e-3:
            continue
        placed = origin + curve.output_at_source(beat - play.window_start)
        if 0.0 <= placed < _TOTAL_SECONDS:
            times.append(placed)
    return times


def _click_bed(
    samples: int,
    sample_rate: int,
    high_times: list[float],
    low_times: list[float],
) -> np.ndarray:
    """High clicks on the outgoing grid and low clicks on the incoming grid."""
    bed = np.zeros(samples, dtype=np.float32)
    _add_clicks(bed, sample_rate, high_times, _HIGH_HZ)
    _add_clicks(bed, sample_rate, low_times, _LOW_HZ)
    return bed


def _add_clicks(bed: np.ndarray, sample_rate: int, times: list[float], frequency: float) -> None:
    """Add a short decaying tone at each time."""
    count = max(1, int(_CLICK_SECONDS * sample_rate))
    ramp = np.linspace(1.0, 0.0, count, dtype=np.float32)
    tone = (
        0.35
        * np.sin(2.0 * np.pi * frequency * np.arange(count) / sample_rate)
        * ramp
    ).astype(np.float32)
    for moment in times:
        start = int(round(moment * sample_rate))
        if start < 0 or start >= bed.shape[0]:
            continue
        stop = min(bed.shape[0], start + tone.shape[0])
        bed[start:stop] += tone[: stop - start]


def _window_audio(
    profile: SongProfile,
    play: Play,
    audio_for: dict[str, np.ndarray] | None,
    sample_rate: int,
) -> np.ndarray:
    """The planned window, mono."""
    if audio_for is not None and play.song_id in audio_for:
        audio = np.asarray(audio_for[play.song_id], dtype=np.float32).reshape(-1)
    else:
        audio = _cached_mono(profile, sample_rate)
    start = max(0, int(round(play.window_start * sample_rate)))
    end = min(audio.shape[0], int(round(play.window_end * sample_rate)))
    if end <= start:
        end = min(audio.shape[0], start + sample_rate)
    return np.asarray(audio[start:end], dtype=np.float32)


def _cached_mono(profile: SongProfile, sample_rate: int) -> np.ndarray:
    """The loudness-normalized cache, or the source file, as one channel."""
    cache = settings.cache_dir / f"{profile.file_hash}.wav"
    path = cache if cache.is_file() else Path(profile.file_path)
    info = soundfile.info(path)
    audio, _rate = soundfile.read(path, dtype="float32", always_2d=True)
    mono = np.mean(audio, axis=1).astype(np.float32)
    if info.samplerate == sample_rate:
        return mono
    return mono


def _limit(audio: np.ndarray) -> np.ndarray:
    """Keep the peak at or under 0.99."""
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.99:
        audio = audio * (0.99 / peak)
    return np.asarray(audio, dtype=np.float32)


def _kind(move: str) -> TransitionType:
    """The move name, or a long crossfade when the name is empty."""
    try:
        return TransitionType(move)
    except ValueError:
        return TransitionType.long_crossfade


def _bpm_at(profile: SongProfile, time: float) -> float:
    """Local tempo at ``time``, then the grid, then 120."""
    for segment in profile.local_tempo_map:
        if segment.start - 1e-3 <= time <= segment.end + 1e-3:
            return float(segment.local_bpm)
    if profile.grid_bpm:
        return float(profile.grid_bpm)
    if profile.bpm:
        return float(profile.bpm)
    return 120.0


def _clock(seconds: float) -> str:
    """Seconds as mm:ss."""
    whole = max(0, int(round(seconds)))
    return f"{whole // 60:02d}:{whole % 60:02d}"


def _percent(time: float, duration: float) -> float:
    """Where ``time`` sits in the song, from 0 to 100."""
    if duration <= 0:
        return 0.0
    return 100.0 * min(1.0, max(0.0, time / duration))


def _bucket(seconds: float) -> float:
    """Length rounded to the nearest half second, for the share table."""
    return round(seconds * 2.0) / 2.0


def _counts(facts: list[JoinFacts], key) -> str:
    """``name count`` pairs, most common first."""
    found: dict[str, int] = {}
    for item in facts:
        name = key(item)
        found[name] = found.get(name, 0) + 1
    ordered = sorted(found.items(), key=lambda pair: (-pair[1], pair[0]))
    return "  ".join(f"{name} {count}" for name, count in ordered)


def _share(count: int, total: int) -> str:
    """Count, total, and percent."""
    if total <= 0:
        return "0 of 0"
    return f"{count} of {total} ({100.0 * count / total:.0f}%)"


def _median(values: list[float]) -> float:
    """The middle value."""
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _percentile(values: list[float], fraction: float) -> float:
    """A nearest-rank percentile."""
    ordered = sorted(values)
    index = int(round(fraction * (len(ordered) - 1)))
    return ordered[min(len(ordered) - 1, max(0, index))]


def _take(facts: list[JoinFacts], test, count: int) -> list[JoinFacts]:
    """The first ``count`` joins that pass ``test``."""
    found = [item for item in facts if test(item)]
    return found[:count]


def _ready_library() -> list[SongProfile]:
    """Songs the planner is allowed to choose."""
    return [song for song in list_songs() if _ready(song)]


def _write_examples(
    chosen: list[tuple[list[Play], JoinFacts]],
    library: dict[str, SongProfile],
    folder: Path,
) -> list[Path]:
    """Each chosen join as a plain file and a click file."""
    written: list[Path] = []
    lines: list[str] = []
    for number, (plays, fact) in enumerate(chosen, start=1):
        incoming = plays[fact.index]
        outgoing = plays[fact.index - 1]
        stem = f"{number:02d}_{fact.move or 'join'}"
        plain, clicks = render_join_files(
            library[outgoing.song_id],
            library[incoming.song_id],
            outgoing,
            incoming,
            folder,
            stem,
        )
        lines.append(fact.line())
        lines.append(f"  plain {plain.name}")
        lines.append(f"  clicks {clicks.name}")
        lines.append("")
        written.extend([plain, clicks])
        logger.info("%s", fact.line())
        logger.info("wrote %s and %s", plain.name, clicks.name)
    (folder / "manifest.txt").write_text("\n".join(lines), encoding="utf-8")
    return written


def main() -> int:
    """Audit a 20-minute plan and a 4-round plan, then write the 12 files."""
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Join clicks and the join audit")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--minutes", type=float, default=20.0)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--out", default="data/output/diagnostics")
    args = parser.parse_args()
    library = _ready_library()
    if len(library) < 2:
        logger.error("not enough ready songs")
        return 1
    by_id = {song.song_id: song for song in library}
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    minutes = plan_minutes(library, minutes=args.minutes, seed=args.seed)
    write_set_log(folder / "dryrun_20min_set_log.csv", minutes, by_id)
    aligned, facts = examine(minutes, by_id)
    minutes_text = format_audit(
        f"20-minute plan  seed {args.seed}  {len(aligned)} plays",
        facts,
    )
    rounds = plan_rounds(library, rounds=args.rounds, seed=args.seed)
    write_set_log(folder / "plan_only_rounds_set_log.csv", rounds, by_id)
    aligned_rounds, round_facts = examine(rounds, by_id)
    rounds_text = format_audit(
        f"plan-only {args.rounds} rounds  seed {args.seed}  {len(rounds)} plays",
        round_facts,
    )
    report = minutes_text + "\n\n" + rounds_text + "\n"
    (folder / "join_audit.txt").write_text(report, encoding="utf-8")
    print(report)
    chosen = collect_examples([(aligned, facts), (aligned_rounds, round_facts)])
    written = _write_examples(chosen, by_id, folder)
    print(f"files {len(written)}")
    return 0 if len(written) == 12 else 1


if __name__ == "__main__":
    sys.exit(main())
