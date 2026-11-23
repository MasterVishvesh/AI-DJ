"""Render a transition, or a whole chain, to audio. Nothing here is played live."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import NamedTuple

import numpy as np
import soundfile
from numpy.typing import NDArray

from aidj.config import settings
from aidj.engine.deck import Deck
from aidj.engine.mixer import (
    apply_bass_swap,
    apply_stem_gains,
    cut,
    echo_out,
    equal_power_blend,
    equal_power_fades,
    filter_sweep,
    highpass,
    mix_scheduled_vocals,
)
from aidj.engine.moves import LIBRARY_MOVES, render_prepared_move
from aidj.engine.time_stretch import glide_source_seconds, glide_stretch, stretch_by_rate
from aidj.ingest.loader import load_audio
from aidj.schemas import MixPlan, SongProfile, TransitionType
from aidj.store.database import get_profile

logger = logging.getLogger(__name__)

_UNMATCHED_SECONDS = 8.0
_CONTEXT_SECONDS = 30.0
_TICK_SECONDS = 0.008
_TICK_AMPLITUDE = 0.02
FloatArray = NDArray[np.float32]


class SkipRender(NamedTuple):
    """A beat-aligned jump inside one song, with context on both sides."""

    audio: FloatArray
    cut_from: float
    cut_to: float
    bars_skipped: int
    pre_seconds: float
    fade_seconds: float
    post_seconds: float


class ContextRender(NamedTuple):
    """One listening file and where the overlap sits inside it."""

    audio: FloatArray
    pre_seconds: float
    overlap_seconds: float
    post_seconds: float


def render_transition(
    profile_a: SongProfile,
    profile_b: SongProfile,
    mix_plan: MixPlan,
    audio_a: np.ndarray,
    audio_b: np.ndarray,
    sr: int,
    *,
    include_glide: bool = True,
) -> FloatArray:
    """Render the overlap of two songs.

    Beatmatched plans stretch song B so its overlap is the same length as
    song A's, then align the start of B's entry with the start of A's overlap.
    Anything else is an echo, a filter sweep, or a cut, with no tempo lock.
    The tempo glide after the exit is appended unless ``include_glide`` is false.
    """
    _log_plan(profile_a, profile_b, mix_plan)
    outgoing = Deck(profile_a, audio_a, _load_stems(profile_a, sr))
    incoming = Deck(profile_b, audio_b, _load_stems(profile_b, sr))
    if mix_plan.transition_type in LIBRARY_MOVES:
        return _render_library(outgoing, incoming, mix_plan, sr, include_glide=include_glide)
    if mix_plan.beatmatch_ok and mix_plan.overlap_bars >= 2:
        incoming.tempo_ratio = mix_plan.tempo_ratio or 1.0
        return _render_beatmatched(outgoing, incoming, mix_plan, sr, include_glide=include_glide)
    logger.info(
        "non-beatmatched %s: overlap %s bars, beatmatch_ok=%s",
        mix_plan.transition_type.value,
        mix_plan.overlap_bars,
        mix_plan.beatmatch_ok,
    )
    return _render_unmatched(outgoing, incoming, mix_plan, sr)


def render_mix(
    song_ids: list[str],
    plans: list[MixPlan],
    destination: Path | None = None,
    sr: int | None = None,
) -> FloatArray:
    """Join stored songs with the given plans and write ``data/output/mix.wav``."""
    sample_rate = sr or settings.sample_rate
    loaded = [_load_song(song_id, sample_rate) for song_id in song_ids]
    target = destination or (settings.data_dir / "output" / "mix.wav")
    return render_sequence(loaded, plans, sample_rate, target)


def render_sequence(
    songs: list[tuple[SongProfile, np.ndarray]],
    plans: list[MixPlan],
    sr: int,
    destination: Path | None = None,
) -> FloatArray:
    """Join in-memory songs with one plan between each pair."""
    if len(songs) < 2 or len(plans) != len(songs) - 1:
        raise ValueError("a chain needs one plan between each pair of songs")
    pieces: list[FloatArray] = []
    for index, plan in enumerate(plans):
        outgoing, audio_a = songs[index]
        incoming, audio_b = songs[index + 1]
        body_start = 0.0 if index == 0 else _chain_entry(plans[index - 1])
        body_end = _plan_time(plan.a_overlap_start, plan.a_exit)
        pieces.append(_slice(audio_a, sr, body_start, body_end))
        pieces.append(
            render_transition(outgoing, incoming, plan, audio_a, audio_b, sr)
        )
    last_entry = _chain_entry(plans[-1])
    pieces.append(_slice(songs[-1][1], sr, last_entry, None))
    mixed = _concat(pieces)
    if destination is not None:
        _write(mixed, sr, destination)
    return mixed


def render_context(
    profile_a: SongProfile,
    profile_b: SongProfile,
    mix_plan: MixPlan,
    audio_a: np.ndarray,
    audio_b: np.ndarray,
    sr: int,
    *,
    context_seconds: float = _CONTEXT_SECONDS,
    ticks: bool = False,
) -> ContextRender:
    """Thirty seconds of A, the overlap, then thirty seconds of B including the glide."""
    overlap = render_transition(
        profile_a,
        profile_b,
        mix_plan,
        audio_a,
        audio_b,
        sr,
        include_glide=False,
    )
    a_start = _plan_time(mix_plan.a_overlap_start, mix_plan.a_exit or 0.0)
    pre = _slice(audio_a, sr, max(0.0, a_start - context_seconds), a_start)
    pre_seconds = pre.shape[-1] / sr
    post = _audio_after_overlap(audio_b, mix_plan, sr, output_seconds=context_seconds, stop_at=None)
    mixed = _peak_limit(_concat([pre, overlap, post]))
    if ticks:
        mixed = _add_ticks(
            mixed,
            sr,
            (pre.shape[-1], pre.shape[-1] + overlap.shape[-1]),
        )
    return ContextRender(
        mixed,
        pre_seconds,
        overlap.shape[-1] / sr,
        post.shape[-1] / sr,
    )


def render_full_chain(
    profile_a: SongProfile,
    profile_b: SongProfile,
    mix_plan: MixPlan,
    audio_a: np.ndarray,
    audio_b: np.ndarray,
    sr: int,
    *,
    a_entry: float,
    b_stop: float | None,
    ticks: bool = False,
) -> ContextRender:
    """Play A from its entry through the overlap, then B until ``b_stop`` or its end."""
    overlap = render_transition(
        profile_a,
        profile_b,
        mix_plan,
        audio_a,
        audio_b,
        sr,
        include_glide=False,
    )
    a_start = _plan_time(mix_plan.a_overlap_start, mix_plan.a_exit or 0.0)
    pre = _slice(audio_a, sr, min(a_entry, a_start), a_start)
    post = _audio_after_overlap(audio_b, mix_plan, sr, output_seconds=None, stop_at=b_stop)
    mixed = _peak_limit(_concat([pre, overlap, post]))
    if ticks:
        mixed = _add_ticks(
            mixed,
            sr,
            (pre.shape[-1], pre.shape[-1] + overlap.shape[-1]),
        )
    return ContextRender(mixed, pre.shape[-1] / sr, overlap.shape[-1] / sr, post.shape[-1] / sr)


def render_skip(
    profile: SongProfile,
    audio: np.ndarray,
    t_from: float,
    t_to: float,
    sr: int,
    *,
    context_seconds: float = _CONTEXT_SECONDS,
) -> SkipRender:
    """Jump from ``t_from`` to ``t_to`` on one local grid.

    The jump is a whole number of bars. The join is a half-bar crossfade,
    and the outgoing bass is cut so the incoming bass can take over.
    """
    cut_from, cut_to, bar = _snap_skip(profile, t_from, t_to)
    if cut_to <= cut_from:
        raise ValueError("skip must land later than it leaves")
    bars = int(round((cut_to - cut_from) / bar)) if bar > 0 else 0
    fade_seconds = bar / 2.0 if bar > 0 else 0.0
    pre = _slice(audio, sr, cut_from - context_seconds, cut_from)
    post = _slice(audio, sr, cut_to, cut_to + context_seconds)
    mixed = _crossfade_skip(pre, post, sr, fade_seconds)
    logger.info(
        "skip %s from %.3f to %.3f, %s bars",
        profile.song_id[:8],
        cut_from,
        cut_to,
        bars,
    )
    return SkipRender(
        audio=mixed,
        cut_from=cut_from,
        cut_to=cut_to,
        bars_skipped=bars,
        pre_seconds=pre.shape[-1] / sr,
        fade_seconds=fade_seconds,
        post_seconds=post.shape[-1] / sr,
    )


def _snap_skip(profile: SongProfile, t_from: float, t_to: float) -> tuple[float, float, float]:
    """Snap both ends onto the bar grid that contains ``t_from``."""
    bpm, offset = _grid_at(profile, t_from)
    if bpm is None or bpm <= 0 or offset is None:
        return t_from, t_to, 0.0
    bar = 240.0 / bpm
    leave = offset + int(round((t_from - offset) / bar)) * bar
    bars = int(round((t_to - leave) / bar))
    land = leave + bars * bar
    return leave, land, bar


def _grid_at(profile: SongProfile, time: float) -> tuple[float | None, float | None]:
    """The local tempo line at ``time``, otherwise the song grid."""
    for segment in profile.local_tempo_map:
        if segment.start - 1e-3 <= time <= segment.end + 1e-3:
            return float(segment.local_bpm), float(segment.local_offset)
    if profile.grid_bpm:
        offset = 0.0 if profile.grid_offset is None else float(profile.grid_offset)
        return float(profile.grid_bpm), offset
    return None, None


def _crossfade_skip(
    pre: FloatArray,
    post: FloatArray,
    sr: int,
    fade_seconds: float,
) -> FloatArray:
    """Half-bar join. The outgoing lows are removed while the next bar fades in."""
    if pre.shape[-1] < 2 or post.shape[-1] < 2 or fade_seconds <= 0:
        return _peak_limit(_concat([pre, post]))
    fade = min(int(round(fade_seconds * sr)), pre.shape[-1], post.shape[-1])
    fade = max(fade, 1)
    tail = highpass(pre[:, -fade:], sr, 200.0)
    head = post[:, :fade]
    fade_out, fade_in = equal_power_fades(fade)
    joined = (tail * fade_out + head * fade_in).astype(np.float32, copy=False)
    return _peak_limit(_concat([pre[:, :-fade], joined, post[:, fade:]]))


def _audio_after_overlap(
    audio_b: np.ndarray,
    plan: MixPlan,
    sr: int,
    *,
    output_seconds: float | None,
    stop_at: float | None,
) -> FloatArray:
    """B after the overlap: the tempo glide first, then B at its own tempo."""
    cursor = _plan_time(plan.b_overlap_end, plan.b_entry or 0.0)
    rate = _overlap_rate(plan)
    parts: list[FloatArray] = []
    source_seconds = _glide_source_seconds(plan)
    if source_seconds > 0 and rate > 0:
        piece = _slice(audio_b, sr, cursor, cursor + source_seconds)
        if piece.shape[-1] > sr // 5:
            parts.append(_as_channels(glide_stretch(piece, sr, rate, 1.0)))
            cursor += source_seconds
    if output_seconds is None:
        end = stop_at
        if end is None or end > cursor + 1.0 / sr:
            parts.append(_slice(audio_b, sr, cursor, end))
    else:
        have = sum(part.shape[-1] for part in parts)
        need = int(round(output_seconds * sr)) - have
        if need < 0 and parts:
            parts[-1] = parts[-1][:, : parts[-1].shape[-1] + need]
        elif need > 0:
            parts.append(_slice(audio_b, sr, cursor, cursor + need / sr))
    usable = [part for part in parts if part.shape[-1] > 1]
    if not usable:
        return np.zeros((1, 1), dtype=np.float32)
    return _concat(usable)


def _render_library(
    outgoing: Deck,
    incoming: Deck,
    plan: MixPlan,
    sr: int,
    *,
    include_glide: bool,
) -> FloatArray:
    """Slice both tails, pre-render the tempo change, and run the chosen move."""
    a_start = _plan_time(plan.a_overlap_start, plan.a_exit)
    a_end = _plan_time(plan.a_exit, plan.mix_out_time)
    b_start = _plan_time(plan.b_entry, plan.mix_in_time)
    b_end = _plan_time(plan.b_overlap_end, b_start)
    left = _slice(outgoing.audio, sr, a_start, a_end)
    right = _slice(incoming.audio, sr, b_start, b_end)
    bpm = plan.meeting_bpm or _shown_bpm(outgoing.profile) or 120.0
    rendered = render_prepared_move(
        plan.transition_type,
        left,
        right,
        sr,
        bpm=float(bpm),
        stretch_outgoing=plan.stretch_outgoing,
        stretch_incoming=plan.stretch_incoming,
        stems_out=_window_stems(outgoing, sr, a_start, a_end),
        stems_in=_window_stems(incoming, sr, b_start, b_end),
    )
    mixed = rendered.audio
    if include_glide:
        return _with_glide(mixed, incoming, plan, sr, 1.0 + plan.stretch_incoming)
    return mixed


def _window_stems(deck: Deck, sr: int, start: float, end: float) -> dict[str, FloatArray]:
    """Stem slices for one overlap. Stretching happens with the move."""
    return {name: _slice(audio, sr, start, end) for name, audio in deck.stems.items()}


def _overlap_rate(plan: MixPlan) -> float:
    """The stretch applied to B during the overlap. Above 1 shortens B."""
    if plan.meeting_bpm is not None:
        return 1.0 + plan.stretch_incoming
    if (
        plan.a_exit is None
        or plan.a_overlap_start is None
        or plan.b_overlap_end is None
        or plan.b_entry is None
    ):
        return 1.0
    outgoing = plan.a_exit - plan.a_overlap_start
    incoming = plan.b_overlap_end - plan.b_entry
    if outgoing <= 0 or incoming <= 0:
        return 1.0
    return incoming / outgoing


def _add_ticks(audio: FloatArray, sr: int, samples: tuple[int, ...]) -> FloatArray:
    """Add a very quiet tick at each sample position."""
    marked = audio.copy()
    burst = max(int(_TICK_SECONDS * sr), 8)
    tick = np.hanning(burst).astype(np.float32) * np.sin(
        2.0 * np.pi * 2000.0 * np.arange(burst, dtype=np.float32) / sr
    )
    tick *= np.float32(_TICK_AMPLITUDE)
    for start in samples:
        if start < 0 or start >= marked.shape[-1]:
            continue
        end = min(marked.shape[-1], start + burst)
        marked[:, start:end] += tick[: end - start]
    return _peak_limit(marked)


def _peak_limit(audio: FloatArray) -> FloatArray:
    """Pull a rendered file down when its peak would clip."""
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.99:
        audio = audio * np.float32(0.99 / peak)
    return audio.astype(np.float32, copy=False)


def _render_beatmatched(
    outgoing: Deck,
    incoming: Deck,
    plan: MixPlan,
    sr: int,
    *,
    include_glide: bool = True,
) -> FloatArray:
    """Stretch B onto A's overlap and run the planned effect."""
    a_start = _plan_time(plan.a_overlap_start, plan.a_exit)
    a_end = _plan_time(plan.a_exit, plan.mix_out_time)
    b_start = _plan_time(plan.b_entry, plan.mix_in_time)
    b_end = _plan_time(plan.b_overlap_end, b_start)
    left = _slice(outgoing.audio, sr, a_start, a_end)
    right = _slice(incoming.audio, sr, b_start, b_end)
    a_seconds = max(a_end - a_start, 1.0 / sr)
    b_seconds = max(b_end - b_start, 1.0 / sr)
    rate = b_seconds / a_seconds
    fitted = _fit_length(stretch_by_rate(right, sr, rate), left.shape[-1])
    left_deck = _window_deck(outgoing, sr, a_start, a_end, left)
    right_deck = _window_deck(incoming, sr, b_start, b_end, fitted, rate=rate)
    left_deck.position = a_start
    right_deck.position = b_start
    right_deck.tempo_ratio = incoming.tempo_ratio
    if plan.lowpass_outgoing:
        mixed = filter_sweep(left, fitted, sr)
    elif plan.fade_outgoing_vocals or plan.incoming_vocal_fraction > 0:
        mixed = _scheduled_vocals(left_deck, right_deck, left, fitted, plan, sr)
    else:
        mixed = _effect(plan.transition_type, left, fitted, left_deck, right_deck, sr)
    if include_glide:
        return _with_glide(mixed, incoming, plan, sr, rate)
    return mixed


def _render_unmatched(
    outgoing: Deck,
    incoming: Deck,
    plan: MixPlan,
    sr: int,
) -> FloatArray:
    """An 8-second echo, sweep, or cut. Tempos are left alone."""
    a_end = _plan_time(plan.a_exit, plan.mix_out_time)
    b_start = _plan_time(plan.b_entry, plan.mix_in_time)
    left = _slice(outgoing.audio, sr, a_end - _UNMATCHED_SECONDS, a_end)
    right = _slice(incoming.audio, sr, b_start, b_start + _UNMATCHED_SECONDS)
    left_deck = _window_deck(outgoing, sr, a_end - _UNMATCHED_SECONDS, a_end, left)
    right_deck = _window_deck(incoming, sr, b_start, b_start + _UNMATCHED_SECONDS, right)
    kind = plan.transition_type
    if kind in (TransitionType.bass_swap, TransitionType.blend, TransitionType.stem_swap):
        kind = TransitionType.echo_out
    return _effect(kind, left, right, left_deck, right_deck, sr)


def _effect(
    kind: TransitionType,
    outgoing: FloatArray,
    incoming: FloatArray,
    outgoing_deck: Deck,
    incoming_deck: Deck,
    sr: int,
) -> FloatArray:
    """Run one transition on two slices that are already the same length."""
    length = min(outgoing.shape[-1], incoming.shape[-1])
    left = outgoing[:, :length]
    right = incoming[:, :length]
    if kind == TransitionType.bass_swap:
        stemmed = _stem_bass_swap(outgoing_deck, incoming_deck, sr, length)
        if stemmed is not None:
            return stemmed
        return apply_bass_swap(left, right, 0.0, left.shape[-1] / sr, sr)
    if kind == TransitionType.echo_out:
        return echo_out(left, right, sr)
    if kind == TransitionType.filter_sweep:
        return filter_sweep(left, right, sr)
    if kind == TransitionType.cut:
        return cut(left, right, sr)
    if kind == TransitionType.stem_swap:
        mixed = _stem_blend(outgoing_deck, incoming_deck, length)
        if mixed is not None:
            return mixed
    return equal_power_blend(left, right)


def _stem_bass_swap(
    outgoing: Deck,
    incoming: Deck,
    sr: int,
    length: int,
) -> FloatArray | None:
    """Swap bass stems when both songs already have them. Never waits for Demucs."""
    if "bass" not in outgoing.stems or "bass" not in incoming.stems:
        return None
    names = ("vocals", "drums", "other")
    left_rest = apply_stem_gains(
        {name: outgoing.stems[name] for name in names if name in outgoing.stems},
        {},
    )
    right_rest = apply_stem_gains(
        {name: incoming.stems[name] for name in names if name in incoming.stems},
        {},
    )
    if left_rest is None or right_rest is None:
        return None
    blended = equal_power_blend(left_rest[:, :length], right_rest[:, :length])
    swapped = apply_bass_swap(
        _as_channels(outgoing.stems["bass"])[:, :length],
        _as_channels(incoming.stems["bass"])[:, :length],
        0.0,
        length / sr,
        sr,
    )
    width = min(blended.shape[-1], swapped.shape[-1])
    total = blended[:, :width] + swapped[:, :width]
    peak = float(np.max(np.abs(total))) if total.size else 0.0
    if peak > 0.99:
        total = total * (0.99 / peak)
    return total.astype(np.float32, copy=False)


def _stem_blend(outgoing: Deck, incoming: Deck, length: int) -> FloatArray | None:
    """Equal-power blend of whatever stems are already on disk."""
    if not outgoing.stems or not incoming.stems:
        return None
    left = apply_stem_gains(outgoing.stems, {})
    right = apply_stem_gains(incoming.stems, {})
    if left is None or right is None:
        return None
    gains = {name: 0.0 for name in incoming.stems if name == "vocals"}
    if gains:
        muted = apply_stem_gains(incoming.stems, gains)
        if muted is not None:
            right = muted
    return equal_power_blend(left[:, :length], right[:, :length])


def _window_deck(
    deck: Deck,
    sr: int,
    start: float,
    end: float,
    audio: FloatArray,
    rate: float | None = None,
) -> Deck:
    """A deck whose audio and stems are only the overlap window."""
    stems: dict[str, FloatArray] = {}
    for name, stem in deck.stems.items():
        piece = _slice(stem, sr, start, end)
        if rate is not None:
            piece = _fit_length(stretch_by_rate(piece, sr, rate), audio.shape[-1])
        stems[name] = piece
    return Deck(deck.profile, audio, stems)


def _load_song(song_id: str, sr: int) -> tuple[SongProfile, FloatArray]:
    """Load a stored profile and its cached mix."""
    profile = get_profile(song_id)
    if profile is None:
        raise FileNotFoundError(f"no stored profile for {song_id}")
    path = settings.cache_dir / f"{profile.file_hash}.wav"
    audio, _sample_rate = load_audio(path, sr=sr, mono=False)
    return profile, _as_channels(audio)


def _load_stems(profile: SongProfile, sr: int) -> dict[str, FloatArray]:
    """Load stem files that already exist. Missing stems are skipped."""
    loaded: dict[str, FloatArray] = {}
    for name, raw_path in profile.stem_paths.items():
        path = Path(raw_path)
        if not path.is_file():
            continue
        try:
            audio, stem_sr = soundfile.read(path, always_2d=False, dtype="float32")
        except Exception as exc:
            logger.warning("could not read stem %s: %s", path, exc)
            continue
        if int(stem_sr) != sr:
            logger.info("skipping stem %s at %s Hz", name, stem_sr)
            continue
        loaded[name] = _as_channels(np.asarray(audio, dtype=np.float32))
    return loaded


def _log_plan(outgoing: SongProfile, incoming: SongProfile, plan: MixPlan) -> None:
    """Print the tempos and the windows the renderer was given."""
    ratio = plan.tempo_ratio if plan.tempo_ratio is not None else 1.0
    logger.info(
        "%s -> %s  out %.3f BPM  in %.3f BPM  ratio %.4f  "
        "A %.2f-%.2f  B %.2f-%.2f  bars %s  beatmatch %s",
        outgoing.song_id[:8],
        incoming.song_id[:8],
        _shown_bpm(outgoing),
        _shown_bpm(incoming),
        ratio,
        _plan_time(plan.a_overlap_start, plan.mix_out_time),
        _plan_time(plan.a_exit, plan.mix_out_time),
        _plan_time(plan.b_entry, plan.mix_in_time),
        _plan_time(plan.b_overlap_end, plan.mix_in_time),
        plan.overlap_bars,
        plan.beatmatch_ok,
    )
    if abs(ratio - 1.0) > 0.12:
        logger.warning("tempo ratio %.1f percent is outside 12 percent", abs(ratio - 1.0) * 100.0)


def _shown_bpm(profile: SongProfile) -> float:
    """The grid tempo, which is what tempo matching is allowed to use."""
    if profile.grid_bpm is not None:
        return float(profile.grid_bpm)
    if profile.bpm is not None:
        return float(profile.bpm)
    return 0.0


def _scheduled_vocals(
    outgoing: Deck,
    incoming: Deck,
    outgoing_audio: FloatArray,
    incoming_audio: FloatArray,
    plan: MixPlan,
    sr: int,
) -> FloatArray:
    """Play instrumentals across the overlap and bring each vocal in on schedule."""
    left = _without_vocals(outgoing, outgoing_audio)
    right = _without_vocals(incoming, incoming_audio)
    return mix_scheduled_vocals(
        left,
        right,
        outgoing.stems.get("vocals"),
        incoming.stems.get("vocals"),
        sr,
        plan.fade_outgoing_vocals,
        plan.incoming_vocal_fraction,
    )


def _without_vocals(deck: Deck, fallback: FloatArray) -> FloatArray:
    """The overlap without its vocal stem, using a stored instrumental when present."""
    length = fallback.shape[-1]
    if "instrumental" in deck.stems:
        return _fit_length(_as_channels(deck.stems["instrumental"]), length)
    parts = [deck.stems[name] for name in ("drums", "bass", "other") if name in deck.stems]
    if parts:
        total = _fit_length(_as_channels(parts[0]), length)
        for part in parts[1:]:
            total = total + _fit_length(_as_channels(part), length)
        return total
    if "vocals" in deck.stems:
        audio = _fit_length(_as_channels(deck.audio), length)
        vocals = _fit_length(_as_channels(deck.stems["vocals"]), length)
        width = min(audio.shape[-1], vocals.shape[-1])
        return audio[:, :width] - vocals[:, :width]
    return fallback


def _with_glide(
    mixed: FloatArray,
    incoming: Deck,
    plan: MixPlan,
    sr: int,
    rate: float,
) -> FloatArray:
    """After the exit, ease B from the matched tempo back to its own tempo."""
    source_seconds = _glide_source_seconds(plan)
    if source_seconds <= 0:
        return mixed
    b_end = _plan_time(plan.b_overlap_end, plan.b_entry or 0.0)
    piece = _slice(incoming.audio, sr, b_end, b_end + source_seconds)
    if piece.shape[-1] < sr // 5:
        logger.info("not enough audio after the exit for a tempo glide")
        return mixed
    tail = glide_stretch(piece, sr, rate, 1.0)
    joined = np.concatenate((mixed, _match(tail, mixed.shape[0])), axis=-1)
    peak = float(np.max(np.abs(joined))) if joined.size else 0.0
    if peak > 0.99:
        joined = joined * np.float32(0.99 / peak)
    return joined.astype(np.float32, copy=False)


def _glide_source_seconds(plan: MixPlan) -> float:
    """How much of B, in its own time, the post-exit glide consumes."""
    if plan.meeting_bpm is not None:
        rate = 1.0 + plan.stretch_incoming
        if plan.glide_bars <= 0 or abs(rate - 1.0) <= settings.glide_skip_ratio:
            return 0.0
        output_seconds = plan.glide_bars * (240.0 / plan.meeting_bpm)
        return glide_source_seconds(output_seconds, rate)
    if plan.glide_bars <= 0 or plan.overlap_bars <= 0 or not plan.beatmatch_ok:
        return 0.0
    ratio = plan.tempo_ratio if plan.tempo_ratio is not None else 1.0
    if abs(ratio - 1.0) <= settings.glide_skip_ratio:
        return 0.0
    if plan.a_exit is None or plan.a_overlap_start is None or plan.b_overlap_end is None:
        return 0.0
    matched = (plan.a_exit - plan.a_overlap_start) / plan.overlap_bars
    native = (plan.b_overlap_end - _plan_time(plan.b_entry, 0.0)) / plan.overlap_bars
    if matched <= 0 or native <= 0:
        return 0.0
    output_seconds = plan.glide_bars * max(matched, native)
    return glide_source_seconds(output_seconds, native / matched)


def _chain_entry(plan: MixPlan) -> float:
    """Where the incoming song is already fully in after a transition."""
    if plan.transition_type in LIBRARY_MOVES and plan.b_overlap_end is not None:
        return float(plan.b_overlap_end) + _glide_source_seconds(plan)
    if plan.beatmatch_ok and plan.b_overlap_end is not None:
        return float(plan.b_overlap_end) + _glide_source_seconds(plan)
    return _plan_time(plan.b_entry, plan.mix_in_time) + _UNMATCHED_SECONDS


def _slice(audio: np.ndarray, sr: int, start: float, end: float | None) -> FloatArray:
    """Cut ``[start, end)`` seconds. ``end`` None runs to the end of the audio."""
    channels = _as_channels(audio)
    begin = int(np.clip(round(start * sr), 0, channels.shape[-1]))
    finish = channels.shape[-1] if end is None else int(round(end * sr))
    finish = int(np.clip(finish, begin, channels.shape[-1]))
    if finish <= begin:
        return np.zeros((channels.shape[0], 1), dtype=np.float32)
    return channels[:, begin:finish]


def _fit_length(audio: FloatArray, length: int) -> FloatArray:
    """Pad or trim so a stretched slice matches the outgoing overlap.

    Only the end is touched, and only by a short remainder from the stretcher.
    """
    current = audio.shape[-1]
    if current == length:
        return audio
    gap_ms = abs(current - length) * 1000.0 / max(length, 1)
    if gap_ms > 20.0:
        logger.warning("stretch length is off by %.1f ms", gap_ms)
    if current > length:
        return audio[:, :length]
    pad = np.zeros((audio.shape[0], length - current), dtype=np.float32)
    return np.concatenate((audio, pad), axis=-1)


def _concat(pieces: list[FloatArray]) -> FloatArray:
    """Join slices, matching the widest channel count."""
    count = max(piece.shape[0] for piece in pieces)
    matched = [_match(piece, count) for piece in pieces]
    return np.concatenate(matched, axis=-1)


def _match(audio: FloatArray, count: int) -> FloatArray:
    """Match a slice to ``count`` channels."""
    if audio.shape[0] == count:
        return audio
    if audio.shape[0] == 1:
        return np.repeat(audio, count, axis=0)
    return np.mean(audio, axis=0, keepdims=True).astype(np.float32)


def _write(audio: FloatArray, sr: int, destination: Path) -> None:
    """Write channel-first audio as a wav file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = np.asarray(audio.T, dtype=np.float32)
    soundfile.write(destination, payload, sr)
    logger.info("wrote %s", destination)


def _plan_time(value: float | None, fallback: float) -> float:
    """Use a plan time, or the fallback when the field was left empty."""
    return fallback if value is None else float(value)


def _as_channels(audio: np.ndarray) -> FloatArray:
    """Return audio as ``(channels, samples)``."""
    array = np.asarray(audio, dtype=np.float32)
    if array.ndim == 1:
        return array.reshape(1, -1)
    if array.shape[0] <= 8 and array.ndim == 2:
        return np.ascontiguousarray(array)
    if array.ndim == 2:
        return np.ascontiguousarray(array.T)
    return array.reshape(1, -1)
