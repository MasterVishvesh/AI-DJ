"""Plan one song ahead. Every ready song plays at least once every three rounds."""

from __future__ import annotations

import logging
import math
import random
from pathlib import Path

from aidj.analyzer.transition import choose_vocal_exit
from aidj.analyzer.vocal_estimate import vocal_mode
from aidj.analyzer.window_options import (
    entry_is_beatless,
    fit_planned_end,
    place_entry,
    window_options,
)
from aidj.analyzer.windows import vocal_phrases
from aidj.config import settings
from aidj.decision.moves import (
    JOIN_POLICIES,
    TEMPO_MODES,
    choose_move,
    fixed_join_seconds,
    join_seconds,
    mood_gate,
    shape_join,
)
from aidj.decision.rules_v0 import RulesV0, _ready, _score
from aidj.schemas import Play, SongProfile, TransitionType, WindowOption

logger = logging.getLogger(__name__)

_TEMPERATURE = 0.15
_BEATMATCHED = {
    TransitionType.lowcut_layer_bass_swap.value,
    TransitionType.filter_sweep_bass_kill_drop.value,
    TransitionType.buildup_drop.value,
}


class SetPlanner:
    """A deterministic planner. The same seed rebuilds the same set."""

    def __init__(
        self,
        library: list[SongProfile],
        decision_engine: RulesV0 | None = None,
        seed: int = 8,
        simple_mode: bool | None = None,
    ) -> None:
        """Keep only songs the decision engine is allowed to choose."""
        self.library = [song for song in library if _ready(song)]
        self.engine = decision_engine or RulesV0()
        self.seed = seed
        self._rng = random.Random(seed)
        self.round_index = 1
        self.history: list[Play] = []
        self._unplayed: set[str] = {song.song_id for song in self.library}
        self._recent_pairs: list[tuple[str, str]] = []
        self._round_pairs: list[tuple[str, str]] = []
        self._arc = "plateau"
        self._energy_target: float | None = None
        self._plays_in_arc = 0
        self._arc_length = self._rng.randint(4, 6)
        self.join_policy = settings.join_policy
        self.simple_mode = settings.simple_mode if simple_mode is None else simple_mode
        self.tempo_mode = settings.tempo_mode
        self.length_mode = settings.length_mode
        self.match_floor = settings.match_floor
        self._postponed: dict[str, int] = {}
        self._postponed_log: list[tuple[int, str]] = []
        self._choice_scores: list[float] = []
        self._force_drop = False
        self._last_score = 0.0
        self._must_play: set[str] = set()
        self._logged_round = 0
        self._log_candidates: list[dict[str, object]] = []
        self._log_probability = 0.0
        self._log_draw = 0
        logger.debug("planner %s seed %s", type(self.engine).__name__, seed)

    def set_join_policy(self, policy: str) -> None:
        """Use ``policy`` for the next plan. Plays already planned stay as they are."""
        if policy not in JOIN_POLICIES:
            raise ValueError(f"unknown join policy: {policy}")
        self.join_policy = policy
        logger.info("join policy %s for the next planned join", policy)

    def set_tempo_mode(self, mode: str) -> None:
        """Use ``mode`` for the next plan. ``a_master`` holds the outgoing tempo."""
        if mode not in TEMPO_MODES:
            raise ValueError(f"unknown tempo mode: {mode}")
        self.tempo_mode = mode
        logger.info("tempo mode %s for the next planned join", mode)

    def set_length_mode(self, mode: str) -> None:
        """``adaptive`` follows the song. ``fixed_bars`` is the old bar range."""
        if mode not in {"adaptive", "fixed_bars"}:
            raise ValueError(f"unknown length mode: {mode}")
        self.length_mode = mode

    def add_song(self, song: SongProfile) -> None:
        """A song that became ready joins the current round."""
        if not _ready(song):
            return
        if not any(item.song_id == song.song_id for item in self.library):
            self.library.append(song)
        self._unplayed.add(song.song_id)

    def release_last(self, song_id: str) -> None:
        """Put a planned play back into the round. The song that is playing stays."""
        if not self.history or self.history[-1].song_id != song_id:
            return
        self.history.pop()
        self._unplayed.add(song_id)
        if self._round_pairs and self._round_pairs[-1][1] == song_id:
            pair = self._round_pairs.pop()
            if self._recent_pairs and self._recent_pairs[-1] == pair:
                self._recent_pairs.pop()
        if self._plays_in_arc > 0:
            self._plays_in_arc -= 1

    def plan_specific(self, song: SongProfile) -> Play | None:
        """Plan ``song`` as the next play, ahead of the other songs still in the round."""
        if not _ready(song):
            return None
        if not any(item.song_id == song.song_id for item in self.library):
            self.library.append(song)
        current = self._song(self.history[-1].song_id) if self.history else None
        if current is not None and current.song_id == song.song_id:
            self._unplayed.add(song.song_id)
            return None
        self._log_candidates = []
        self._log_probability = 0.0
        self._log_draw = 0
        play = self._build(current, song)
        self.history.append(play)
        self._unplayed.discard(song.song_id)
        if current is not None:
            pair = (current.song_id, song.song_id)
            self._round_pairs.append(pair)
            self._recent_pairs.append(pair)
        return play

    def set_energy(self, level: float) -> None:
        """Prefer songs near this energy, from 0 to 1."""
        self._energy_target = min(1.0, max(0.0, float(level)))

    def remove_song(self, song_id: str) -> None:
        """Do not choose ``song_id`` again. The window already playing is left to finish."""
        self._unplayed.discard(song_id)
        self.library = [song for song in self.library if song.song_id != song_id]

    def next_play(self) -> Play | None:
        """The next play, or None when the library has no ready song."""
        if not self.library:
            return None
        current = self._song(self.history[-1].song_id) if self.history else None
        if not self._unplayed:
            self._start_round()
        chosen = self._choose(current)
        if chosen is None and not self._unplayed:
            self._start_round()
            chosen = self._choose(current)
        if chosen is None:
            return None
        self._capture_candidates(current, chosen)
        play = self._build(current, chosen)
        self.history.append(play)
        self._choice_scores.append(self._last_score)
        self._unplayed.discard(chosen.song_id)
        self._must_play.discard(chosen.song_id)
        if current is not None:
            pair = (current.song_id, chosen.song_id)
            self._round_pairs.append(pair)
            self._recent_pairs.append(pair)
        self._plays_in_arc += 1
        if self._plays_in_arc >= self._arc_length:
            self._arc = self._rng.choice(["rising", "falling", "plateau"])
            self._plays_in_arc = 0
            self._arc_length = self._rng.randint(4, 6)
            logger.info("energy arc %s", self._arc)
        return play

    def _start_round(self) -> None:
        """Begin a new round. The last song of the old round stays available to flow on."""
        self.round_index += 1
        self._unplayed = {song.song_id for song in self.library}
        if self.history:
            self._unplayed.discard(self.history[-1].song_id)
            if not self._unplayed:
                self._unplayed = {self.history[-1].song_id}
        self._recent_pairs = self._recent_pairs[-2 * max(1, len(self.library)) :]
        self._round_pairs = []
        self._apply_postponements()
        logger.info("round %s", self.round_index)

    def _choose(self, current: SongProfile | None) -> SongProfile | None:
        """Top matches, then a weighted pick. A recent pair loses when others exist."""
        pool = [song for song in self.library if song.song_id in self._unplayed]
        if current is not None:
            others = [song for song in pool if song.song_id != current.song_id]
            if others:
                pool = others
        if not pool:
            return None
        if current is None:
            self._last_score = 1.0
            self._force_drop = False
            return self._rng.choice(pool)
        scored = [(self._adjusted(current, song), song) for song in pool]
        scored.sort(key=lambda item: item[0], reverse=True)
        blocked = self._blocked_ids(current)
        open_pool = [(score, song) for score, song in scored if song.song_id not in blocked]
        if open_pool:
            scored = open_pool
        eligible, forced = self._eligible(scored)
        if not eligible:
            self._force_drop = False
            return None
        self._force_drop = forced
        self._last_score = eligible[0][0]
        top = eligible[:3]
        weights = [math.exp(score / _TEMPERATURE) for score, _song in top]
        pick = self._rng.choices([song for _score, song in top], weights=weights, k=1)[0]
        self._last_score = next(score for score, song in eligible if song.song_id == pick.song_id)
        return pick

    def _is_due(self, song_id: str) -> bool:
        """True when a postponed song has already waited two rounds."""
        if song_id in self._must_play:
            return True
        postponed = self._postponed.get(song_id)
        if postponed is None:
            return False
        return self.round_index >= postponed + 2

    def _apply_postponements(self) -> None:
        """Keep a postponed song out until it is due, then put it back."""
        for song_id, at in list(self._postponed.items()):
            if self.round_index >= at + 2:
                self._postponed.pop(song_id, None)
                self._must_play.add(song_id)
                continue
            self._unplayed.discard(song_id)
        if self._unplayed or not self.library:
            return
        if self._postponed:
            oldest = min(self._postponed, key=lambda song_id: self._postponed[song_id])
            self._postponed.pop(oldest, None)
            self._unplayed.add(oldest)
            self._must_play.add(oldest)
            return
        if self.history:
            self._unplayed.add(self.history[-1].song_id)

    def _eligible(
        self,
        scored: list[tuple[float, SongProfile]],
    ) -> tuple[list[tuple[float, SongProfile]], bool]:
        """Songs above the floor. A poor song waits until nothing better is left."""
        above = [(score, song) for score, song in scored if score >= self.match_floor]
        if above:
            return above, False
        due = [(score, song) for score, song in scored if self._is_due(song.song_id)]
        for match, song in scored:
            if self._is_due(song.song_id) or song.song_id in self._postponed:
                continue
            self._unplayed.discard(song.song_id)
            self._postponed[song.song_id] = self.round_index
            self._postponed_log.append((self.round_index, song.song_id))
            logger.info("postponed %s score %.2f", _title(song), match)
        if due:
            return due, True
        return [], False

    def _adjusted(self, current: SongProfile, candidate: SongProfile) -> float:
        """Match score, nudged by the current energy arc."""
        base = float(_score(current, candidate, self.library)["total"])
        if self._energy_target is not None:
            gap = abs(_mean_energy(candidate) - self._energy_target)
            return base - gap
        if self._arc == "plateau":
            return base
        gap = _mean_energy(candidate) - _mean_energy(current)
        if self._arc == "rising":
            return base + 0.05 * gap
        return base - 0.05 * gap

    def _blocked_ids(self, current: SongProfile) -> set[str]:
        """Songs that would repeat a recent pair or a song from the last few plays."""
        recent = {
            pair[1]
            for pair in self._recent_pairs[-2 * max(1, len(self.library)) :]
            if pair[0] == current.song_id
        }
        lookback = min(5, max(1, len(self.library) // 2))
        recent_songs = {play.song_id for play in self.history[-lookback:]}
        return recent | recent_songs

    def _build(self, current: SongProfile | None, chosen: SongProfile) -> Play:
        """A window, a length class, and the entry move from the current song.

        The incoming song is heard from ``main_start`` minus the join. It takes
        over at ``main_start``, which is the outgoing song's exit.

        Simple mode ignores that window and starts the new song at the file.
        """
        if self.simple_mode:
            return self._build_simple(current, chosen)
        window, musical_end, entry, end_reason = self._window(
            chosen, self._match(current, chosen)
        )
        main = window.main_start if window.main_start or window.start == 0.0 else window.start
        entry_point = window.entry_point
        move = ""
        seconds = 0.0
        stretch_a = 0.0
        stretch_b = 0.0
        start = 0.0
        lowpass = False
        reason = ""
        downgraded_from = ""
        downgrade_reason = ""
        join_vocals = "none" if current is None else vocal_mode(current)
        if current is not None:
            kind = choose_move(
                current,
                chosen,
                bpm_outgoing=_bpm(current),
                bpm_incoming=_bpm(chosen),
                tempo_ratio=_ratio(current, chosen),
                seed=self.seed,
                recent_moves=[play.move for play in self.history if play.move],
            )
            move = self._gated_move(current, chosen, kind.value)
            before_floor = move
            if self._force_drop and move not in {
                TransitionType.echo_cut_drop.value,
                TransitionType.filter_sweep_bass_kill_drop.value,
            }:
                move = TransitionType.echo_cut_drop.value
                downgraded_from = before_floor
                downgrade_reason = "quality floor"
                logger.info("match below %.2f, drop without a blend", self.match_floor)
            outgoing_end = main
            if self.history:
                previous = self.history[-1]
                outgoing_end = previous.planned_end or previous.window_end
            shaped = shape_join(
                move,
                current,
                chosen,
                policy=self.join_policy,
                tempo_mode=self.tempo_mode,
                bpm_outgoing=_bpm(current),
                bpm_incoming=_bpm(chosen),
                outgoing_end=outgoing_end,
                incoming_start=main,
            )
            if shaped.move != move and not downgraded_from:
                downgraded_from = move
                downgrade_reason = shaped.reason or "join policy"
            move = shaped.move
            seconds = shaped.seconds
            stretch_a = shaped.stretch_outgoing
            stretch_b = shaped.stretch_incoming
            lowpass = shaped.lowpass
            reason = shaped.reason
            start, seconds = place_entry(main, entry_point, seconds, _bpm(chosen))
            if join_vocals == "estimate" and self.history:
                self._nudge_vocal_exit(current, seconds)
            reliable = True
            if self.history:
                reliable = self._fit_outgoing(current, seconds)
            beatless = entry_is_beatless(chosen, start, main)
            before_lock = move
            if beatless or (move in _BEATMATCHED and not reliable):
                if beatless:
                    logger.info("join %s entry is beatless", _title(chosen))
                    reason = "beatless entry, drop without a lock"
                else:
                    reason = "end leaves the reliable stretch, drop without a lock"
                if move in _BEATMATCHED or move == TransitionType.long_crossfade.value:
                    if move != TransitionType.echo_cut_drop.value and not downgraded_from:
                        downgraded_from = before_lock
                    downgrade_reason = reason
                    move = TransitionType.echo_cut_drop.value
                    logger.info("join %s uses %s", _title(chosen), move)
                    lowpass = False
                    if self.join_policy == "by_move":
                        seconds = join_seconds(self.join_policy, move, _bpm(current))
                        start, seconds = place_entry(main, entry_point, seconds, _bpm(chosen))
                        if self.history:
                            self._fit_outgoing(current, seconds)
                stretch_a = 0.0
                stretch_b = 0.0
            logger.info(
                "join %s move %s length %.2fs tempo %s ratio %.3f vocals %s because %s",
                _title(chosen),
                move or "none",
                seconds,
                shaped.tempo_mode,
                _ratio(current, chosen),
                shaped.vocals,
                reason,
            )
        play_end = musical_end
        logger.info(
            "length %s solo %.1fs audible %.1fs bars %.1f because %s",
            _title(chosen),
            max(0.0, musical_end - main),
            max(0.0, musical_end - start),
            _bars_between(start, musical_end, _bpm(chosen)),
            end_reason,
        )
        play = Play(
            song_id=chosen.song_id,
            window_start=start,
            window_end=play_end,
            entry_type=entry,
            move=move,
            round_index=self.round_index,
            bars=_bars_between(start, play_end, _bpm(chosen)),
            transition_seconds=seconds,
            stretch_outgoing=stretch_a,
            stretch_incoming=stretch_b,
            from_song="" if current is None else current.song_id,
            entry_point=entry_point,
            main_start=main,
            planned_end=musical_end,
            vocal_mode=join_vocals,
            outgoing_lowpass=lowpass,
            end_reason=end_reason,
        )
        self._emit_plan(
            current,
            chosen,
            play,
            move_reason=reason,
            downgraded_from=downgraded_from,
            downgrade_reason=downgrade_reason,
        )
        return play

    def _build_simple(self, current: SongProfile | None, chosen: SongProfile) -> Play:
        """Start ``chosen`` at the file. Blend only after the current line is finished."""
        from aidj.decision.simple import (
            choose_exit,
            clock,
            load_offsets,
            offset_seconds,
            plan_join,
            snapped_start,
        )

        rows = load_offsets()
        jitter = self._rng.uniform(-2.0, 2.0)
        own_exit, own_reason, _own_fade = choose_exit(chosen, jitter)
        entry = snapped_start(chosen, offset_seconds(chosen, rows))
        move = ""
        seconds = 0.0
        stretch_b = 0.0
        lowpass = False
        fade = False
        reason = own_reason
        if current is None:
            start = entry
        else:
            previous = self.history[-1]
            exit_time = previous.planned_end or previous.window_end
            exit_reason = previous.end_reason or "planned end"
            fade_vocals = "fade the vocal" in exit_reason
            if exit_time <= previous.main_start + 1.0:
                exit_time, exit_reason, fade_vocals = choose_exit(current, jitter)
            joined = plan_join(
                current,
                chosen,
                exit_time,
                fade_vocals=fade_vocals,
                exit_reason=exit_reason,
                rows=rows,
            )
            previous.planned_end = joined.exit_time
            previous.window_end = joined.exit_time + joined.seconds
            if current.duration > 0:
                previous.window_end = min(previous.window_end, current.duration)
            previous.end_reason = joined.exit_reason
            previous.bars = _bars_between(
                previous.window_start, previous.window_end, _bpm(current)
            )
            start = joined.entry
            entry = joined.entry
            move = joined.move
            seconds = joined.seconds
            stretch_b = joined.stretch_incoming
            lowpass = joined.lowpass
            fade = joined.fade_vocals
            reason = joined.reason
            play_length = max(0.0, joined.exit_time - previous.window_start)
            logger.info(
                "simple join %s -> %s exit %s entry %s play %.0fs because %s "
                "blend %s %s bars %.1fs ratio %.3f",
                _title(current),
                _title(chosen),
                clock(joined.exit_time),
                clock(joined.entry),
                play_length,
                joined.exit_reason,
                joined.blend,
                joined.bars,
                joined.seconds,
                joined.ratio,
            )
        if own_exit <= start + 8.0:
            own_exit = start + max(8.0, settings.min_solo_seconds * 0.5)
        if chosen.duration > 0:
            own_exit = min(own_exit, max(start + 1.0, chosen.duration - 0.5))
        play = Play(
            song_id=chosen.song_id,
            window_start=start,
            window_end=own_exit,
            entry_type="intro",
            move=move,
            round_index=self.round_index,
            bars=_bars_between(start, own_exit, _bpm(chosen)),
            transition_seconds=seconds,
            stretch_outgoing=0.0,
            stretch_incoming=stretch_b,
            from_song="" if current is None else current.song_id,
            entry_point=entry,
            main_start=start,
            planned_end=own_exit,
            vocal_mode="none" if current is None else vocal_mode(current),
            outgoing_lowpass=lowpass,
            end_reason=own_reason,
            simple=True,
            fade_outgoing_vocals=fade,
        )
        logger.info(
            "length %s solo %.1fs because %s",
            _title(chosen),
            max(0.0, own_exit - start),
            own_reason,
        )
        self._emit_plan(
            current,
            chosen,
            play,
            move_reason=reason,
            downgraded_from="",
            downgrade_reason="",
        )
        return play

    def _capture_candidates(self, current: SongProfile | None, chosen: SongProfile) -> None:
        """Score the top matches for the log. Skipped when no run is open."""
        self._log_candidates = []
        self._log_probability = 0.0
        self._log_draw = 0
        if current is None:
            return
        try:
            from aidj.logs.record import candidate_rows
            from aidj.logs.writer import active
        except Exception:
            return
        if active() is None:
            return
        pool = [
            song
            for song in self.library
            if song.song_id != current.song_id
            and (song.song_id in self._unplayed or song.song_id == chosen.song_id)
        ]
        lookback = min(5, max(1, len(self.library) // 2))
        recent = {play.song_id for play in self.history[-lookback:]}
        rows, probability, draw = candidate_rows(
            current,
            pool,
            self.library,
            self._blocked_ids(current),
            chosen.song_id,
            recent_songs=recent,
        )
        self._log_candidates = rows
        self._log_probability = probability
        self._log_draw = draw

    def _emit_plan(
        self,
        current: SongProfile | None,
        chosen: SongProfile,
        play: Play,
        *,
        move_reason: str,
        downgraded_from: str,
        downgrade_reason: str,
    ) -> None:
        """Write the plan events when a run log is open. Playback never waits on this."""
        try:
            from aidj.logs.record import note_plan
            from aidj.logs.writer import active, emit
        except Exception:
            return
        if active() is None:
            return
        round_started = play.round_index != self._logged_round
        if round_started and self._logged_round:
            postponed = [song for rnd, song in self._postponed_log if rnd == self._logged_round]
            plays = sum(1 for item in self.history if item.round_index == self._logged_round)
            emit(
                "round.ended",
                round=self._logged_round,
                plays=plays,
                postponed=postponed,
            )
        if round_started:
            self._logged_round = play.round_index
        previous = self.history[-1] if self.history else None
        note_plan(
            play_index=len(self.history) + 1,
            current=current,
            chosen=chosen,
            play=play,
            policy=self.join_policy,
            tempo_mode=self.tempo_mode,
            move_reason=move_reason,
            downgraded_from=downgraded_from,
            downgrade_reason=downgrade_reason,
            match_quality=self._last_score,
            candidates=list(self._log_candidates),
            probability=self._log_probability,
            draw_index=self._log_draw,
            previous=previous,
            round_index=play.round_index,
            postponed=[song for rnd, song in self._postponed_log if rnd == play.round_index],
            round_started=round_started,
        )

    def _gated_move(self, current: SongProfile, chosen: SongProfile, move: str) -> str:
        """Apply the mood gate when the policy gives each move its own length."""
        if self.join_policy != "by_move":
            return move
        pool = [
            song
            for song in self.library
            if song.song_id != current.song_id
            and (song.song_id in self._unplayed or song.song_id == chosen.song_id)
        ]
        gated = mood_gate(
            move,
            current,
            chosen,
            pool,
            bpm_outgoing=_bpm(current),
            bpm_incoming=_bpm(chosen),
            tempo_ratio=_ratio(current, chosen),
        )
        if gated != move:
            logger.info("mood gate %s -> %s", move, gated)
        return gated

    def _nudge_vocal_exit(self, outgoing: SongProfile, overlap: float) -> None:
        """Move an estimated-vocal exit to the quietest moment near the planned end."""
        previous = self.history[-1]
        end = previous.planned_end or previous.window_end
        bpm = _bpm(outgoing)
        if end <= 1.0 or bpm <= 0:
            return
        needed = max(2, int(round(overlap / (240.0 / bpm))))
        quiet, _energy, _quieter = choose_vocal_exit(outgoing, end, bpm, needed)
        previous.planned_end = quiet
        logger.info("vocal estimate exit %.2f near %.2f", quiet, end)

    def _fit_outgoing(self, outgoing: SongProfile, overlap: float) -> bool:
        """Move the previous exit so the join stays inside a reliable stretch."""
        previous = self.history[-1]
        proposed = previous.planned_end or previous.window_end
        main = previous.main_start or previous.window_start
        fitted, ok, note = fit_planned_end(outgoing, main, proposed, overlap)
        previous.planned_end = fitted
        previous.window_end = fitted + overlap
        previous.bars = _bars_between(previous.window_start, previous.window_end, _bpm(outgoing))
        if note:
            logger.info("join %s %s", _title(outgoing), note)
        return ok

    def _window(
        self,
        song: SongProfile,
        score: float,
    ) -> tuple[WindowOption, float, str, str]:
        """Intro on round 1. Later rounds prefer the hook, then a different end."""
        options = window_options(song)
        if not options:
            fallback = WindowOption(
                start=0.0,
                main_start=0.0,
                entry_point=0.0,
                end_candidates=[_fallback_end(song)],
                entry_type="intro",
            )
            options = [fallback]
        intro = next((item for item in options if item.entry_type == "intro"), options[0])
        hook = next((item for item in options if item.entry_type == "hook"), None)
        if self.round_index == 1 or hook is None or len(self.history) % 2 == 0:
            chosen = intro
        else:
            chosen = hook
        anchor = chosen.main_start or chosen.start
        if self.length_mode == "fixed_bars":
            end = _pick_end(chosen, _bpm(song), score, self._rng)
            reason = "fixed bar class"
        else:
            end, reason = choose_solo_end(song, anchor, score, self._rng)
        return chosen, end, chosen.entry_type, reason

    def _match(self, current: SongProfile | None, chosen: SongProfile) -> float:
        """How well the current song fits the next one. The opener scores as a medium match."""
        if current is None:
            return 0.5
        return float(_score(current, chosen, self.library)["total"])

    def _song(self, song_id: str) -> SongProfile | None:
        """The library profile for ``song_id``."""
        for song in self.library:
            if song.song_id == song_id:
                return song
        return None


def choose_solo_end(
    song: SongProfile,
    main_start: float,
    score: float,
    rng: random.Random,
) -> tuple[float, str]:
    """An end in the solo window, or the minimum solo when nothing musical is there.

    A loud candidate yields to a later one. A weak match takes the earliest
    candidate. Jitter keeps two rounds from picking the same point.
    """
    low = main_start + settings.min_solo_seconds
    high = main_start + settings.max_solo_seconds
    if song.duration > 0 and song.duration <= low:
        return float(song.duration), "short song"
    if song.duration > 0:
        high = min(high, song.duration)
    if high < low:
        high = low
    pool = [
        (time, why)
        for time, why in _solo_candidates(song)
        if low - 1e-6 <= time <= high + 1e-6
    ]
    if not pool:
        end = min(high, low)
        return float(end), "no candidate in range"
    ordered = sorted(pool, key=lambda item: item[0])
    if score <= 0.4:
        chosen = ordered[0]
        reason = f"weak match, earlier {chosen[1]}"
    else:
        median = _median_energy(song)
        chosen = ordered[0]
        for later in ordered[1:]:
            if _energy_at(song, chosen[0]) <= median:
                break
            chosen = later
        if chosen is ordered[0]:
            reason = chosen[1]
        else:
            reason = f"energy stayed high, {chosen[1]}"
    jitter = rng.uniform(-4.0, 4.0)
    end = min(high, max(low, chosen[0] + jitter))
    return float(end), reason


def format_round_report(planner: SetPlanner) -> str:
    """Beat-matched blends, drops, postponed songs, and the weakest match in each round."""
    lines: list[str] = []
    rounds = sorted({play.round_index for play in planner.history})
    blends = {
        TransitionType.lowcut_layer_bass_swap.value,
        TransitionType.long_crossfade.value,
    }
    drops = {
        TransitionType.echo_cut_drop.value,
        TransitionType.filter_sweep_bass_kill_drop.value,
        TransitionType.buildup_drop.value,
    }
    for number in rounds:
        indexes = [
            index for index, play in enumerate(planner.history) if play.round_index == number
        ]
        plays = [planner.history[index] for index in indexes]
        scores = [
            planner._choice_scores[index]
            for index in indexes
            if index < len(planner._choice_scores) and planner.history[index].from_song
        ]
        blend_count = sum(1 for play in plays if play.move in blends)
        drop_count = sum(1 for play in plays if play.move in drops)
        postponed = sum(1 for round_index, _song in planner._postponed_log if round_index == number)
        joins = max(1, len(plays) - (1 if number == rounds[0] else 0))
        lowest = min(scores) if scores else 0.0
        lines.append(
            f"round {number}  blends {blend_count} of {joins}  "
            f"drops {drop_count} of {joins}  postponed {postponed}  "
            f"lowest match {lowest:.2f}"
        )
    return "\n".join(lines)


def solo_distribution(plays: list[Play]) -> str:
    """Min, median, and max solo seconds, and how many fall under 75 or over 150."""
    solos = [
        max(0.0, play.planned_end - (play.main_start or play.window_start))
        for play in plays
        if play.planned_end > 0
    ]
    if not solos:
        return "solo seconds: none"
    ordered = sorted(solos)
    median = ordered[len(ordered) // 2]
    short = sum(1 for value in solos if value < settings.min_solo_seconds - 1.0)
    long = sum(1 for value in solos if value > settings.max_solo_seconds + 1.0)
    return (
        f"solo seconds  plays {len(solos)}  min {ordered[0]:.0f}  "
        f"median {median:.0f}  max {ordered[-1]:.0f}  "
        f"under 75s {short}  over 150s {long}"
    )


def _solo_candidates(song: SongProfile) -> list[tuple[float, str]]:
    """Section ends, vocal-phrase ends, and drum-plus-bass drops."""
    found: list[tuple[float, str]] = []
    for section in song.sections:
        if section.label in {"drop", "chorus", "hook"}:
            found.append((float(section.end), f"{section.label} end"))
    for phrase in vocal_phrases(song):
        found.append((float(phrase.end), "vocal phrase end"))
    try:
        from aidj.analyzer.windows import stem_drop_times

        for drop in stem_drop_times(song):
            found.append((float(drop), "drum and bass drop"))
    except OSError:
        pass
    return found


def _energy_at(song: SongProfile, time: float) -> float:
    """Energy-curve value nearest ``time``."""
    if not song.energy_curve:
        return 0.0
    if song.duration <= 0:
        return float(song.energy_curve[0])
    index = int(time / song.duration * len(song.energy_curve))
    index = min(len(song.energy_curve) - 1, max(0, index))
    return float(song.energy_curve[index])


def _median_energy(song: SongProfile) -> float:
    """The middle of the energy curve. Missing curves do not count as loud."""
    if not song.energy_curve:
        return 1.0
    ordered = sorted(float(value) for value in song.energy_curve)
    return ordered[len(ordered) // 2]


def _mix_seconds(bpm: float) -> float:
    """A 10 to 15 second join, on a whole number of bars, near 12 seconds."""
    return fixed_join_seconds(bpm)


def _pick_end(window: WindowOption, bpm: float, score: float, rng: random.Random) -> float:
    """A long window on a strong match, a short window on a weak one."""
    if not window.end_candidates:
        return window.start + 40.0 * (240.0 / bpm if bpm else 2.0)
    ranked = sorted(window.end_candidates)
    bar = 240.0 / bpm if bpm else 2.0

    def _length(end: float) -> float:
        return (end - window.start) / bar

    short = [end for end in ranked if 28.0 <= _length(end) <= 34.0]
    medium = [end for end in ranked if 35.0 <= _length(end) <= 44.0]
    long = [end for end in ranked if 45.0 <= _length(end) <= 52.0]
    if score >= 0.7 and long:
        pool = long
    elif score <= 0.4 and short:
        pool = short
    elif medium:
        pool = medium
    else:
        pool = ranked
    chosen = rng.choice(pool)
    jitter = rng.uniform(-bar, bar)
    limit = window.start + 52.0 * bar
    floor = window.start + 24.0 * bar
    return float(min(max(chosen + jitter, floor), limit))


def _fallback_end(song: SongProfile) -> float:
    """Forty bars, or the end of a short song."""
    bpm = _bpm(song)
    end = 40.0 * (240.0 / bpm)
    if song.duration > 0:
        end = min(end, song.duration)
    return end


def _mean_energy(song: SongProfile) -> float:
    """Mean energy, or 0.5 when the curve is missing."""
    if not song.energy_curve:
        return 0.5
    return float(sum(song.energy_curve) / len(song.energy_curve))


def _bpm(song: SongProfile) -> float:
    """Grid tempo, then the display tempo, then 120."""
    if song.grid_bpm:
        return float(song.grid_bpm)
    if song.bpm:
        return float(song.bpm)
    return 120.0


def _title(song: SongProfile) -> str:
    """The file name, which is what the join log shows."""
    return Path(song.file_path).name


def _ratio(outgoing: SongProfile, incoming: SongProfile) -> float:
    """Incoming tempo over outgoing tempo, after a half-time or double-time fold."""
    left = _bpm(outgoing)
    right = _bpm(incoming)
    if left <= 0:
        return 1.0
    ratio = right / left
    while ratio > 1.5:
        ratio /= 2.0
    while ratio < 0.67:
        ratio *= 2.0
    return ratio


def _bars_between(start: float, end: float, bpm: float) -> float:
    """Bars between two times."""
    if bpm <= 0 or end <= start:
        return 0.0
    return (end - start) * bpm / 240.0
