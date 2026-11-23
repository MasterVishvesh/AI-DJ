"""Overlap length, the intro mix-in, and the played-fraction floor."""

from __future__ import annotations

from aidj.analyzer.structure import choose_play_window, find_mix_in_candidates
from aidj.analyzer.transition import build_mix_plan, choose_tempo, snap_overlap_bars
from aidj.analyzer.vocal_estimate import set_estimate_accepted
from aidj.schemas import CuePoint, LocalTempo, Section, SongProfile, TempoStrategy, TimeSpan


def test_overlap_defaults_to_four_bars_and_can_be_two_or_eight() -> None:
    """The normal overlap is 4 bars, a long blend is 8, and under 2 is not beatmatched."""
    assert snap_overlap_bars(20) == 8
    assert snap_overlap_bars(13) == 8
    assert snap_overlap_bars(5) == 4
    assert snap_overlap_bars(3.9) == 2
    assert snap_overlap_bars(1.5) == 0

    outgoing = _silent(_steady("out", 120.0, 80.0))
    incoming = _silent(_steady("in", 120.0, 40.0))
    plan = build_mix_plan(
        outgoing,
        incoming,
        a_exit=40.0,
        b_entry=0.0,
        beatmatch_a=True,
        beatmatch_b=True,
    )
    # Four bars at 120 BPM is 8 seconds, under the 10 second cap.
    assert plan.overlap_bars == 4
    assert plan.beatmatch_ok is True
    assert abs((plan.a_exit or 0) - 40.0) < 1e-6
    assert abs((plan.a_overlap_start or 0) - 32.0) < 1e-3
    assert abs((plan.b_overlap_end or 0) - 8.0) < 1e-3
    assert plan.tempo_ratio is not None and abs(plan.tempo_ratio - 1.0) < 1e-6
    assert plan.glide_bars == 0

    long = build_mix_plan(
        _silent(_steady("out", 200.0, 60.0)),
        _silent(_steady("in", 200.0, 60.0)),
        a_exit=30.0,
        b_entry=0.0,
        beatmatch_a=True,
        beatmatch_b=True,
        overlap_bars=8,
    )
    assert long.overlap_bars == 8
    assert long.beatmatch_ok is True
    assert (long.a_exit or 0) - (long.a_overlap_start or 0) <= 10.0 + 1e-3

    quick = build_mix_plan(
        outgoing,
        incoming,
        a_exit=40.0,
        b_entry=0.0,
        beatmatch_a=True,
        beatmatch_b=True,
        overlap_bars=2,
    )
    assert quick.overlap_bars == 2
    assert quick.beatmatch_ok is True

    capped = build_mix_plan(
        _silent(_steady("slow-out", 90.0, 80.0)),
        _silent(_steady("slow-in", 90.0, 80.0)),
        a_exit=40.0,
        b_entry=0.0,
        beatmatch_a=True,
        beatmatch_b=True,
    )
    assert capped.overlap_bars == 2
    assert (capped.a_exit or 0) - (capped.a_overlap_start or 0) <= 10.0 + 1e-3

    short = build_mix_plan(
        _steady("out", 120.0, 1.5),
        _steady("in", 120.0, 1.5),
        a_exit=1.5,
        b_entry=0.0,
        beatmatch_a=True,
        beatmatch_b=True,
    )
    assert short.overlap_bars == 0
    assert short.beatmatch_ok is False


def test_half_time_is_chosen_when_it_is_closer_to_one() -> None:
    """180 against 90 is played at half time instead of stretched by half."""
    _rate, ratio, strategy = choose_tempo(90.0, 180.0)
    assert strategy is TempoStrategy.half_time
    assert abs(ratio - 1.0) < 1e-6


def test_a_reliable_intro_is_the_mix_in() -> None:
    """The first reliable phrase is used, not a phrase after the intro."""
    profile = _steady("body", 127.0, 177.0)
    profile = profile.model_copy(
        update={
            "phrase_boundaries": [2.6 + index * (240.0 / 127.0) for index in range(8)],
            "sections": [
                Section(label="intro", start=0.0, end=40.0),
                Section(label="outro", start=160.0, end=177.0),
            ],
        }
    )
    mix_in = find_mix_in_candidates(profile)
    assert mix_in == [CuePoint(time=2.6, beatmatch_ok=True)]


def test_a_short_chain_window_stays_beatmatched() -> None:
    """A played fraction under the preference does not turn beatmatching off."""
    region = TimeSpan(start=30.0, end=70.0, local_bpm=120.0, local_offset=30.0)
    profile = SongProfile(
        song_id="short",
        file_path="short.wav",
        file_hash="short",
        duration=100.0,
        bpm=120.0,
        beat_times=[30.0 + index * 0.5 for index in range(80)],
        phrase_boundaries=[30.0],
        grid_reliable_regions=[region],
        local_tempo_map=[
            LocalTempo(
                start=30.0,
                end=70.0,
                local_bpm=120.0,
                local_offset=30.0,
                local_residual_ms=0.0,
            )
        ],
        sections=[
            Section(label="intro", start=0.0, end=10.0),
            Section(label="outro", start=90.0, end=100.0),
        ],
    )
    entry, exit_point = choose_play_window(profile, min_played_fraction=0.5)
    played = (exit_point.time - entry.time) / profile.duration
    assert entry.beatmatch_ok is True
    assert exit_point.beatmatch_ok is True
    assert entry.time == 30.0
    assert exit_point.time > 60.0
    assert played < 0.5


def test_exit_lands_on_the_quietest_bar_within_two_phrases() -> None:
    """A quieter bar two phrases away wins over a nearer, louder bar."""
    activity = _activity(80.0)
    _set_beat(activity, 11.5, 12.0, 0.0)
    _set_beat(activity, 35.5, 36.0, 0.6)
    _set_beat(activity, 3.5, 4.0, 0.0)
    outgoing = _steady("out", 120.0, 80.0).model_copy(update={"vocal_activity": activity})
    incoming = _steady("in", 120.0, 40.0)
    plan = build_mix_plan(
        outgoing,
        incoming,
        a_exit=40.0,
        b_entry=0.0,
        beatmatch_a=True,
        beatmatch_b=True,
    )
    assert plan.a_exit is not None and abs(plan.a_exit - 12.0) < 1e-3
    assert plan.quieter_exit_found is True
    assert plan.exit_vocal_energy is not None and plan.exit_vocal_energy < 0.05


def test_exit_search_keeps_the_played_fraction_floor() -> None:
    """A quieter bar that would play too little of the song is not used."""
    activity = _activity(80.0)
    _set_beat(activity, 11.5, 12.0, 0.0)
    _set_beat(activity, 35.5, 36.0, 0.4)
    outgoing = _steady("out", 120.0, 80.0).model_copy(update={"vocal_activity": activity})
    plan = build_mix_plan(
        outgoing,
        _steady("in", 120.0, 40.0),
        a_exit=40.0,
        b_entry=0.0,
        beatmatch_a=True,
        beatmatch_b=True,
        a_entry=0.0,
        min_played_fraction=0.35,
    )
    assert plan.a_exit is not None and abs(plan.a_exit - 36.0) < 1e-3


def test_a_phrase_ending_wins_a_close_energy_tie() -> None:
    """When two bars are almost equally quiet, the end of the vocal phrase is used."""
    activity = _activity(80.0)
    _set_beat(activity, 15.5, 16.0, 0.02)
    _set_beat(activity, 35.0, 36.0, 0.0)
    outgoing = _steady("out", 120.0, 80.0).model_copy(update={"vocal_activity": activity})
    plan = build_mix_plan(
        outgoing,
        _steady("in", 120.0, 40.0),
        a_exit=40.0,
        b_entry=0.0,
        beatmatch_a=True,
        beatmatch_b=True,
    )
    assert plan.a_exit is not None and abs(plan.a_exit - 16.0) < 1e-3


def test_intro_vocals_play_when_the_outgoing_vocal_is_already_gone() -> None:
    """B's intro is left in when A is silent at the moment B enters."""
    outgoing = _steady("out", 120.0, 80.0).model_copy(
        update={
            "vocal_activity": _activity(80.0, quiet_from=0.0, quiet_to=80.0),
            "stem_paths": {"vocals": "vocals.wav", "drums": "drums.wav"},
        }
    )
    incoming = _steady("in", 120.0, 40.0).model_copy(
        update={
            "vocal_activity": _activity(40.0),
            "stem_paths": {"vocals": "b-vocals.wav", "instrumental": "b-inst.wav"},
        }
    )
    plan = build_mix_plan(
        outgoing,
        incoming,
        a_exit=40.0,
        b_entry=2.0,
        beatmatch_a=True,
        beatmatch_b=True,
    )
    assert plan.incoming_vocal_fraction == 0.0
    assert "intro_vocals" in plan.vocal_path


def test_a_quiet_bar_is_chosen_for_the_exit() -> None:
    """The exit moves to a nearby bar whose previous bar is under the vocal threshold."""
    outgoing = _steady("out", 120.0, 80.0).model_copy(
        update={"vocal_activity": _activity(80.0, quiet_from=34.0, quiet_to=36.0)}
    )
    incoming = _steady("in", 120.0, 40.0)
    plan = build_mix_plan(
        outgoing,
        incoming,
        a_exit=40.0,
        b_entry=0.0,
        beatmatch_a=True,
        beatmatch_b=True,
    )
    assert plan.a_exit is not None and abs(plan.a_exit - 36.0) < 1e-3
    assert plan.fade_outgoing_vocals is False
    assert plan.beatmatch_ok is True


def test_vocals_are_faded_when_no_quiet_bar_exists() -> None:
    """A vocal stem fades out, and the incoming vocal waits, when every bar is sung."""
    outgoing = _steady("out", 120.0, 80.0).model_copy(
        update={
            "vocal_activity": _activity(80.0),
            "stem_paths": {"vocals": "vocals.wav", "drums": "drums.wav"},
        }
    )
    incoming = _steady("in", 120.0, 40.0).model_copy(
        update={
            "vocal_activity": _activity(40.0),
            "stem_paths": {"vocals": "b-vocals.wav", "instrumental": "b-inst.wav"},
        }
    )
    plan = build_mix_plan(
        outgoing,
        incoming,
        a_exit=40.0,
        b_entry=0.0,
        beatmatch_a=True,
        beatmatch_b=True,
    )
    assert plan.fade_outgoing_vocals is True
    assert plan.incoming_vocal_fraction >= 0.5
    assert plan.lowpass_outgoing is False
    assert plan.beatmatch_ok is True


def test_without_vocals_there_is_no_vocal_handling() -> None:
    """No stems and no estimate leaves the overlap alone."""
    plan = build_mix_plan(
        _steady("out", 120.0, 80.0),
        _steady("in", 120.0, 40.0),
        a_exit=40.0,
        b_entry=0.0,
        beatmatch_a=True,
        beatmatch_b=True,
    )
    assert plan.lowpass_outgoing is False
    assert plan.fade_outgoing_vocals is False
    assert plan.vocal_path == ""
    assert plan.overlap_bars == 4
    assert plan.beatmatch_ok is True


def test_an_estimate_fades_with_a_filter_and_skips_the_instrumental() -> None:
    """A validated estimate takes the quiet exit and does not use an instrumental entry."""
    outgoing = _steady("out", 120.0, 80.0).model_copy(
        update={
            "vocal_activity": _activity(80.0, quiet_from=38.0, quiet_to=42.0),
            "vocal_estimated": True,
        }
    )
    incoming = _steady("in", 120.0, 40.0).model_copy(
        update={
            "vocal_activity": _activity(40.0),
            "stem_paths": {"instrumental": "b-inst.wav", "vocals": "b-vocals.wav"},
        }
    )
    set_estimate_accepted(True)
    try:
        plan = build_mix_plan(
            outgoing,
            incoming,
            a_exit=40.0,
            b_entry=0.0,
            beatmatch_a=True,
            beatmatch_b=True,
        )
    finally:
        set_estimate_accepted(None)
    assert plan.fade_outgoing_vocals is False
    assert plan.lowpass_outgoing is False
    assert "instrumental_entry" not in plan.vocal_path
    assert "quiet_exit" in plan.vocal_path
    assert plan.overlap_bars == 4


def test_glide_is_skipped_when_the_tempos_already_agree() -> None:
    """A ratio inside 1.5 percent does not ask for a glide. A larger one does."""
    close = build_mix_plan(
        _steady("out", 120.0, 80.0),
        _steady("in", 121.0, 80.0),
        a_exit=40.0,
        b_entry=0.0,
        beatmatch_a=True,
        beatmatch_b=True,
    )
    assert close.glide_bars == 0
    apart = build_mix_plan(
        _steady("out", 90.0, 80.0),
        _steady("in", 120.0, 80.0),
        a_exit=40.0,
        b_entry=0.0,
        beatmatch_a=True,
        beatmatch_b=True,
    )
    assert apart.tempo_ratio is not None and abs(apart.tempo_ratio - 1.0) > 0.015
    assert apart.glide_bars == 8


def _silent(profile: SongProfile) -> SongProfile:
    """The same song with vocal activity present and silent, so the exit can stay."""
    frames = max(int(profile.duration / 0.5), 1)
    return profile.model_copy(update={"vocal_activity": [0.0] * frames})


def _set_beat(activity: list[float], start: float, end: float, value: float) -> None:
    """Overwrite vocal frames that fall in ``[start, end)``."""
    for index, _time in enumerate(activity):
        time = index * 0.5
        if start - 1e-6 <= time < end:
            activity[index] = value


def _activity(
    duration: float,
    quiet_from: float | None = None,
    quiet_to: float | None = None,
) -> list[float]:
    """Vocal activity at two frames a second, loud except for an optional quiet span."""
    frames = int(duration / 0.5)
    values = [1.0] * frames
    if quiet_from is None or quiet_to is None:
        return values
    for index in range(frames):
        time = index * 0.5
        if quiet_from - 1e-6 <= time < quiet_to:
            values[index] = 0.0
    return values


def _steady(song_id: str, bpm: float, duration: float) -> SongProfile:
    """A song whose whole length is one reliable tempo."""
    period = 60.0 / bpm
    beats = [index * period for index in range(int(duration / period))]
    region = TimeSpan(start=0.0, end=duration, local_bpm=bpm, local_offset=0.0)
    segment = LocalTempo(
        start=0.0,
        end=duration,
        local_bpm=bpm,
        local_offset=0.0,
        local_residual_ms=0.0,
    )
    return SongProfile(
        song_id=song_id,
        file_path=f"{song_id}.wav",
        file_hash=song_id,
        duration=duration,
        bpm=bpm,
        grid_bpm=bpm,
        beat_times=beats,
        grid_reliable_regions=[region],
        local_tempo_map=[segment],
    )
