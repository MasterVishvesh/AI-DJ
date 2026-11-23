"""Typed contracts shared by analysis, decisions, and playback."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ApiModel(BaseModel):
    """Base model with JSON helpers and a strict field set."""

    model_config = ConfigDict(extra="forbid")

    def to_json(self) -> str:
        """Serialize this object to a JSON string."""
        return self.model_dump_json()

    @classmethod
    def from_json(cls, payload: str) -> Self:
        """Rebuild this object from a JSON string."""
        return cls.model_validate_json(payload)


class TempoStrategy(str, Enum):
    """How the incoming song is aligned in tempo."""

    match = "match"
    half_time = "half_time"
    double_time = "double_time"
    ramp = "ramp"
    none = "none"


class TransitionType(str, Enum):
    """The mixer move used while two songs overlap."""

    blend = "blend"
    bass_swap = "bass_swap"
    echo_out = "echo_out"
    filter_sweep = "filter_sweep"
    stem_swap = "stem_swap"
    cut = "cut"
    lowcut_layer_bass_swap = "lowcut_layer_bass_swap"
    filter_sweep_bass_kill_drop = "filter_sweep_bass_kill_drop"
    echo_cut_drop = "echo_cut_drop"
    buildup_drop = "buildup_drop"
    long_crossfade = "long_crossfade"


class Section(ApiModel):
    """A labeled span of a song, in seconds."""

    label: str
    start: float
    end: float


class TempoCandidate(ApiModel):
    """One tempo hypothesis and how strongly it is believed."""

    bpm: float
    confidence: float


class PhraseTempo(ApiModel):
    """Tempo of one 8-bar stretch. ``regular`` is false when that stretch has no pulse."""

    start: float
    end: float
    bpm: float | None = None
    regular: bool = False


class TimeSpan(ApiModel):
    """A start and end, in seconds. Reliable spans also carry their local tempo."""

    start: float
    end: float
    local_bpm: float | None = None
    local_offset: float | None = None


class LocalTempo(ApiModel):
    """One steady tempo fitted to the beats between ``start`` and ``end``."""

    start: float
    end: float
    local_bpm: float
    local_offset: float
    local_residual_ms: float


class CuePoint(ApiModel):
    """One mix point. ``beatmatch_ok`` is false when the beat grid there is not reliable."""

    time: float
    beatmatch_ok: bool = True


class SongProfile(ApiModel):
    """Everything known about one song.

    Analysis fields default to empty so ingestion can store a profile
    before beats, key, stems, or embeddings exist.
    """

    song_id: str
    file_path: str
    file_hash: str
    duration: float = 0.0
    loudness_lufs: float | None = None
    tempo_candidates: list[TempoCandidate] = Field(default_factory=list)
    bpm: float | None = None
    beat_times: list[float] = Field(default_factory=list)
    downbeat_times: list[float] = Field(default_factory=list)
    grid_bpm: float | None = None
    grid_offset: float | None = None
    grid_residual_ms: float | None = None
    tempo_stable: bool | None = None
    whole_song_stable: bool | None = None
    grid_reliable_regions: list[TimeSpan] = Field(default_factory=list)
    local_tempo_map: list[LocalTempo] = Field(default_factory=list)
    phrase_tempos: list[PhraseTempo] = Field(default_factory=list)
    key: str | None = None
    camelot_code: str | None = None
    key_confidence: float | None = None
    sections: list[Section] = Field(default_factory=list)
    phrase_boundaries: list[float] = Field(default_factory=list)
    energy_curve: list[float] = Field(default_factory=list)
    vocal_activity: list[float] = Field(default_factory=list)
    stem_paths: dict[str, str] = Field(default_factory=dict)
    embedding: list[float] | None = None
    status: str = ""
    stage_times: dict[str, float] = Field(default_factory=dict)
    tags: dict[str, str] = Field(default_factory=dict)
    beat_quality: float | None = None
    has_usable_grid: bool = False
    holdout: bool = False
    duplicate_group: str | None = None
    alias_of: str | None = None
    instrumental_breaks: list[TimeSpan] = Field(default_factory=list)
    beatmatch_regions: list[TimeSpan] = Field(default_factory=list)
    vocal_estimated: bool = False

    @field_validator("file_path", mode="before")
    @classmethod
    def _coerce_path(cls, value: str | Path) -> str:
        """Store paths as strings so the profile can live in JSON."""
        return str(value)

    @field_validator("tags", mode="before")
    @classmethod
    def _coerce_tags(cls, value: object) -> object:
        """Accept the older list form. Those profiles stored an empty list."""
        if value is None or value == []:
            return {}
        if isinstance(value, list):
            return {}
        return value


class WindowOption(ApiModel):
    """One way to play a song.

    ``entry_point`` is where the song can first be heard. ``main_start`` is
    the takeover. ``start`` is the takeover as well, so older callers keep
    working. The end candidates are where the next overlap may begin.
    """

    start: float
    end_candidates: list[float] = Field(default_factory=list)
    entry_type: str = "intro"
    evidence: str = ""
    entry_point: float = 0.0
    main_start: float = 0.0


class Play(ApiModel):
    """One planned pass through a song window, and the move that enters it."""

    song_id: str
    window_start: float
    window_end: float
    entry_type: str = "intro"
    move: str = ""
    round_index: int = 1
    bars: float = 0.0
    transition_seconds: float = 0.0
    stretch_outgoing: float = 0.0
    stretch_incoming: float = 0.0
    from_song: str = ""
    entry_point: float = 0.0
    main_start: float = 0.0
    planned_end: float = 0.0
    vocal_mode: str = ""
    outgoing_lowpass: bool = False
    end_reason: str = ""
    simple: bool = False
    fade_outgoing_vocals: bool = False


class MixPlan(ApiModel):
    """A decision engine's plan for one transition.

    ``a_exit`` is when the outgoing song is fully gone. ``b_entry`` is when
    the incoming song starts. The overlap is the ``overlap_bars`` before
    ``a_exit`` and the same number of bars after ``b_entry``. ``tempo_ratio``
    is the incoming tempo divided by the outgoing tempo, after choosing
    half-time or double-time when that lands closer to 1.
    """

    from_song: str
    to_song: str
    mix_out_time: float
    mix_in_time: float
    duration_bars: int
    tempo_strategy: TempoStrategy
    transition_type: TransitionType
    automation: dict[str, list[tuple[float, float]]] = Field(default_factory=dict)
    a_overlap_start: float | None = None
    a_exit: float | None = None
    b_entry: float | None = None
    b_overlap_end: float | None = None
    overlap_bars: int = 0
    tempo_ratio: float | None = None
    beatmatch_ok: bool = False
    fade_outgoing_vocals: bool = False
    incoming_vocal_fraction: float = 0.0
    lowpass_outgoing: bool = False
    glide_bars: int = 0
    exit_vocal_energy: float | None = None
    quieter_exit_found: bool = False
    vocal_path: str = ""
    stems_pending: bool = False
    score_breakdown: dict[str, float] = Field(default_factory=dict)
    stretch_outgoing: float = 0.0
    stretch_incoming: float = 0.0
    meeting_bpm: float | None = None


class DeckState(ApiModel):
    """Live playback state for one deck.

    ``gains`` maps a control name (deck, stem, or band) to a linear gain.
    ``active_effects`` lists the effect names currently enabled.
    """

    song_id: str
    position: float
    tempo_ratio: float = 1.0
    gains: dict[str, float] = Field(default_factory=dict)
    active_effects: list[str] = Field(default_factory=list)
