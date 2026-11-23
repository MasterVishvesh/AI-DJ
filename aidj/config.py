"""Paths and audio defaults. No absolute paths are hard-coded."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def project_root() -> Path:
    """Return the repository root, the parent directory of this package."""
    return Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Settings shared by later analysis and playback steps."""

    data_dir: Path
    raw_tracks_dir: Path
    cache_dir: Path
    stems_dir: Path
    database_path: Path
    sample_rate: int = 44100
    target_loudness_lufs: float = -14.0
    demucs_threads: int = 2
    min_played_fraction: float = 0.35
    overlap_bars: int = 4
    max_overlap_seconds: float = 10.0
    glide_bars: int = 8
    glide_skip_ratio: float = 0.015
    usable_grid_quality: float = 0.6
    holdout_fraction: float = 0.25
    holdout_seed: int = 6
    weight_tempo: float = 0.40
    weight_key: float = 0.15
    weight_vibe: float = 0.30
    weight_energy: float = 0.15
    instrumental_break_seconds: float = 8.0
    vocal_phrase_gap_seconds: float = 0.4
    play_window_min_seconds: float = 60.0
    play_window_max_seconds: float = 100.0
    move_lowcut_hz: float = 320.0
    move_lowcut_order: int = 4
    move_lowcut_seconds: float = 8.0
    move_lowcut_min_seconds: float = 3.0
    move_lowcut_max_seconds: float = 8.0
    move_lowcut_min_bars: int = 2
    move_lowcut_max_bars: int = 4
    move_drop_seconds: float = 1.4
    move_drop_min_seconds: float = 1.0
    move_drop_max_seconds: float = 1.5
    move_bass_kill_seconds: float = 0.15
    move_drop_dip_seconds: float = 0.15
    move_drop_dip_min_seconds: float = 0.10
    move_drop_dip_max_seconds: float = 0.20
    move_echo_seconds: float = 1.0
    move_echo_cut_seconds: float = 0.05
    move_echo_tail_seconds: float = 0.3
    move_build_bars: int = 8
    move_build_min_bars: int = 4
    move_build_max_bars: int = 8
    move_crossfade_seconds: float = 12.0
    move_crossfade_min_seconds: float = 8.0
    move_crossfade_max_seconds: float = 15.0
    move_min_seconds: float = 3.0
    move_max_seconds: float = 15.0
    move_max_stretch: float = 0.06
    move_small_gap: float = 0.04
    move_meeting_gap: float = 0.12
    move_key_clash_steps: int = 2
    move_key_confidence: float = 0.5
    move_energy_rise: float = 0.15
    move_vibe_similar: float = 0.85
    move_choice_seed: int = 8
    main_start_rule: str = "reliable"
    join_policy: str = "by_move"
    join_energy_step: float = 0.25
    tempo_mode: str = "a_master"
    move_middle_gap: float = 0.03
    move_lock_gap: float = 0.08
    length_mode: str = "adaptive"
    min_solo_seconds: float = 75.0
    max_solo_seconds: float = 150.0
    match_floor: float = 0.45
    render_channels: str = "stereo"
    simple_mode: bool = True
    simple_search_start: float = 120.0
    max_play_seconds: float = 200.0
    simple_beat_quality: float = 0.8
    simple_tempo_gap: float = 0.08
    simple_blend_bars: int = 8
    simple_fallback_bars: int = 8
    simple_end_margin: float = 12.0

    @classmethod
    def load(cls) -> Settings:
        """Build settings from the repository layout."""
        data = project_root() / "data"
        return cls(
            data_dir=data,
            raw_tracks_dir=data / "raw_tracks",
            cache_dir=data / "cache",
            stems_dir=data / "stems",
            database_path=data / "features.db",
        )


settings = Settings.load()
