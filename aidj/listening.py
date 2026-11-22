"""The six transitions used for listening and for the rating log."""

from __future__ import annotations

LISTENING_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("SOLID BODY", "UDI UDI", "01_solid_into_udi-stems"),
    ("Hero Honda", "SOLID BODY", "02_hero_into_solid-stems"),
    ("Fortuner", "Gori Nache", "03_fortuner_into_gori-stems"),
    ("52 GAJ", "SOLID BODY", "04_52gaj_into_solid-stems"),
    ("Fortuner", "Hero Honda", "05_fortuner_into_hero-stems"),
    ("SOLID BODY", "Abhi Toh Party", "06_solid_into_abhi-stems"),
)

RATING_TAGS: tuple[str, ...] = (
    "smooth_beats",
    "beats_off",
    "vocals_clash",
    "cut_mid_word",
    "spoken_intro_issue",
    "mood_mismatch",
    "vibe_shift_good",
    "vibe_shift_bad",
    "too_short_to_judge",
    "too_long",
    "good_exit_point",
    "bad_exit_point",
    "good_entry_point",
    "bad_entry_point",
    "loved_it",
)
