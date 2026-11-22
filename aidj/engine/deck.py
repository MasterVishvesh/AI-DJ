"""One virtual deck: the audio it holds and where playback is."""

from __future__ import annotations

import numpy as np

from aidj.schemas import DeckState, SongProfile


class Deck:
    """Playback state for a single song. Rendering reads this; it does not play audio."""

    def __init__(
        self,
        profile: SongProfile,
        audio: np.ndarray,
        stems: dict[str, np.ndarray] | None = None,
    ) -> None:
        """Hold one song's mix, and any stems that were already separated."""
        self.profile = profile
        self.audio = np.asarray(audio, dtype=np.float32)
        self.stems = stems or {}
        self.position = 0.0
        self.tempo_ratio = 1.0
        self.gains: dict[str, float] = {"deck": 1.0}

    def state(self) -> DeckState:
        """A snapshot the API and the live loop can store."""
        return DeckState(
            song_id=self.profile.song_id,
            position=self.position,
            tempo_ratio=self.tempo_ratio,
            gains=dict(self.gains),
            active_effects=[],
        )
