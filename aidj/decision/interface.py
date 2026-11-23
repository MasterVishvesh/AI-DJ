"""The one question the DJ asks: what comes next, and how do we mix it."""

from __future__ import annotations

from typing import Protocol

from aidj.schemas import MixPlan, SongProfile


class DecisionEngine(Protocol):
    """Pick the next song and the plan for joining it.

    The library is open. Each call is one handoff, from the song that is
    playing to one of the songs that are ready. A long set is this call
    repeated. Implementations depend only on the schemas.
    """

    def choose_next(
        self,
        current: SongProfile,
        position: float,
        candidates: list[SongProfile],
        context: dict[str, object],
    ) -> MixPlan:
        """Return the plan from ``current`` at ``position`` into one candidate."""
