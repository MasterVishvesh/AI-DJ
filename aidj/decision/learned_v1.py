"""A later learned chooser. Step 8 does not train it."""

from __future__ import annotations

from aidj.schemas import MixPlan, SongProfile


class LearnedV1:
    """Placeholder for a model fit on ratings. Calling it raises."""

    def choose_next(
        self,
        current: SongProfile,
        position: float,
        candidates: list[SongProfile],
        context: dict[str, object],
    ) -> MixPlan:
        """Not available until ratings have been fit. Hold-out songs stay out of that fit."""
        raise NotImplementedError("learned_v1 is not trained")
