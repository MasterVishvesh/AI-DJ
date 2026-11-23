"""Run logs. A failure here is recorded and then ignored, so playback continues."""

from __future__ import annotations

from aidj.logs.writer import (
    SCHEMA_VERSION,
    active,
    emit,
    finish_run,
    start_run,
)

__all__ = ["SCHEMA_VERSION", "active", "emit", "finish_run", "start_run"]
