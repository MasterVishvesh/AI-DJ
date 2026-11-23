"""Confirm the package can be imported."""

import aidj
from aidj.config import settings


def test_package_imports() -> None:
    """The top-level package exposes a version."""
    assert aidj.__version__ == "0.1.0"


def test_settings_use_project_paths() -> None:
    """Storage paths live under the repository data directory."""
    assert settings.sample_rate == 44100
    assert settings.target_loudness_lufs == -14.0
    assert settings.database_path.name == "features.db"
    assert settings.cache_dir.name == "cache"
