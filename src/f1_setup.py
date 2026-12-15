"""Shared setup: enables the FastF1 cache in the project's cache/ folder."""
from pathlib import Path

import fastf1

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "cache"
DATA_DIR = PROJECT_ROOT / "data"
CHARTS_DIR = PROJECT_ROOT / "charts"


def enable_cache() -> Path:
    """Enable FastF1's on-disk cache and return its path."""
    CACHE_DIR.mkdir(exist_ok=True)
    fastf1.Cache.configure(cache_dir=str(CACHE_DIR))
    return CACHE_DIR


def load_session(year: int, event, session: str = "R", **load_kwargs):
    """Load a FastF1 session with the cache enabled.

    Example: load_session(2026, "Monza", "Q")
    """
    enable_cache()
    s = fastf1.get_session(year, event, session)
    s.load(**load_kwargs)
    return s
