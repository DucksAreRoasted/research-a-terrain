"""Resolve generated data relative to the launch directory or an explicit data root."""
import os
from pathlib import Path

RESULTS = Path(os.environ.get("RESEARCH_A_RESULTS", "results")).expanduser().resolve()
