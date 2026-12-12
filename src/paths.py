"""Canonical repository path constants anchored on `.bp_serology_root`."""
from __future__ import annotations

from pathlib import Path

ROOT_MARKER = ".bp_serology_root"


def find_root(start: Path | None = None) -> Path:
    """Locate the standalone BP_serology repository root via `.bp_serology_root`."""
    origin = (start or Path(__file__)).resolve()
    candidates = [origin] if origin.is_dir() else [origin.parent]
    candidates.extend(candidates[0].parents)
    for directory in candidates:
        if (directory / ROOT_MARKER).is_file():
            return directory
    raise RuntimeError(f"Cannot find {ROOT_MARKER} from {origin}")


ROOT: Path = find_root()
DATA_DIR: Path = ROOT / "data"
TABLES_DIR: Path = DATA_DIR / "tables"
SEROLOGY_DIR: Path = DATA_DIR / "serology"
SURVEILLANCE_DIR: Path = DATA_DIR / "surveillance"
DEMOGRAPHY_DIR: Path = DATA_DIR / "demography_contact"
MAPS_DIR: Path = DATA_DIR / "maps"
RESULTS_DIR: Path = ROOT / "results"
FIGURES_DIR: Path = ROOT / "figures"
REFERENCES_DIR: Path = ROOT / "references"

__all__ = [
    "ROOT_MARKER",
    "find_root",
    "ROOT",
    "DATA_DIR",
    "TABLES_DIR",
    "SEROLOGY_DIR",
    "SURVEILLANCE_DIR",
    "DEMOGRAPHY_DIR",
    "MAPS_DIR",
    "RESULTS_DIR",
    "FIGURES_DIR",
    "REFERENCES_DIR",
]
