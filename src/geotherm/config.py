"""Project paths, CRS constants, spatial domain bounds, and QC configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Canonical coordinate reference systems
CANONICAL_CRS = "EPSG:5514"  # S-JTSK / Krovak East North (negative X, Y in meters)
WGS84_CRS = "EPSG:4326"

# Valid Czechia bounding boxes (with conservative margin for border boreholes)
# EPSG:5514: Easting (X) in [-930000, -410000], Northing (Y) in [-1250000, -920000]
CZ_SJTSK_X_MIN = -930_000.0
CZ_SJTSK_X_MAX = -410_000.0
CZ_SJTSK_Y_MIN = -1_250_000.0
CZ_SJTSK_Y_MAX = -920_000.0

# Extended cross-border buffer for MAJOR heat-flow stations
BUFFER_SJTSK_X_MIN = -1_150_000.0
BUFFER_SJTSK_X_MAX = -200_000.0
BUFFER_SJTSK_Y_MIN = -1_450_000.0
BUFFER_SJTSK_Y_MAX = -720_000.0

# WGS84 Czechia & buffer bounds
CZ_LON_MIN, CZ_LON_MAX = 11.8, 19.2
CZ_LAT_MIN, CZ_LAT_MAX = 48.3, 51.3
BUFFER_LON_MIN, BUFFER_LON_MAX = 9.0, 22.0
BUFFER_LAT_MIN, BUFFER_LAT_MAX = 46.5, 53.0

# Canonical 100 km grid square codes (rows A..E West->East, cols 1..3 North->South)
SQUARE_CODES: tuple[str, ...] = (
    "A1",
    "A2",
    "A3",
    "B1",
    "B2",
    "B3",
    "C1",
    "C2",
    "C3",
    "D1",
    "D2",
    "D3",
    "E1",
    "E2",
    "E3",
)


def find_project_root(start: Path | None = None) -> Path:
    """Locate repository root by walking upwards until pyproject.toml or .git is found."""
    cur = (start or Path(__file__)).resolve()
    for candidate in [cur, *cur.parents]:
        if (candidate / "pyproject.toml").exists() or (candidate / ".git").exists():
            return candidate
    return Path.cwd().resolve()


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved workspace directory layout."""

    root: Path = field(default_factory=find_project_root)

    @property
    def data_internal(self) -> Path:
        return self.root / "data_internal"

    @property
    def squares_root(self) -> Path:
        return self.data_internal / "mapa_vrty_ctverce_100km"

    @property
    def lithology_root(self) -> Path:
        return self.data_internal / "geologicke_profily_vrtu"

    @property
    def data_work(self) -> Path:
        return self.root / "data_work"

    @property
    def interim(self) -> Path:
        return self.data_work / "interim"

    @property
    def processed(self) -> Path:
        return self.data_work / "processed"

    @property
    def eda_figures(self) -> Path:
        return self.interim / "eda_figures"

    @property
    def data_external(self) -> Path:
        return self.root / "data" / "external"

    @property
    def data_public(self) -> Path:
        return self.root / "data" / "public"

    def ensure_work_dirs(self) -> None:
        """Create local working output directories if missing."""
        self.interim.mkdir(parents=True, exist_ok=True)
        self.processed.mkdir(parents=True, exist_ok=True)
        self.eda_figures.mkdir(parents=True, exist_ok=True)


@dataclass
class QCConfig:
    """Thresholds for temperature log quality control and anomaly flagging."""

    shallow_seasonal_cutoff_m: float = 30.0
    paleoclimate_layer_m: float = 300.0
    kubik_surface_delta_warn_c: float = 4.0
    kubik_surface_delta_severe_c: float = 8.0
    kubik_max_eval_depth_m: float = 25.0
    min_gradient_c_per_km: float = 0.0
    convective_gradient_c_per_km: float = 65.0
    extreme_step_jump_c: float = 5.0
    repeat_log_delta_warn_c: float = 1.0
    spatial_match_radius_m: float = 500.0

    @classmethod
    def from_yaml(cls, path: Path) -> QCConfig:
        """Load QC configuration overrides from a YAML file."""
        with path.open("r", encoding="utf-8") as fh:
            data: dict[str, Any] = yaml.safe_load(fh) or {}
        qc_section = data.get("qc", data)
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in qc_section.items() if k in valid_fields}
        return cls(**filtered)
