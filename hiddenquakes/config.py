"""Settings for the monitored region. Change these to watch somewhere else."""

import os
from dataclasses import dataclass, field
from pathlib import Path

# Raw recordings are large and can be downloaded again, so they stay out of the project folder.
CACHE = Path(os.environ.get("HIDDENQUAKES_CACHE", Path.home() / ".cache" / "hiddenquakes"))
ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"

USER_AGENT = "hiddenquakes (open-source student project)"
WAVEFORM_URL = "https://service.earthscope.org/fdsnws/dataselect/1/query"
STATION_URL = "https://service.earthscope.org/fdsnws/station/1/query"
CATALOG_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"


@dataclass(frozen=True)
class Region:
    name: str = "Island of Hawaii"
    lat: tuple[float, float] = (18.8, 20.35)
    lon: tuple[float, float] = (-156.15, -154.7)
    networks: str = "HV,PT,IU"
    max_stations: int = 32
    # Depth (km) and P-wave speed (km/s); speed changes linearly between rows.
    # Approximates the 1-D model of Klein (1981) for Hawaii.
    velocity: tuple[tuple[float, float], ...] = field(
        default=((0.0, 1.9), (4.6, 6.5), (15.0, 6.9), (16.5, 8.3), (80.0, 8.4))
    )
    vp_vs: float = 1.74


REGION = Region()
