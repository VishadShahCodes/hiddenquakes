"""The official USGS earthquake list, used for calibration and comparison."""

from dataclasses import dataclass
from datetime import UTC, datetime

from .config import CATALOG_URL, REGION, Region
from .net import fetch


@dataclass(frozen=True)
class Quake:
    id: str
    time: float  # seconds since 1970, UTC
    lat: float
    lon: float
    depth: float
    mag: float
    place: str = ""


def parse(text: str) -> list[Quake]:
    out = []
    for line in text.splitlines():
        p = line.split("|")
        if line.startswith("#") or len(p) < 13 or not p[10]:
            continue
        t = datetime.fromisoformat(p[1]).replace(tzinfo=UTC).timestamp()
        out.append(Quake(p[0], t, float(p[2]), float(p[3]), float(p[4] or 0), float(p[10]), p[12]))
    return sorted(out, key=lambda q: q.time)


def load(start: datetime, end: datetime, region: Region = REGION, extra: str = "") -> list[Quake]:
    return parse(
        fetch(
            f"{CATALOG_URL}?format=text&eventtype=earthquake&starttime={start:%Y-%m-%dT%H:%M:%S}"
            f"&endtime={end:%Y-%m-%dT%H:%M:%S}&minlatitude={region.lat[0]}&maxlatitude={region.lat[1]}"
            f"&minlongitude={region.lon[0]}&maxlongitude={region.lon[1]}{extra}"
        ).decode()
    )
