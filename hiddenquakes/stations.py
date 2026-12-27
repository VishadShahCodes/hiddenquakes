"""Chooses which seismic stations to use."""

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

import numpy as np

from .config import CACHE, REGION, STATION_URL, Region
from .geo import Projection
from .net import fetch


@dataclass(frozen=True)
class Station:
    net: str
    sta: str
    loc: str
    band: str  # first two channel letters, e.g. "HH"
    lat: float
    lon: float
    elev_m: float
    scale: float  # counts per (m/s)
    components: int

    @property
    def id(self) -> str:
        return f"{self.net}.{self.sta}"


def _rank(s: Station) -> tuple:
    """Prefer three components, then broadband, then the main location code."""
    return (-s.components, {"HH": 0, "BH": 1, "EH": 2}.get(s.band, 9), s.loc)


def parse(text: str) -> list[Station]:
    """One entry per station, from the FDSN channel-level text format."""
    groups: dict[tuple, list] = {}
    for line in text.splitlines():
        p = line.split("|")
        if line.startswith("#") or len(p) < 15 or not p[11]:
            continue
        groups.setdefault((p[0], p[1], p[2], p[3][:2]), []).append(p)
    best: dict[str, Station] = {}
    for (net, sta, loc, band), rows in groups.items():
        z = next((r for r in rows if r[3].endswith("Z")), None)
        if z is None or float(z[14]) < 40 or float(z[11]) == 0:
            continue
        n = len({r[3] for r in rows})
        s = Station(net, sta, loc, band, float(z[4]), float(z[5]), float(z[6]), abs(float(z[11])), min(n, 3))
        if s.id not in best or _rank(s) < _rank(best[s.id]):
            best[s.id] = s
    return sorted(best.values(), key=lambda s: s.id)


def spread_out(stations: list[Station], n: int, region: Region = REGION) -> list[Station]:
    """Pick n stations that cover the region evenly (farthest-point sampling).

    Dozens of sensors sit within a few km of Kilauea's summit. Using them all would
    cost bandwidth and let one local noise source look like many independent sensors.
    """
    if len(stations) <= n:
        return stations
    x, y = Projection(region).to_xy([s.lat for s in stations], [s.lon for s in stations])
    xy = np.column_stack([x, y])
    penalty = np.array([1.0 if s.components == 3 else 0.6 for s in stations])
    chosen = [int(np.argmin(np.hypot(*(xy - np.median(xy, axis=0)).T)))]
    dist = np.hypot(*(xy - xy[chosen[0]]).T)
    while len(chosen) < n:
        score = dist * penalty
        score[chosen] = -1
        i = int(np.argmax(score))
        chosen.append(i)
        dist = np.minimum(dist, np.hypot(*(xy - xy[i]).T))
    return sorted((stations[i] for i in chosen), key=lambda s: s.id)


def load(region: Region = REGION, when: datetime | None = None, refresh: bool = False) -> list[Station]:
    path = CACHE / "stations.json"
    if path.exists() and not refresh:
        return [Station(**d) for d in json.loads(path.read_text())]
    when = when or datetime.now(UTC).replace(tzinfo=None)
    text = fetch(
        f"{STATION_URL}?level=channel&format=text&channel=HH?,BH?,EH?&network={region.networks}"
        f"&starttime={when:%Y-%m-%dT%H:%M:%S}&minlatitude={region.lat[0]}&maxlatitude={region.lat[1]}"
        f"&minlongitude={region.lon[0]}&maxlongitude={region.lon[1]}"
    ).decode()
    stations = spread_out(parse(text), region.max_stations, region)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(s) for s in stations], indent=1))
    return stations
