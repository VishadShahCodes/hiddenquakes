"""Downloads ground-motion recordings and keeps a local copy."""

import io
from datetime import datetime, timedelta

import obspy

from .config import CACHE, WAVEFORM_URL
from .net import fetch
from .stations import Station


def request_body(stations: list[Station], start: datetime, end: datetime) -> bytes:
    t0, t1 = (f"{t:%Y-%m-%dT%H:%M:%S}" for t in (start, end))
    return "\n".join(f"{s.net} {s.sta} {s.loc or '--'} {s.band}? {t0} {t1}" for s in stations).encode()


def download(stations: list[Station], start: datetime, seconds: float, cache: bool = True) -> bytes:
    """Raw miniSEED for one time window."""
    path = CACHE / "waveforms" / f"{start:%Y%m%dT%H%M%S}_{int(seconds)}.mseed"
    if cache and path.exists():
        return path.read_bytes()
    raw = fetch(WAVEFORM_URL, request_body(stations, start, start + timedelta(seconds=seconds)), timeout=110)
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(path)
    return raw


def read(raw: bytes) -> obspy.Stream:
    if not raw:
        return obspy.Stream()
    st = obspy.read(io.BytesIO(raw), format="MSEED")
    st.merge(method=1, fill_value=None)
    return st.split()  # gaps become separate traces instead of invented data


def load(stations: list[Station], start: datetime, seconds: float, cache: bool = True) -> obspy.Stream:
    return read(download(stations, start, seconds, cache))
