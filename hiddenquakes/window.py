"""One time window, boiled down to what the later steps need.

Recordings are ~30 MB per hour. This keeps only the wave arrivals and a coarse loudness
curve per station, so experiments on the later steps rerun in seconds.
"""

from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import obspy

from . import picker, waveforms
from .config import CACHE
from .picker import Picks

BIN = 0.5  # seconds per loudness sample


@dataclass
class Window:
    start: float
    length: float
    picks: Picks
    loudness: np.ndarray  # [station, bin] peak ground speed in m/s, NaN where there is no data

    def uptime(self) -> np.ndarray:
        return np.isfinite(self.loudness).mean(axis=1)


def loudness(stream: obspy.Stream, stations, start: float, length: float) -> np.ndarray:
    """Peak ground speed between 1 and 15 Hz in every half second."""
    index = {s.id: i for i, s in enumerate(stations)}
    out = np.full((len(stations), int(length / BIN)), np.nan)
    for tr in stream:
        i = index.get(f"{tr.stats.network}.{tr.stats.station}")
        if i is None or tr.stats.npts < 5 * tr.stats.sampling_rate:
            continue
        tr = tr.copy().detrend("demean").taper(max_percentage=None, max_length=1.0)
        fs = tr.stats.sampling_rate
        tr.filter("bandpass", freqmin=1, freqmax=min(15, fs * 0.45), corners=2)
        b = ((tr.times() + tr.stats.starttime.timestamp - start) / BIN).astype(int)
        ok = (b >= 0) & (b < out.shape[1])
        peak = np.full(out.shape[1], -1.0)
        np.maximum.at(peak, b[ok], np.abs(tr.data[ok]) / stations[i].scale)
        got = peak >= 0
        out[i, got] = np.fmax(out[i, got], peak[got])
    return out


def load(stations, start: datetime, length: float, weights: str = picker.DEFAULT_WEIGHTS,
         threshold: float = 0.2, cache: bool = True) -> Window:
    path = CACHE / "windows" / weights / f"{start:%Y%m%dT%H%M%S}_{int(length)}.npz"
    t0 = start.replace(tzinfo=UTC).timestamp()
    if cache and path.exists():
        z = np.load(path)
        return Window(t0, length, Picks(z["t"], z["s"], z["p"], z["q"]), z["loud"])
    st = waveforms.load(stations, start, length, cache)
    p = picker.pick(st, stations, threshold, weights)
    w = Window(t0, length, p, loudness(st, stations, t0, length))
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, t=p.time, s=p.station, p=p.is_s, q=p.prob, loud=w.loudness.astype(np.float32))
    return w
