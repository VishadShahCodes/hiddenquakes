"""Estimates magnitude from how loud a quake was at each station.

    magnitude = log10(peak ground speed) + a*log10(R) + b*R + c + station term

R is the distance to the source. The unknowns are fitted to quakes with official
magnitudes. The slope on loudness is fixed at 1, the physical expectation for small
quakes, because the official list has almost none below magnitude 1 to learn it from.
"""

import numpy as np

from .window import BIN, Window


def observe(ev, w: Window, assoc, picked: np.ndarray) -> list[tuple[int, float, float]]:
    """(station, log10 peak speed, distance) for each station that heard the event clearly."""
    d = np.hypot(assoc.sx - ev.x, assoc.sy - ev.y)
    out = []
    for s in picked:
        tp = float(assoc.tt.time(d[s], ev.depth, False)) + ev.time - w.start
        ts = float(assoc.tt.time(d[s], ev.depth, True)) + ev.time - w.start
        a, b = int((tp - 0.5) / BIN), int((ts + 4) / BIN)
        noise = w.loudness[s, max(a - 20, 0): max(a - 2, 0)]
        signal = w.loudness[s, max(a, 0): b]
        if np.isfinite(noise).sum() < 5 or np.isfinite(signal).sum() < 4:
            continue
        peak, floor = np.nanmax(signal), np.nanmedian(noise)
        if peak > 1.8 * floor and peak > 0:
            out.append((int(s), float(np.log10(peak)), float(np.hypot(d[s], ev.depth + 1))))
    return out


class MagnitudeModel:
    def __init__(self, a: float, b: float, c: float, station: np.ndarray):
        self.a, self.b, self.c, self.station = a, b, c, station

    @classmethod
    def fit(cls, observations: list[list], mags: list[float], n_stations: int, ridge: float = 3.0):
        rows, y = [], []
        for obs, m in zip(observations, mags, strict=True):
            for s, amp, r in obs:
                row = np.zeros(3 + n_stations)
                row[:3] = np.log10(r), r / 100, 1
                row[3 + s] = 1
                rows.append(row)
                y.append(m - amp)
        X, y = np.array(rows), np.array(y)
        reg = np.diag([1e-3, 1e-3, 1e-6] + [ridge] * n_stations)
        w = np.ones(len(y))
        for _ in range(8):  # down-weight stations that disagree strongly
            beta = np.linalg.solve(X.T @ (X * w[:, None]) + reg, X.T @ (w * y))
            w = 1 / np.maximum(1, np.abs(y - X @ beta) / 0.3)
        return cls(float(beta[0]), float(beta[1]), float(beta[2]), beta[3:])

    def predict(self, obs) -> float | None:
        if len(obs) < 2:
            return None
        return float(np.median(
            [amp + self.a * np.log10(r) + self.b * r / 100 + self.c + self.station[s] for s, amp, r in obs]
        ))
