"""Turns separate wave arrivals into located earthquakes.

One arrival on one sensor could be a truck, a wave or the wind. An earthquake is a set of
arrivals whose times all fit one place, depth and moment.

1. Scan   Cover the island with a grid of possible sources. Every arrival votes for the
          origin time it would imply at each grid point. Real quakes make votes pile up.
2. Locate Take the biggest pile and adjust position, depth and time to fit the arrivals.
3. Peel   Remove those arrivals and repeat, so overlapping quakes can both be found.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from .config import REGION, Region
from .geo import Projection
from .picker import Picks
from .traveltime import TravelTimes, default

DEPTHS = (1.0, 4.0, 8.0, 12.0, 18.0, 26.0, 34.0, 42.0)


@dataclass(frozen=True)
class Settings:
    grid_km: float = 4.0
    bin_s: float = 0.5
    max_dist_km: float = 90.0  # small quakes are not heard farther away than this
    min_votes: int = 5
    min_picks: int = 5
    min_stations: int = 4
    gather_s: float = 2.0
    max_residual_s: float = 0.7
    max_rms_s: float = 0.45
    max_depth_km: float = 55.0
    echo_s: float = 10.0  # how long after its S wave a quake may still cause picks
    min_picks_in_shaking: int = 14
    sea_km: tuple[int, int, int] = (10, 160, 10)  # how far outside the map to look, and the step
    sea_advantage: float = 1.2  # how much better a source out there must explain the arrivals
    sea_min_votes: int = 12


@dataclass
class Event:
    time: float
    x: float
    y: float
    depth: float
    lat: float
    lon: float
    rms: float
    picks: np.ndarray  # indices into the Picks that were passed in
    features: dict = field(default_factory=dict)
    mag: float | None = None
    score: float | None = None  # 0-1, how earthquake-like it is


class Associator:
    def __init__(self, stations, region: Region = REGION, tt: TravelTimes | None = None,
                 settings: Settings = Settings(), corrections: np.ndarray | None = None):
        self.stations, self.cfg, self.tt = stations, settings, tt or default()
        self.proj = Projection(region)
        self.sx, self.sy = self.proj.to_xy([s.lat for s in stations], [s.lon for s in stations])
        # Average delay of each station (P column, S column), learned from known quakes.
        self.corr = np.zeros((len(stations), 2)) if corrections is None else corrections
        x0, y0 = self.proj.to_xy(region.lat[0], region.lon[0])
        x1, y1 = self.proj.to_xy(region.lat[1], region.lon[1])
        self.bounds = (float(x0), float(x1), float(y0), float(y1))
        g = np.meshgrid(np.arange(x0, x1, settings.grid_km), np.arange(y0, y1, settings.grid_km), DEPTHS)
        self.nodes = np.column_stack([a.ravel() for a in g])
        d = np.hypot(self.nodes[:, :1] - self.sx, self.nodes[:, 1:2] - self.sy)
        # Skip open-ocean grid points that no four stations could hear.
        keep = np.sort(d, axis=1)[:, 3] < 45
        self.nodes, d = self.nodes[keep], d[keep]
        self.near = d <= settings.max_dist_km
        p = self.tt.p(d, self.nodes[:, 2:3])
        self.node_tt = np.stack([p, p * self.tt.vp_vs]).astype(np.float32)  # [phase, node, station]
        self.sea_tt = self._sea_grid()

    # ------------------------------------------------------------------- scan

    def _vote(self, votes, picks: Picks, idx, t0, sign: int) -> None:
        nb = votes.shape[1]
        for i in idx:
            s, ph = picks.station[i], int(picks.is_s[i])
            ok = np.flatnonzero(self.near[:, s])
            when = picks.time[i] - self.corr[s, ph] - t0 - self.node_tt[ph, ok, s]
            b = (when / self.cfg.bin_s).astype(int)
            for k in (-1, 0, 1):
                inside = (b + k >= 0) & (b + k < nb)
                votes[ok[inside], b[inside] + k] += sign

    def run(self, picks: Picks) -> list[Event]:
        if len(picks) < self.cfg.min_picks:
            return []
        t0 = picks.time.min() - 45
        nb = int((picks.time.max() - t0) / self.cfg.bin_s) + 2
        votes = np.zeros((len(self.nodes), nb), np.int16)
        self._vote(votes, picks, range(len(picks)), t0, +1)
        peak = votes.max(axis=0)  # best grid point for each moment
        free = np.ones(len(picks), bool)
        events = []
        while True:
            b = int(np.argmax(peak))
            if peak[b] < self.cfg.min_votes:
                break
            node = int(np.argmax(votes[:, b]))
            ev = self._locate(picks, free, self.nodes[node], t0 + (b + 0.5) * self.cfg.bin_s)
            if ev is None:
                # Not a consistent source: silence this grid neighbourhood and moment.
                close = np.abs(self.nodes - self.nodes[node]).max(axis=1) <= 2.5 * self.cfg.grid_km
                votes[close, max(b - 1, 0): b + 2] = 0
                touched = slice(max(b - 1, 0), b + 2)
            else:
                events.append(ev)
                free[ev.picks] = False
                self._vote(votes, picks, ev.picks, t0, -1)
                np.maximum(votes, 0, out=votes)
                touched = slice(max(b - 120, 0), b + 121)
            peak[touched] = votes[:, touched].max(axis=0)
        events = self._drop_quakes_at_sea(self._drop_echoes(events, picks), picks)
        return sorted(events, key=lambda e: e.time)

    # ----------------------------------------------------------------- locate

    def predict(self, x, y, z, station, is_s):
        d = np.hypot(self.sx[station] - x, self.sy[station] - y)
        return self.tt.time(d, z, is_s) + self.corr[station, is_s.astype(int)]

    def fit(self, times, station, is_s, start, t0, depths=()):
        """Best x, y, depth and origin time for a set of arrivals.

        Depth can get stuck on the wrong side of a rock layer, so pass several starting
        `depths` to try each one and keep the best fit.
        """
        w = np.where(is_s, 0.7, 1.0)
        x0, x1, y0, y1 = self.bounds

        def misfit(m):
            r = (times - t0 - m[3] - self.predict(m[0], m[1], m[2], station, is_s)) * w
            return np.append(r, 0.002 * (m[2] - start[2]))  # weak pull when depth is unconstrained

        first = [np.clip(start[0], x0, x1), np.clip(start[1], y0, y1), np.clip(start[2], 0.1, 50), 0.0]
        fits = [self._minimise(misfit, [*first[:2], z, first[3]]) for z in (depths or (first[2],))]
        return min(fits, key=lambda f: f.cost).x

    def _minimise(self, misfit, first):
        x0, x1, y0, y1 = self.bounds
        return least_squares(
            misfit, first, loss="soft_l1", f_scale=0.25, x_scale=[5, 5, 5, 1], max_nfev=40,
            bounds=([x0 - 15, y0 - 15, 0, -15], [x1 + 15, y1 + 15, self.cfg.max_depth_km, 15]),
        )

    def _locate(self, picks: Picks, free, node, t0) -> Event | None:
        c, pos, origin = self.cfg, node.astype(float), t0
        limit = c.gather_s
        chosen = np.array([], int)
        for step in range(4):
            lo = np.searchsorted(picks.time, origin - 5)
            hi = np.searchsorted(picks.time, origin + 60)
            idx = np.arange(lo, hi)[free[lo:hi]]
            d = np.hypot(self.sx[picks.station[idx]] - pos[0], self.sy[picks.station[idx]] - pos[1])
            idx = idx[d <= c.max_dist_km]
            r = picks.time[idx] - origin - self.predict(*pos, picks.station[idx], picks.is_s[idx])
            good = np.abs(r) < limit
            best: dict = {}  # one P and one S per station: the closest to prediction
            for i, res in zip(idx[good], np.abs(r[good]), strict=True):
                key = (picks.station[i], picks.is_s[i])
                if key not in best or res < best[key][0]:
                    best[key] = (res, i)
            chosen = np.array(sorted(i for _, i in best.values()), int)
            if len(chosen) < c.min_picks or len(set(picks.station[chosen])) < c.min_stations:
                return None
            if step == 3:
                break
            m = self.fit(picks.time[chosen], picks.station[chosen], picks.is_s[chosen], pos, origin,
                         depths=(3.0, 12.0, 32.0) if step == 2 else ())
            pos, origin, limit = m[:3], origin + m[3], max(c.max_residual_s, limit * 0.55)
        res = picks.time[chosen] - origin - self.predict(*pos, picks.station[chosen], picks.is_s[chosen])
        rms = float(np.sqrt(np.mean(res**2)))
        if rms > c.max_rms_s or (~picks.is_s[chosen]).sum() < 3:
            return None
        lat, lon = self.proj.to_latlon(pos[0], pos[1])
        ev = Event(float(origin), *map(float, pos), float(lat), float(lon), rms, chosen)
        ev.features = self._features(ev, picks)
        return ev

    def _drop_echoes(self, events: list[Event], picks: Picks) -> list[Event]:
        """Remove small "quakes" assembled from the echoes of a bigger one.

        A strong quake keeps the ground shaking after its S wave, and the picker marks some
        of those wiggles as new arrivals. A companion whose arrivals mostly fall inside that
        shaking is kept only if it has plenty of support of its own.
        """
        kept: list[Event] = []
        for ev in sorted(events, key=lambda e: -len(e.picks)):
            t, s = picks.time[ev.picks], picks.station[ev.picks]
            shaking = np.zeros(len(t), bool)
            for big in kept:
                if abs(big.time - ev.time) > 60 or len(big.picks) < 1.5 * len(ev.picks):
                    continue
                p, q = (big.time + self.predict(big.x, big.y, big.depth, s, np.full(len(s), k)) for k in (False, True))
                shaking |= (t >= p - 1.5) & (t <= q + self.cfg.echo_s)
            if shaking.mean() <= 0.5 or len(ev.picks) >= self.cfg.min_picks_in_shaking:
                kept.append(ev)
        return kept

    def _sea_grid(self) -> np.ndarray:
        """Travel times from a coarse ring of points outside the map."""
        lo, hi, step = self.cfg.sea_km
        x0, x1, y0, y1 = self.bounds
        g = np.meshgrid(np.arange(x0 - hi, x1 + hi, step), np.arange(y0 - hi, y1 + hi, step), (10.0, 35.0))
        n = np.column_stack([a.ravel() for a in g])
        out = np.hypot(np.maximum(0, np.maximum(x0 - n[:, 0], n[:, 0] - x1)),
                       np.maximum(0, np.maximum(y0 - n[:, 1], n[:, 1] - y1)))
        n = n[out >= lo]
        p = self.tt.p(np.hypot(n[:, :1] - self.sx, n[:, 1:2] - self.sy), n[:, 2:3])
        return np.stack([p, p * self.tt.vp_vs]).astype(np.float32)

    def _best_source(self, table, picks: Picks, idx) -> tuple[int, np.ndarray]:
        """The most arrivals one source in `table` can explain, and which of `idx` they are."""
        st, ph = picks.station[idx], picks.is_s[idx].astype(int)
        origin = picks.time[idx] - self.corr[st, ph] - table[ph, :, st].T  # [node, arrival]
        b = (origin - origin.min()).astype(int)
        rows, votes = np.arange(len(b)), np.zeros((len(b), b.max() + 2), np.int16)
        for key in np.unique(st * 2 + ph):  # one vote per station and wave type
            seen = np.zeros(votes.shape, bool)
            for j in np.flatnonzero(st * 2 + ph == key):
                seen[rows, b[:, j]] = seen[rows, b[:, j] + 1] = True
            votes += seen
        node, when = np.unravel_index(votes.argmax(), votes.shape)
        return int(votes[node, when]), np.isin(b[node], (when - 1, when))

    def _drop_quakes_at_sea(self, events: list[Event], picks: Picks) -> list[Event]:
        """Remove "quakes" made of the waves of a strong one outside the map.

        Such a quake reaches every station but fits no place on the grid, so its arrivals
        get split into several wrong locations. A source out there explains them all at once.
        """
        kept = []
        for ev in events:
            t = picks.time[ev.picks]
            idx = np.flatnonzero((picks.time > t.min() - 10) & (picks.time < t.max() + 20))
            if len(idx) >= self.cfg.sea_min_votes:
                sea, explained = self._best_source(self.sea_tt, picks, idx)
                if sea >= self.cfg.sea_min_votes and explained[np.isin(idx, ev.picks)].mean() >= 0.5:
                    here, _ = self._best_source(self.node_tt, picks, idx)
                    if sea >= self.cfg.sea_advantage * here:
                        continue
            kept.append(ev)
        return kept

    # --------------------------------------------------------------- evidence

    def _features(self, ev: Event, picks: Picks) -> dict:
        """What separates a real quake from arrivals that lined up by chance."""
        st, is_s = picks.station[ev.picks], picks.is_s[ev.picks]
        heard = np.unique(st)
        d = np.hypot(self.sx - ev.x, self.sy - ev.y)
        # A real quake is heard by most stations closer than the farthest one that heard it.
        reach = np.sort(d[heard])[max(int(len(heard) * 0.8) - 1, 0)]
        inside = np.flatnonzero(d <= reach + 0.1)
        az = np.sort(np.degrees(np.arctan2(self.sy[heard] - ev.y, self.sx[heard] - ev.x)) % 360)
        both = len(set(st[is_s]) & set(st[~is_s]))
        return {
            "picks": len(ev.picks),
            "stations": len(heard),
            "pairs": both,  # stations with both a P and an S wave
            "hit_rate": float(np.isin(inside, heard).mean()),
            "rms": ev.rms,
            "mean_prob": float(picks.prob[ev.picks].mean()),
            "gap": float(np.max(np.diff(np.append(az, az[0] + 360)))),
            "nearest_km": float(d[heard].min()),
        }


def scramble(picks: Picks, start: float, length: float, rng: np.random.Generator) -> Picks:
    """Break every real earthquake but keep each sensor's own behaviour.

    Each station's arrivals all move by one random amount, wrapping around the window.
    Noise rates and P-S pairs survive, but agreement between stations is destroyed. Any
    "earthquake" found afterwards is a coincidence, which is what we want to count.
    """
    shift = rng.uniform(30, length - 30, picks.station.max() + 1 if len(picks) else 0)
    t = start + (picks.time - start + shift[picks.station]) % length
    order = np.argsort(t)
    return Picks(t[order], picks.station[order], picks.is_s[order], picks.prob[order])
