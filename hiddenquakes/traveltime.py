"""How long a seismic wave takes to reach a station.

Solves the eikonal equation once, by fast sweeping, for a source at the surface. Travel
time is the same in both directions, so that one table gives the time from any depth and
distance up to any station.
"""

from functools import lru_cache

import numpy as np

from .config import REGION, Region


def solve(speed: np.ndarray, h: float, near: int = 4, sweeps: int = 3) -> np.ndarray:
    """First-arrival times on a (distance, depth) grid from a source at cell (0, 0)."""
    nr, nz = speed.shape
    big = 1e9
    t = np.full((nr, nz), big)
    slow = h / speed
    fixed = np.zeros((nr, nz), bool)
    for i in range(min(near, nr)):  # straight rays right beside the source
        for j in range(min(near, nz)):
            n = 20
            path = np.linspace(0, j, n)
            t[i, j] = np.hypot(i, j) * h * np.mean(1 / np.interp(path, np.arange(nz), speed[0]))
            fixed[i, j] = True
    T, S, F = t.tolist(), slow.tolist(), fixed.tolist()
    for _ in range(sweeps):
        for ri in (range(nr), range(nr - 1, -1, -1)):
            for rj in (range(nz), range(nz - 1, -1, -1)):
                for i in ri:
                    row, srow, frow = T[i], S[i], F[i]
                    up = T[i - 1] if i else None
                    dn = T[i + 1] if i < nr - 1 else None
                    for j in rj:
                        if frow[j]:
                            continue
                        a = min(up[j] if up else big, dn[j] if dn else big)
                        b = min(row[j - 1] if j else big, row[j + 1] if j < nz - 1 else big)
                        s = srow[j]
                        d = a - b
                        if d >= s:
                            v = b + s
                        elif -d >= s:
                            v = a + s
                        else:
                            v = (a + b + (2 * s * s - d * d) ** 0.5) / 2
                        if v < row[j]:
                            row[j] = v
    return np.array(T)


class TravelTimes:
    def __init__(self, region: Region = REGION, h: float = 0.5, max_dist: float = 400, max_depth: float = 60):
        depth, vp = np.array(region.velocity).T
        z = np.arange(0, max_depth + h, h)
        nr = int(max_dist / h) + 1
        self.h, self.vp_vs = h, region.vp_vs
        self.table = solve(np.tile(np.interp(z, depth, vp), (nr, 1)), h)

    def p(self, dist, depth):
        """P-wave travel time in seconds; arrays broadcast."""
        r = np.clip(np.asarray(dist, float) / self.h, 0, self.table.shape[0] - 1.001)
        z = np.clip(np.asarray(depth, float) / self.h, 0, self.table.shape[1] - 1.001)
        i, j = r.astype(int), z.astype(int)
        fr, fz, t = r - i, z - j, self.table
        return (
            t[i, j] * (1 - fr) * (1 - fz)
            + t[i + 1, j] * fr * (1 - fz)
            + t[i, j + 1] * (1 - fr) * fz
            + t[i + 1, j + 1] * fr * fz
        )

    def time(self, dist, depth, is_s):
        return self.p(dist, depth) * np.where(is_s, self.vp_vs, 1.0)


@lru_cache(maxsize=2)
def default() -> TravelTimes:
    return TravelTimes()
