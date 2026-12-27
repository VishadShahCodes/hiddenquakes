"""Latitude/longitude to flat kilometres. Accurate enough across one island."""

import numpy as np

KM_PER_DEG = 111.19


class Projection:
    def __init__(self, region):
        self.lat0 = sum(region.lat) / 2
        self.lon0 = sum(region.lon) / 2
        self.kx = KM_PER_DEG * np.cos(np.radians(self.lat0))

    def to_xy(self, lat, lon):
        return (np.asarray(lon) - self.lon0) * self.kx, (np.asarray(lat) - self.lat0) * KM_PER_DEG

    def to_latlon(self, x, y):
        return self.lat0 + np.asarray(y) / KM_PER_DEG, self.lon0 + np.asarray(x) / self.kx
