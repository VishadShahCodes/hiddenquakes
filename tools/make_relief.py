"""Draws the background map once: shaded relief of Hawaii's land and seafloor.

Uses the free Terrain Tiles on AWS (Mapzen; sources include USGS 3DEP and NOAA ETOPO1).
Making our own image means the page needs no map provider and no API key.

    python tools/make_relief.py      (needs pillow)
"""

import io
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ZOOM = 10
WEST, EAST, SOUTH, NORTH = -157.0, -153.9, 18.2, 20.9
OUT = Path(__file__).resolve().parent.parent / "web" / "relief.webp"


def tile(lat, lon):
    n = 2**ZOOM
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return int((lon + 180) / 360 * n), int(y)


def corner(x, y):
    n = 2**ZOOM
    return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n)))), x / n * 360 - 180


def elevation(xy):
    url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{ZOOM}/{xy[0]}/{xy[1]}.png"
    a = np.asarray(Image.open(io.BytesIO(urllib.request.urlopen(url, timeout=30).read())).convert("RGB"), float)
    return a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768


def shade(z, metres_per_px, azimuth=315, altitude=42, exaggerate=1.6):
    gy, gx = np.gradient(z * exaggerate, metres_per_px)
    slope, aspect = np.arctan(np.hypot(gx, gy)), np.arctan2(-gx, gy)
    alt, az = np.radians(altitude), np.radians(azimuth)
    return np.clip(np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect), 0, 1)


def ramp(value, stops):
    at, colors = zip(*stops, strict=True)
    colors = np.array(colors, float)
    return np.stack([np.interp(value, at, colors[:, c]) for c in range(3)], axis=-1)


def main():
    (x0, y0), (x1, y1) = tile(NORTH, WEST), tile(SOUTH, EAST)
    tiles = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
    with ThreadPoolExecutor(8) as ex:
        parts = list(ex.map(elevation, tiles))
    w = x1 - x0 + 1
    z = np.vstack([np.hstack(parts[i : i + w]) for i in range(0, len(parts), w)])
    light = shade(z, 156543 * math.cos(math.radians(19.5)) / 2**ZOOM)[..., None]
    land = ramp(z, [(0, (62, 78, 76)), (1200, (84, 92, 86)), (2800, (112, 108, 100)), (4200, (150, 145, 138))])
    sea = ramp(z, [(-5500, (8, 20, 28)), (-2500, (12, 32, 43)), (-300, (20, 50, 63)), (0, (28, 63, 76))])
    rgb = np.where(z[..., None] > 0, land * (0.35 + 0.95 * light), sea * (0.7 + 0.45 * light))
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(OUT, quality=82, method=6)
    north, west = corner(x0, y0)
    south, east = corner(x1 + 1, y1 + 1)
    print(f"{OUT.name}: {z.shape[1]}x{z.shape[0]}, {OUT.stat().st_size / 1e3:.0f} KB")
    print(f"bounds for app.js: [[{south:.6f}, {west:.6f}], [{north:.6f}, {east:.6f}]]")


if __name__ == "__main__":
    main()
