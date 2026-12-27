"""Independent check: do sensors the detector never used feel the new quakes too?

    python -m hiddenquakes.crosscheck

For each detection we predict when its waves should reach nearby unused stations, then look
there for an arrival within one second of the prediction. The same question is asked at a
moment before the quake to see how often noise alone would say yes.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import numpy as np

from . import picker, stations, waveforms
from .associate import Associator
from .config import REGION, STATION_URL
from .detector import Detector
from .evaluate import RESULTS, interval, ratio
from .net import fetch

NEAR_KM, TOLERANCE_S, BEFORE, LENGTH = 25.0, 1.0, 40, 70


def unused_stations(used, start: str):
    text = fetch(
        f"{STATION_URL}?level=channel&format=text&channel=HH?,BH?,EH?&network={REGION.networks}"
        f"&starttime={start}&minlatitude={REGION.lat[0]}&maxlatitude={REGION.lat[1]}"
        f"&minlongitude={REGION.lon[0]}&maxlongitude={REGION.lon[1]}"
    ).decode()
    taken = {s.id for s in used}
    return [s for s in stations.parse(text) if s.id not in taken]


def main(tag: str = "") -> None:
    det, events = Detector.load(), json.loads((RESULTS / f"{tag}test_events.json").read_text())
    spare = unused_stations(det.stations, "2026-11-26T00:00:00")
    A = Associator(spare)
    near = [np.hypot(A.sx - x, A.sy - y) for x, y in
            (A.proj.to_xy(e["lat"], e["lon"]) for e in events)]
    todo = [i for i, d in enumerate(near) if (d <= NEAR_KM).sum() >= 2]

    def get(i):
        pick = [spare[k] for k in np.flatnonzero(near[i] <= NEAR_KM)]
        t0 = datetime.fromtimestamp(int(events[i]["time"]) - BEFORE, UTC).replace(tzinfo=None)
        try:
            return waveforms.read(waveforms.download(pick, t0, LENGTH, cache=False))
        except Exception:
            return None

    rows = {True: [], False: []}  # official or not -> (hits, asked, control hits)
    confirmed = {True: 0, False: 0}
    with ThreadPoolExecutor(6) as ex:
        for i, st in zip(todo, ex.map(get, todo), strict=True):
            if not st:
                continue
            e = events[i]
            live = {f"{t.stats.network}.{t.stats.station}" for t in st}
            p = picker.pick(st, spare, 0.2, det.weights)
            hit = control = asked = 0
            for k in np.flatnonzero(near[i] <= NEAR_KM):
                if spare[k].id not in live:
                    continue
                asked += 1
                mine = p.take(p.station == k)
                due = np.array([e["time"] + float(A.tt.time(near[i][k], e["depth"], s)) for s in (False, True)])
                gap = np.abs(mine.time[:, None] - due[None, :]) if len(mine) else np.ones((1, 2)) * 99
                gap0 = np.abs(mine.time[:, None] - (due - 20)[None, :]) if len(mine) else gap
                hit += gap.min() <= TOLERANCE_S
                control += gap0.min() <= TOLERANCE_S
            if asked >= 2:
                official = e["official"] is not None
                rows[official].append((hit, asked, control))
                confirmed[official] += int(hit >= 2)
    out = {"unused_stations": len(spare)}
    for official, name in ((True, "on_official_list"), (False, "not_on_list")):
        r = np.array(rows[official], float).reshape(-1, 3)
        if len(r):
            lo, hi = interval(r[:, :2], ratio)
            out[name] = {
                "quakes_checked": len(r), "station_checks": int(r[:, 1].sum()),
                "heard": round(float(ratio(r)), 3), "heard_95": [round(float(lo), 3), round(float(hi), 3)],
                "heard_before_quake_control": round(float(r[:, 2].sum() / r[:, 1].sum()), 3),
                "confirmed_by_2_or_more": confirmed[official],
            }
    (RESULTS / f"{tag}crosscheck.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
