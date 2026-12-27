"""Scores the frozen detector on hours it has never seen.

    python -m hiddenquakes.evaluate

Three questions:
  1. Of the quakes on the official USGS list, how many does it find?
  2. How many more does it find?
  3. How many of its finds are probably coincidences? (measured with scrambled data)
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np

from . import catalog, dataset, window
from .associate import scramble
from .calibrate import match
from .config import ROOT
from .detector import Detector

COPIES = 10
RESULTS = ROOT / "results"


def one_hour(job):
    start, seed = job
    det = Detector.load()
    w = window.load(det.stations, datetime.fromisoformat(start), dataset.HOUR, det.weights)
    rng = np.random.default_rng(seed)
    fake = [
        e.score for _ in range(COPIES)
        for e in det.candidates(w, scramble(w.picks, w.start, w.length, rng))
    ]
    events = det.candidates(w)
    return start, events, fake, float((w.uptime() > 0.5).sum()), len(w.picks)


def interval(values, stat, n=2000, seed=0):
    """95% range from resampling whole hours, since quakes within an hour are related."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    return np.percentile([stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n)], [2.5, 97.5])


def ratio(rows):
    return rows[:, 0].sum() / max(rows[:, 1].sum(), 1e-9)


def main(which: str = "test_hours") -> dict:
    plan, det = dataset.load_plan(), Detector.load()
    a, b = (datetime.fromisoformat(t) for t in plan["test_period"])
    official = catalog.load(a, b)
    with ProcessPoolExecutor(6) as ex:
        hours = list(ex.map(one_hour, [(t, 100 + i) for i, t in enumerate(plan[which])]))

    cut, rows, listed, found, dist, dm = det.quality.threshold, [], 0, 0, [], []
    per_hour, all_events, missed = [], [], []
    for start, events, fake, _, _ in hours:
        t0 = datetime.fromisoformat(start + "+00:00").timestamp()
        kept = [e for e in events if e.score >= cut]
        here = [q for q in official if t0 + 5 <= q.time <= t0 + 3600 - 45]
        hits = {}
        for q in sorted(here, key=lambda q: -q.mag):  # each detection can explain one official quake
            ev = match([e for e in kept if id(e) not in hits], q, det.assoc)
            if ev is None:
                missed.append((q.mag, q.depth, q.place))
                continue
            hits[id(ev)] = q
            x, y = det.assoc.proj.to_xy(q.lat, q.lon)
            dist.append(np.hypot(ev.x - x, ev.y - y))
            if ev.mag is not None:
                dm.append(ev.mag - q.mag)
        listed, found = listed + len(here), found + len(hits)
        n_fake = sum(s >= cut for s in fake) / COPIES
        per_hour.append((n_fake, len(kept), len(here), len(hits)))
        for e in kept:
            q = hits.get(id(e))
            all_events.append({
                "time": round(e.time, 2), "lat": round(e.lat, 4), "lon": round(e.lon, 4),
                "depth": round(e.depth, 1), "mag": None if e.mag is None else round(e.mag, 2),
                "score": round(e.score, 4), "official": q.id if q else None,
                "official_mag": q.mag if q else None, **{k: e.features[k] for k in ("picks", "stations")},
            })
    rows = np.array(per_hour)
    n, fp = rows[:, 1].sum(), rows[:, 0].sum()
    lo, hi = interval(rows[:, :2], ratio)
    out = {
        "set": which, "test_period": plan["test_period"], "hours": len(hours),
        "official_quakes": listed, "official_found": found,
        "detections": int(n), "not_on_official_list": int(n - found),
        "expected_false_alarms": round(float(fp), 1),
        "false_alarm_rate": round(float(fp / n), 4), "false_alarm_rate_95": [round(float(lo), 4), round(float(hi), 4)],
        "median_distance_km": round(float(np.median(dist)), 1) if dist else None,
        "magnitude_error": round(float(np.mean(np.abs(dm))), 2) if dm else None,
        "median_magnitude_new": round(float(np.median(
            [e["mag"] for e in all_events if not e["official"] and e["mag"] is not None])), 2),
        "events_within_10s_of_another": int((np.diff(sorted(e["time"] for e in all_events)) < 10).sum()),
        "missed_official": missed,
        "stations_online": [h[3] for h in hours],
        "detections_per_hour": rows[:, 1].astype(int).tolist(),
    }
    RESULTS.mkdir(exist_ok=True)
    tag = "" if which == "test_hours" else "development_"
    (RESULTS / f"{tag}evaluation.json").write_text(json.dumps(out, indent=1))
    (RESULTS / f"{tag}test_events.json").write_text(json.dumps(all_events, indent=0))
    for k, v in out.items():
        print(f"{k:24} {v}")
    return out


if __name__ == "__main__":
    main(*sys.argv[1:])
