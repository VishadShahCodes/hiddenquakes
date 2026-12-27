"""Learns everything the detector needs from older data, then freezes it.

    python -m hiddenquakes.calibrate

Uses about 120 officially listed quakes and 8 random hours, all older than the test period.
"""

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np

from . import catalog, dataset, stations, window
from .associate import scramble
from .detector import Detector
from .magnitude import MagnitudeModel, observe
from .quality import QualityModel, choose_threshold, false_alarm_rate

COPIES = 10  # scrambled versions of each hour
TARGET_FALSE_ALARMS = 0.05
WORKERS = 6


def match(events, quake, assoc, seconds: float = 4.0, km: float = 30.0):
    """The detected event that corresponds to an official quake, if there is one."""
    x, y = assoc.proj.to_xy(quake.lat, quake.lon)
    near = [e for e in events if abs(e.time - quake.time) <= seconds and np.hypot(e.x - x, e.y - y) <= km]
    return max(near, key=lambda e: len(e.picks), default=None)


def _search(job):
    sta, corr, chunk = job
    det = Detector(sta, corr)
    return [(q, w, match(det.assoc.run(w.picks), q, det.assoc)) for q, w in chunk]


def find_known(det: Detector, known, pool) -> list:
    """(official quake, window, detected event) for every known quake the detector finds."""
    jobs = [(det.stations, det.assoc.corr, known[i::WORKERS]) for i in range(WORKERS)]
    return [f for part in pool.map(_search, jobs) for f in part if f[2] is not None]


def _hour(job):
    """Candidates from one calibration hour, real and scrambled."""
    sta, corr, start, seed = job
    A, rng = Detector(sta, corr).assoc, np.random.default_rng(seed)
    w = window.load(sta, datetime.fromisoformat(start), dataset.HOUR)
    fakes = (scramble(w.picks, w.start, w.length, rng) for _ in range(COPIES))
    return [e.features for e in A.run(w.picks)], [e.features for f in fakes for e in A.run(f)]


def learn_corrections(det: Detector, pairs, rounds: int = 6) -> None:
    """Average early/late arrival at each station, from quakes the detector already found.

    Alternates between relocating the quakes and updating the station averages.
    """
    n, A = len(det.stations), det.assoc
    for _ in range(rounds):
        res: list[list[list[float]]] = [[[], []] for _ in range(n)]
        for _, w, ev in pairs:
            t, st, is_s = w.picks.time[ev.picks], w.picks.station[ev.picks], w.picks.is_s[ev.picks]
            x, y, z, dt = A.fit(t, st, is_s, (ev.x, ev.y, ev.depth), ev.time)
            ev.x, ev.y, ev.depth, ev.time = float(x), float(y), float(z), ev.time + float(dt)
            r = t - ev.time - A.predict(x, y, z, st, is_s)
            ev.rms = float(np.sqrt(np.mean(r**2)))
            for s, ph, v in zip(st, is_s, r, strict=True):
                res[s][int(ph)].append(v)
        A.corr = A.corr + np.array(
            [[np.median(v) * len(v) / (len(v) + 4) if v else 0.0 for v in row] for row in res]
        )


def main() -> None:
    with ProcessPoolExecutor(WORKERS) as pool:
        run(pool)


def run(pool) -> None:
    plan, sta = dataset.load_plan(), stations.load()
    a, b = (datetime.fromisoformat(t) for t in plan["calibration_period"])
    quakes = {q.id: q for q in catalog.load(a, b)}
    known = [
        (quakes[i], window.load(sta, datetime.fromisoformat(t), dataset.EVENT_LENGTH))
        for i, t in zip(plan["events"], plan["event_starts"], strict=True) if i in quakes
    ]
    det = Detector(sta)
    learn_corrections(det, find_known(det, known, pool))
    pairs = find_known(det, known, pool)  # search again, now with corrected timing
    rms = np.median([e.rms for *_, e in pairs])
    print(f"known quakes found: {len(pairs)} of {len(known)}, median timing misfit {rms:.2f} s")

    obs = [observe(e, w, det.assoc, np.unique(w.picks.station[e.picks])) for _, w, e in pairs]
    mags = [q.mag for q, *_ in pairs]
    # Honest error: predict each fifth of the quakes from the other four fifths.
    fold = np.arange(len(obs)) % 5
    errors = []
    for k in range(5):
        train = [i for i in range(len(obs)) if fold[i] != k]
        m = MagnitudeModel.fit([obs[i] for i in train], [mags[i] for i in train], len(sta))
        errors += [m.predict(obs[i]) - mags[i] for i in np.flatnonzero(fold == k) if len(obs[i]) >= 2]
    det.magnitude = MagnitudeModel.fit(obs, mags, len(sta))
    print(f"magnitude error on unseen quakes: {np.mean(np.abs(errors)):.2f} average, bias {np.mean(errors):+.2f}")

    real, fake = [], []
    jobs = [(sta, det.assoc.corr, t, 11 + i) for i, t in enumerate(plan["calibration_hours"])]
    for r, f in pool.map(_hour, jobs):
        real, fake = real + r, fake + f
    det.quality = QualityModel.fit(real + [e.features for *_, e in pairs], fake)
    rs, fs = ([det.quality.score(f) for f in group] for group in (real, fake))
    det.quality.threshold = choose_threshold(rs, fs, COPIES, TARGET_FALSE_ALARMS)
    hours = len(plan["calibration_hours"])
    kept = int(np.sum(np.array(rs) >= det.quality.threshold))
    rate = false_alarm_rate(rs, fs, COPIES, det.quality.threshold)
    print(f"{hours} calibration hours: {len(real)} candidates, {len(fake) / COPIES:.1f} expected by chance")
    print(f"cutoff {det.quality.threshold:.3f}: {kept} kept, expected false alarms {rate:.1%}")
    det.info = {
        "calibrated_on": plan["calibration_period"], "known_quakes": len(pairs), "hours": hours,
        "magnitude_error": round(float(np.mean(np.abs(errors))), 3),
        "target_false_alarm_rate": TARGET_FALSE_ALARMS,
    }
    det.save()


if __name__ == "__main__":
    main()
