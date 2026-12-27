"""Keeps the public map up to date.

    python -m hiddenquakes.live                 # everything not checked yet, up to 3 days back
    python -m hiddenquakes.live --backfill 24   # redo the last 24 hours, removing quakes no longer found

Each run writes web/data/live.json and one small recording file per quake. A quake keeps
the time we first published it, so anyone can see whether we had it before the USGS list.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta

import numpy as np

from . import catalog, picker, waveforms
from .calibrate import match
from .config import ROOT
from .detector import Detector
from .evaluate import RESULTS
from .window import Window, loudness

DATA = ROOT / "web" / "data"
DELAY = timedelta(minutes=10)  # give the sensors time to deliver
PAD = 90  # seconds of overlap, so a quake on the hour boundary is seen whole
KEEP_DAYS = 14
TRACES, RATE = 6, 25  # stations and samples per second in each recording file


def utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).isoformat(timespec="milliseconds")


def recording(ev, w: Window, det: Detector, stream) -> dict:
    """Short, small copies of the ground motion at the closest stations that heard it."""
    A = det.assoc
    st = w.picks.station[ev.picks]
    d = np.hypot(A.sx - ev.x, A.sy - ev.y)
    out = []
    for s in sorted(set(st.tolist()), key=lambda i: d[i])[:TRACES]:
        info = det.stations[s]
        sel = stream.select(network=info.net, station=info.sta, channel="??Z").copy()
        t0 = ev.time - 5
        # Filter a longer piece, then cut, so filter ringing stays outside the picture.
        sel = sel.slice(*(type(tr.stats.starttime)(t) for tr in sel[:1] for t in (t0 - 10, t0 + 50)))
        if not len(sel):
            continue
        tr = sel[0].detrend("demean").taper(0.05)
        tr.filter("bandpass", freqmin=1.5, freqmax=11, corners=2, zerophase=True)
        x = np.interp(t0 + np.arange(40 * RATE) / RATE, tr.times() + tr.stats.starttime.timestamp, tr.data)
        peak = np.abs(x).max()
        if not peak > 0:
            continue
        mine = ev.picks[st == s]
        out.append({
            "station": info.sta, "km": round(float(np.hypot(d[s], ev.depth)), 1),
            "wave": np.round(x / peak * 100).astype(int).tolist(),
            **{("s" if w.picks.is_s[i] else "p"): round(float(w.picks.time[i] - t0), 2) for i in mine},
        })
    return {"rate": RATE, "before": 5, "traces": out}


def process(job) -> tuple[list[dict], dict[str, dict], dict]:
    start, length, cache = job
    det = Detector.load()
    stream = waveforms.load(det.stations, start, length, cache=cache)
    t0 = start.replace(tzinfo=UTC).timestamp()
    w = Window(t0, length, picker.pick(stream, det.stations, 0.2, det.weights),
               loudness(stream, det.stations, t0, length))
    quakes, waves = [], {}
    for e in det.detect(w):
        if not t0 + 5 <= e.time <= t0 + length - 45:
            continue
        key = f"hq{int(e.time)}"
        quakes.append({
            "id": key, "time": utc(e.time), "lat": round(e.lat, 4), "lon": round(e.lon, 4),
            "depth": round(max(e.depth, 0), 1), "mag": None if e.mag is None else round(e.mag, 1),
            "stations": e.features["stations"], "arrivals": e.features["picks"], "misfit": round(e.rms, 2),
        })
        waves[key] = recording(e, w, det, stream)
    return quakes, waves, {"online": int((w.uptime() > 0.5).sum()), "arrivals": len(w.picks)}


class _Published:
    """Lets the matching code used in testing work on published quakes."""

    def __init__(self, q, proj):
        self.q, self.time = q, datetime.fromisoformat(q["time"]).timestamp()
        self.x, self.y = proj.to_xy(q["lat"], q["lon"])
        self.picks = range(q["arrivals"])


def merge(old: list[dict], new: list[dict], now: datetime, redone: list = ()) -> list[dict]:
    """Add new quakes, skip ones already published, and drop the oldest.

    Quakes published earlier in a `redone` period stay only if they were found again.
    """
    found = [datetime.fromisoformat(q["time"]).timestamp() for q in new]
    def keep(q):
        t = datetime.fromisoformat(q["time"]).timestamp()
        return not was_checked(t, redone) or any(abs(f - t) < 4 for f in found)
    old = [q for q in old if keep(q)]
    seen = sorted(datetime.fromisoformat(q["time"]).timestamp() for q in old)
    out = list(old)
    for q in new:
        t = datetime.fromisoformat(q["time"]).timestamp()
        i = np.searchsorted(seen, t)
        if any(abs(seen[j] - t) < 4 for j in (i - 1, i) if 0 <= j < len(seen)):
            continue
        out.append({**q, "first_seen": now.isoformat(timespec="seconds")})
        seen.insert(int(i), t)
    limit = (now - timedelta(days=KEEP_DAYS)).isoformat()
    return sorted((q for q in out if q["time"] >= limit), key=lambda q: q["time"])


def was_checked(time: float, covered: list) -> bool:
    """Whether a run has looked at this moment. The newest minutes and failed hours have not been."""
    starts = ((datetime.fromisoformat(start).timestamp(), length) for start, length in covered)
    return any(t0 + 5 <= time <= t0 + length - 45 for t0, length in starts)


def link_official(quakes: list[dict], det: Detector, now: datetime, covered: list) -> list[dict]:
    """Mark which quakes are on the USGS list; return listed quakes we looked for but do not have."""
    if not quakes:
        return []
    pub = [_Published(q, det.assoc.proj) for q in quakes]
    for q in quakes:
        q["official"] = None
    first = datetime.fromisoformat(quakes[0]["time"]).replace(tzinfo=None)
    missed = []
    for o in sorted(catalog.load(first, now.replace(tzinfo=None)), key=lambda o: -o.mag):
        m = match([p for p in pub if p.q["official"] is None], o, det.assoc)
        if m:
            m.q["official"] = {"id": o.id, "mag": o.mag}
        elif was_checked(o.time, covered):
            missed.append({"id": o.id, "time": utc(o.time), "lat": o.lat, "lon": o.lon,
                           "depth": o.depth, "mag": o.mag})
    return missed


def to_check(covered: list, end: datetime, most: int = 72) -> list[tuple[datetime, int]]:
    """Pieces of time not processed yet, as (start, seconds): late runs and failed hours leave no gap."""
    stop = end.replace(tzinfo=UTC).timestamp()
    done = sorted((datetime.fromisoformat(start).timestamp(), length) for start, length in covered)
    at = max(done[0][0] if done else stop - 3600, stop - most * 3600)
    pieces = []
    for start, length in [*done, (stop, 0)]:
        for k in range(int(np.ceil(max(start - at, 0) / 3600))):
            last = min(at + 3600 * (k + 1), start)
            last = min(last + PAD, stop) if start < stop else last
            first = min(at + 3600 * k, last - 3600) - PAD  # at least an hour, as in testing
            pieces.append((datetime.fromtimestamp(first, UTC).replace(tzinfo=None), round(last - first)))
        at = max(at, start + length)
    return pieces


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backfill", type=int, metavar="HOURS")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    now = datetime.now(UTC)
    end = (now - DELAY).replace(tzinfo=None, microsecond=0)
    path = DATA / "live.json"
    state = json.loads(path.read_text()) if path.exists() else {"quakes": [], "covered": []}
    many = bool(args.backfill)
    if many:
        end = end.replace(minute=0, second=0)  # whole hours, so a rerun can reuse downloads
        jobs = [(end - timedelta(hours=h + 1, seconds=PAD), 3600 + PAD, True) for h in range(args.backfill)][::-1]
    else:
        jobs = [(*piece, False) for piece in to_check(state["covered"], end)]
    det, new, status, redone = Detector.load(), [], {}, []
    (DATA / "waves").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as ex:
        for (start, length, _), f in [(j, ex.submit(process, j)) for j in jobs]:
            try:
                quakes, waves, status = f.result()
            except Exception as e:  # one bad hour should not take the map down
                print("skipped", start, repr(e)[:120])
                continue
            new += quakes
            state["covered"].append([utc(start.replace(tzinfo=UTC).timestamp()), length])
            if many:
                redone.append(state["covered"][-1])
            for key, rec in waves.items():
                (DATA / "waves" / f"{key}.json").write_text(json.dumps(rec, separators=(",", ":")))
            print(f"{start} {len(quakes)} quakes, {status['online']} stations online", flush=True)

    quakes = merge(state["quakes"], new, now, redone)
    missed = link_official(quakes, det, now, state["covered"])
    keep = {q["id"] for q in quakes}
    for f in (DATA / "waves").glob("hq*.json"):
        if f.stem not in keep:
            f.unlink()
    for name in ("evaluation.json", "crosscheck.json"):  # test results shown at the bottom of the page
        if (RESULTS / name).exists():
            (DATA / name).write_text((RESULTS / name).read_text())
    path.write_text(json.dumps({
        "updated": now.isoformat(timespec="seconds"),
        "covered": [c for c in state["covered"] if c[0] >= utc((now - timedelta(days=KEEP_DAYS)).timestamp())],
        "status": status or state.get("status"),
        "stations": [{"id": s.sta, "lat": s.lat, "lon": s.lon} for s in det.stations],
        "missed": missed, "quakes": quakes,
    }, separators=(",", ":")))
    listed = sum(q["official"] is not None for q in quakes)
    print(f"{len(quakes)} quakes on the map, {listed} of them also on the USGS list; {len(missed)} listed but missed")


if __name__ == "__main__":
    main()
