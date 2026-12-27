"""Chooses and downloads the recordings used for calibration and testing.

Calibration data is strictly older than test data, so nothing tuned on the first can
have seen the second.

    python -m hiddenquakes.dataset
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta

import numpy as np

from . import catalog, stations, waveforms
from .config import ROOT

PLAN = ROOT / "data" / "plan.json"
HOUR = 3600
EVENT_BEFORE, EVENT_LENGTH = 15, 75  # seconds around each known quake


def make_plan(end: datetime, n_events=120, n_cal=8, n_test=24, seed=7) -> dict:
    """Random hours: 8 for calibration (31-75 days old), 24 for testing (2-30 days old)."""
    rng = np.random.default_rng(seed)
    test0, cal0 = end - timedelta(days=28), end - timedelta(days=75)
    cal1 = test0 - timedelta(days=1)
    quakes = catalog.load(cal0, cal1)
    pick = rng.choice(len(quakes), min(n_events, len(quakes)), replace=False)

    def hours(a, b, n):
        # one random hour from each equal slice, so the whole period is covered
        slots = np.linspace(0, int((b - a).total_seconds() // HOUR), n + 1).astype(int)
        return [
            (a + timedelta(hours=int(rng.integers(i, j)))).isoformat()
            for i, j in zip(slots, slots[1:], strict=False)
        ]

    return {
        "events": [quakes[i].id for i in sorted(pick)],
        "event_starts": [
            datetime.fromtimestamp(int(quakes[i].time) - EVENT_BEFORE, UTC).replace(tzinfo=None).isoformat()
            for i in sorted(pick)
        ],
        "calibration_period": [cal0.isoformat(), cal1.isoformat()],
        "calibration_hours": hours(cal0, cal1, n_cal),
        "test_period": [test0.isoformat(), end.isoformat()],
        "test_hours": hours(test0, end, n_test),
    }


def load_plan() -> dict:
    return json.loads(PLAN.read_text())


def all_hours(plan: dict) -> list[str]:
    return plan["calibration_hours"] + plan.get("development_hours", []) + plan["test_hours"]


def main(budget: float = 1e9) -> None:
    began = time.time()
    if not PLAN.exists():
        end = datetime.now(UTC).replace(tzinfo=None).replace(minute=0, second=0, microsecond=0) - timedelta(days=2)
        PLAN.parent.mkdir(exist_ok=True)
        PLAN.write_text(json.dumps(make_plan(end), indent=1))
    plan, sta = load_plan(), stations.load()
    jobs = [(datetime.fromisoformat(s), EVENT_LENGTH) for s in plan["event_starts"]]
    jobs += [(datetime.fromisoformat(s), HOUR) for s in all_hours(plan)]

    def one(job):
        return 0 if time.time() - began > budget else len(waveforms.download(sta, *job))

    size = failed = 0
    with ThreadPoolExecutor(4) as ex:  # four at a time keeps the public server happy
        futures = {ex.submit(one, j): j for j in jobs}
        for n, f in enumerate(as_completed(futures), 1):
            try:
                size += f.result()
            except Exception as e:
                failed += 1
                print("failed:", futures[f][0], repr(e)[:100], flush=True)
            if n % 20 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} windows, {size / 1e6:.0f} MB, {time.time() - began:.0f}s", flush=True)
    print("done, failed:", failed)


if __name__ == "__main__":
    main(*map(float, sys.argv[1:]))
