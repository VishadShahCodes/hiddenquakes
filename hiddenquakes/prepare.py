"""Runs the AI picker over every downloaded window, using several processor cores.

    python -m hiddenquakes.prepare
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

from . import dataset, picker, stations, window
from .config import CACHE


def _one(job):
    import torch

    torch.set_num_threads(1)
    start, length, weights = job
    w = window.load(stations.load(), datetime.fromisoformat(start), length, weights)
    return len(w.picks)


def main(weights: str = picker.DEFAULT_WEIGHTS, workers: int = 4, budget: float = 1e9) -> None:
    plan, began = dataset.load_plan(), time.time()
    jobs = [(t, dataset.EVENT_LENGTH, weights) for t in plan["event_starts"]]
    jobs += [(t, dataset.HOUR, weights) for t in dataset.all_hours(plan)]

    def name(j):
        return f"{datetime.fromisoformat(j[0]):%Y%m%dT%H%M%S}_{j[1]}"

    ready = [j for j in jobs if (CACHE / "waveforms" / f"{name(j)}.mseed").exists()]
    todo = [j for j in ready if not (CACHE / "windows" / weights / f"{name(j)}.npz").exists()]
    n = 0
    with ProcessPoolExecutor(workers) as ex:
        futures = [ex.submit(_one, j) for j in todo]
        for f in as_completed(futures):
            f.result()
            n += 1
            if time.time() - began > budget:
                ex.shutdown(wait=True, cancel_futures=True)
                break
    print(f"{weights}: {n} new, {len(ready) - len(todo) + n} of {len(jobs)} ready, {time.time() - began:.0f}s")


if __name__ == "__main__":
    main(*(sys.argv[1:2] or [picker.DEFAULT_WEIGHTS]), budget=float((sys.argv[2:3] or [1e9])[0]))
