"""Finds the moment P and S waves arrive, using the PhaseNet neural network.

The pretrained weights come from SeisBench. "volpick" was trained on volcanic
earthquakes, which suits Hawaii.
"""

import urllib.error
import urllib.request
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import obspy

DEFAULT_WEIGHTS = "volpick"


@dataclass
class Picks:
    """Arrival times as parallel arrays."""

    time: np.ndarray  # seconds since 1970
    station: np.ndarray  # index into the station list
    is_s: np.ndarray
    prob: np.ndarray

    def __len__(self) -> int:
        return len(self.time)

    def take(self, idx) -> "Picks":
        return Picks(self.time[idx], self.station[idx], self.is_s[idx], self.prob[idx])

    @classmethod
    def build(cls, rows) -> "Picks":
        rows = sorted(rows)
        t, s, p, q = zip(*rows, strict=True) if rows else ((), (), (), ())
        return cls(np.array(t, float), np.array(s, int), np.array(p, bool), np.array(q, float))


def _reachable(url: str, timeout: float = 6) -> bool:
    try:
        urllib.request.urlopen(url, timeout=timeout).close()
        return True
    except urllib.error.HTTPError:
        return True  # the server answered, even if it dislikes this path
    except OSError:
        return False


@lru_cache(maxsize=4)
def model(weights: str = DEFAULT_WEIGHTS):
    import seisbench
    import seisbench.models as sbm
    import torch
    import truststore

    # Check certificates against the system's own list, so downloads also work on PCs
    # whose antivirus or office network inspects HTTPS. Verification stays on.
    truststore.inject_into_ssl()
    if not (seisbench.cache_model_root / "phasenet").exists() and not _reachable(seisbench.remote_root):
        seisbench.use_backup_repository()  # SeisBench's own mirror
    m = sbm.PhaseNet.from_pretrained(weights)
    m.eval()
    if torch.cuda.is_available():
        m.cuda()
    return m


def pick(stream: obspy.Stream, stations, threshold: float = 0.3, weights: str = DEFAULT_WEIGHTS) -> Picks:
    index = {s.id: i for i, s in enumerate(stations)}
    if not len(stream):
        return Picks.build([])
    found = model(weights).classify(
        stream, batch_size=256, P_threshold=threshold, S_threshold=threshold, overlap=1500
    )
    rows = []
    for p in found.picks:
        net, sta = p.trace_id.split(".")[:2]
        if f"{net}.{sta}" in index:
            t = float(p.peak_time.timestamp)
            rows.append((t, index[f"{net}.{sta}"], p.phase == "S", float(p.peak_value)))
    return Picks.build(rows)
