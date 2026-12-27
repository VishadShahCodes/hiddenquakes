"""The whole detector with its calibration, saved as one small JSON file."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import picker
from .associate import Associator, Event
from .config import MODEL_DIR
from .magnitude import MagnitudeModel, observe
from .quality import QualityModel
from .stations import Station
from .window import Window

DEFAULT_PATH = MODEL_DIR / "hawaii.json"


class Detector:
    def __init__(self, stations, corrections=None, magnitude=None, quality=None,
                 weights: str = picker.DEFAULT_WEIGHTS, info: dict | None = None):
        self.stations, self.magnitude, self.quality = stations, magnitude, quality
        self.weights, self.info = weights, info or {}
        self.assoc = Associator(stations, corrections=corrections)

    def candidates(self, w: Window, picks=None) -> list[Event]:
        """Every consistent group of arrivals, scored but not filtered."""
        source = w.picks if picks is None else picks
        events = self.assoc.run(source)
        for ev in events:
            if self.quality:
                ev.score = self.quality.score(ev.features)
            if self.magnitude and picks is None:
                ev.mag = self.magnitude.predict(observe(ev, w, self.assoc, np.unique(source.station[ev.picks])))
        return events

    def detect(self, w: Window) -> list[Event]:
        return [e for e in self.candidates(w) if e.score >= self.quality.threshold]

    def save(self, path: Path = DEFAULT_PATH) -> None:
        m, q = self.magnitude, self.quality
        r = lambda a: np.round(a, 5).tolist()  # noqa: E731
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "info": self.info,
            "picker_weights": self.weights,
            "magnitude": {"a": m.a, "b": m.b, "c": m.c, "station": r(m.station)},
            "quality": {"mean": r(q.mean), "scale": r(q.scale), "weights": r(q.weights), "bias": q.bias,
                        "threshold": q.threshold},
            "corrections": r(self.assoc.corr),
            "stations": [asdict(s) for s in self.stations],
        }, indent=1))

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> "Detector":
        d = json.loads(Path(path).read_text())
        m, q = d["magnitude"], d["quality"]
        return cls(
            [Station(**s) for s in d["stations"]],
            np.array(d["corrections"]),
            MagnitudeModel(m["a"], m["b"], m["c"], np.array(m["station"])),
            QualityModel(q["mean"], q["scale"], q["weights"], q["bias"], q["threshold"]),
            d["picker_weights"],
            d["info"],
        )
