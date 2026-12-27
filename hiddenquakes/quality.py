"""Decides which candidate earthquakes to believe.

The classifier learns to tell candidates found in real data from candidates found in
scrambled data, where every one is a coincidence. Scrambled data also gives the false
alarm rate directly: if real hours yield 100 events above a cutoff and equally long
scrambled hours yield 4, about 4% of the 100 are expected to be coincidences.
"""

import numpy as np

NAMES = ("picks", "stations", "pairs", "hit_rate", "rms", "mean_prob", "gap", "nearest_km")


def vector(f: dict) -> np.ndarray:
    v = [np.log(f["picks"]), np.log(f["stations"]), np.log1p(f["pairs"]), f["hit_rate"], f["rms"],
         f["mean_prob"], f["gap"] / 180, np.log1p(f["nearest_km"])]
    return np.array(v, float)


class QualityModel:
    def __init__(self, mean, scale, weights, bias: float, threshold: float = 0.5):
        self.mean, self.scale, self.weights = (np.asarray(a, float) for a in (mean, scale, weights))
        self.bias, self.threshold = float(bias), float(threshold)

    @classmethod
    def fit(cls, real: list[dict], fake: list[dict], l2: float = 1.0):
        X = np.array([vector(f) for f in real + fake])
        y = np.r_[np.ones(len(real)), np.zeros(len(fake))]
        weight = np.where(y == 1, 0.5 / len(real), 0.5 / len(fake)) * len(y)  # balance the classes
        mean, scale = X.mean(axis=0), X.std(axis=0) + 1e-9
        Z = np.column_stack([(X - mean) / scale, np.ones(len(X))])
        reg = np.diag([l2] * (Z.shape[1] - 1) + [0.0])
        beta = np.zeros(Z.shape[1])
        for _ in range(50):  # Newton's method for logistic regression
            p = 1 / (1 + np.exp(-Z @ beta))
            H = Z.T @ (Z * (weight * p * (1 - p))[:, None]) + reg
            step = np.linalg.solve(H, Z.T @ (weight * (y - p)) - reg @ beta)
            beta += step
            if np.abs(step).max() < 1e-8:
                break
        return cls(mean, scale, beta[:-1], beta[-1])

    def score(self, f: dict) -> float:
        z = ((vector(f) - self.mean) / self.scale) @ self.weights + self.bias
        return float(1 / (1 + np.exp(-z)))


def false_alarm_rate(real, fake, copies: int, cutoff: float) -> float:
    """Expected share of accepted events that are coincidences."""
    accepted = np.sum(np.asarray(real) >= cutoff)
    by_chance = np.sum(np.asarray(fake) >= cutoff) / copies
    return float(by_chance / accepted) if accepted else 0.0


def choose_threshold(real, fake, copies: int, target: float) -> float:
    """Lowest cutoff whose expected false alarm rate stays at or below the target from there up."""
    best = 1.0
    for cut in np.linspace(0.999, 0.02, 400):
        if np.sum(np.asarray(real) >= cut) and false_alarm_rate(real, fake, copies, cut) > target:
            break
        best = cut
    return float(best)
