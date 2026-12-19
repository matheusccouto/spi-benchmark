"""Shared metrics for 3-class match outcome probabilities."""

import numpy as np

EPS = 1e-15
N_CLASSES = 3


def log_loss(y: np.ndarray, probs: np.ndarray) -> float:
    """Return mean negative log probability of the true outcome."""
    clipped = np.clip(probs, EPS, 1.0)
    return float(-np.log(clipped[np.arange(len(y)), y]).mean())


def brier(y: np.ndarray, probs: np.ndarray) -> float:
    """Return mean multi-class Brier score."""
    one_hot = np.eye(N_CLASSES)[y]
    return float(((probs - one_hot) ** 2).sum(axis=1).mean())


def rps(y: np.ndarray, probs: np.ndarray) -> float:
    """Return mean ranked probability score for the ordered outcomes."""
    one_hot = np.eye(N_CLASSES)[y]
    cum_diff = np.cumsum(probs, axis=1)[:, :-1] - np.cumsum(one_hot, axis=1)[:, :-1]
    return float((0.5 * (cum_diff**2).sum(axis=1)).mean())


def accuracy(y: np.ndarray, probs: np.ndarray) -> float:
    """Return the fraction of matches where the argmax outcome is correct."""
    return float((probs.argmax(axis=1) == y).mean())


def evaluate(y: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Return all metrics for one set of predictions."""
    return {
        "log_loss": log_loss(y, probs),
        "brier": brier(y, probs),
        "rps": rps(y, probs),
        "accuracy": accuracy(y, probs),
    }


def bootstrap_ci(y: np.ndarray, probs: np.ndarray, ref: np.ndarray) -> dict:
    """Return the paired bootstrap 95% interval for the log loss difference."""

    def rows(p: np.ndarray) -> np.ndarray:
        return -np.log(np.clip(p, EPS, 1.0)[np.arange(len(y)), y])

    diff = rows(probs) - rows(ref)
    rng = np.random.default_rng(42)
    means = np.array([diff[rng.integers(0, len(y), len(y))].mean() for _ in range(2000)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(diff.mean()), "ci95": [float(lo), float(hi)]}
