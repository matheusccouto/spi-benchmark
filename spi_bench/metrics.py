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
