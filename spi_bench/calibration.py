"""Calibration diagnostic and confidence intervals against SPI.

Temperature per arm is fitted on the 2021-22 season and applied once
to the test probabilities. Reads the saved probabilities in results/
and writes results/calibration.json.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from spi_bench.data import RESULTS_DIR, load_matches, spi_probs, split
from spi_bench.metrics import evaluate

VAL_START = pd.Timestamp("2021-08-01")
VAL_END = pd.Timestamp("2022-08-01")
RNG = np.random.default_rng(42)
ARMS = ("tabpfn", "perpetual", "typesafe_jev-1.14", "google_gemini-decision-1")


def _log_loss_rows(y: np.ndarray, probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(probs, 1e-15, 1.0)
    return -np.log(clipped[np.arange(len(y)), y])


def _fit_temperature(y: np.ndarray, probs: np.ndarray) -> float:
    logp = np.log(np.clip(probs, 1e-15, 1.0))

    def nll(inv_temp: float) -> float:
        scaled = logp * inv_temp
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        log_norm = np.log(np.exp(scaled).sum(axis=1))
        return float(-(scaled[np.arange(len(y)), y] - log_norm).mean())

    result = minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded")
    return float(1.0 / result.x)


def _apply_temperature(probs: np.ndarray, temp: float) -> np.ndarray:
    scaled = np.log(np.clip(probs, 1e-15, 1.0)) / temp
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def _bootstrap_ci(
    y: np.ndarray,
    probs: np.ndarray,
    spi: np.ndarray,
    reps: int = 2000,
) -> tuple[float, float, float]:
    diff = _log_loss_rows(y, probs) - _log_loss_rows(y, spi)
    n = len(y)
    means = np.array([diff[RNG.integers(0, n, n)].mean() for _ in range(reps)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def _val_labels(matches: pd.DataFrame, arm: str) -> np.ndarray:
    ids = json.loads((RESULTS_DIR / f"{arm}_val_ids.json").read_text())
    return matches.loc[ids, "y"].to_numpy()


def main() -> None:
    """Fit one temperature per arm on validation, score test raw and calibrated."""
    matches = load_matches()
    _, test = split(matches)
    y_test = test["y"].to_numpy()
    spi_test = spi_probs(test)
    out: dict[str, object] = {"spi": evaluate(y_test, spi_test), "arms": {}}
    arms_out: dict[str, object] = {}
    for arm in ARMS:
        test_probs = np.load(RESULTS_DIR / f"{arm}_probs.npy")
        val_probs = np.load(RESULTS_DIR / f"{arm}_val_probs.npy")
        y_val = _val_labels(matches, arm)
        temp = _fit_temperature(y_val, val_probs)
        calibrated = _apply_temperature(test_probs, temp)
        mean_diff, lo, hi = _bootstrap_ci(y_test, test_probs, spi_test)
        arms_out[arm] = {
            "metrics": evaluate(y_test, test_probs),
            "temperature": round(temp, 3),
            "calibrated_metrics": evaluate(y_test, calibrated),
            "log_loss_diff_vs_spi": {
                "mean": round(mean_diff, 4),
                "ci95": [round(lo, 4), round(hi, 4)],
            },
        }
    out["arms"] = arms_out
    path = Path(RESULTS_DIR) / "calibration.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
