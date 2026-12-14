"""TabICL arm: in-context tabular classifier on pre-match features."""

import json
import time

import numpy as np
import pandas as pd
from tabicl import TabICLClassifier

from spi_bench.data import RESULTS_DIR, load_matches, split
from spi_bench.metrics import evaluate

FEATURES = [
    "spi1",
    "spi2",
    "spi_diff",
    "proj_score1",
    "proj_score2",
    "proj_diff",
    "importance1",
    "importance2",
]
MAX_TRAIN = 10_000
N_ESTIMATORS = 4
PREDICT_BATCH = 500


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the pre-match feature frame for the tabular arm."""
    return pd.DataFrame(
        {
            "spi1": df["spi1"],
            "spi2": df["spi2"],
            "spi_diff": df["spi1"] - df["spi2"],
            "proj_score1": df["proj_score1"],
            "proj_score2": df["proj_score2"],
            "proj_diff": df["proj_score1"] - df["proj_score2"],
            "importance1": df["importance1"].fillna(0),
            "importance2": df["importance2"].fillna(0),
        },
    )


def main() -> None:
    """Fit TabICL on train, predict the test split, write results/tabicl.json."""
    train, test = split(load_matches())
    if len(train) > MAX_TRAIN:
        train = train.tail(MAX_TRAIN)
    start = time.perf_counter()
    clf = TabICLClassifier(n_estimators=N_ESTIMATORS)
    clf.fit(build_features(train).to_numpy(dtype=float), train["y"].to_numpy())
    x_test = build_features(test).to_numpy(dtype=float)
    probs = np.concatenate(
        [
            clf.predict_proba(x_test[i : i + PREDICT_BATCH])
            for i in range(0, len(x_test), PREDICT_BATCH)
        ]
    )
    runtime = time.perf_counter() - start
    order = [list(clf.classes_).index(label) for label in (0, 1, 2)]
    out = {
        "model": "tabicl",
        "n_train": len(train),
        "n_test": len(test),
        "n_estimators": N_ESTIMATORS,
        "runtime_seconds": round(runtime, 1),
        **evaluate(test["y"].to_numpy(), probs[:, order]),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "tabicl.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
