"""TabPFN arm: Prior Labs hosted API on form features."""

import json
import os
import time

import numpy as np
import tabpfn_client
from tabpfn_client import TabPFNClassifier

from spi_bench.data import RESULTS_DIR, load_matches, split
from spi_bench.features import build_features
from spi_bench.metrics import evaluate


def main() -> None:
    """Fit TabPFN via the Prior Labs API on the full train split, predict test."""
    if not os.environ.get("TABPFN_TOKEN"):
        print("TABPFN_TOKEN is not set; skipping the TabPFN arm.")  # noqa: T201
        return
    matches = load_matches()
    features = build_features(matches)
    train, test = split(matches)
    start = time.perf_counter()
    tabpfn_client.init()
    clf = TabPFNClassifier()
    clf.fit(features.loc[train.index].to_numpy(dtype=float), train["y"].to_numpy())
    raw = clf.predict_proba(features.loc[test.index].to_numpy(dtype=float))
    runtime = time.perf_counter() - start
    order = [list(clf.classes_).index(label) for label in (0, 1, 2)]
    probs = raw[:, order]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(RESULTS_DIR / "tabpfn_probs.npy", probs)
    out = {
        "model": "tabpfn-api",
        "n_train": len(train),
        "n_test": len(test),
        "runtime_seconds": round(runtime, 1),
        **evaluate(test["y"].to_numpy(), probs),
    }
    (RESULTS_DIR / "tabpfn.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
