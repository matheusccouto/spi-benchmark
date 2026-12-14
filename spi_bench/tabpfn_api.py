"""TabPFN arm: Prior Labs hosted API on pre-match features."""

import json
import os
import time

import tabpfn_client
from tabpfn_client import TabPFNClassifier

from spi_bench.data import RESULTS_DIR, load_matches, split
from spi_bench.metrics import evaluate
from spi_bench.tabular import MAX_TRAIN, build_features


def main() -> None:
    """Fit TabPFN via the Prior Labs API, predict the test split, write results/tabpfn.json."""
    if not os.environ.get("TABPFN_TOKEN"):
        print("TABPFN_TOKEN is not set; skipping the TabPFN arm.")  # noqa: T201
        return
    train, test = split(load_matches())
    if len(train) > MAX_TRAIN:
        train = train.tail(MAX_TRAIN)
    start = time.perf_counter()
    tabpfn_client.init()
    clf = TabPFNClassifier()
    clf.fit(build_features(train).to_numpy(dtype=float), train["y"].to_numpy())
    probs = clf.predict_proba(build_features(test).to_numpy(dtype=float))
    runtime = time.perf_counter() - start
    order = [list(clf.classes_).index(label) for label in (0, 1, 2)]
    out = {
        "model": "tabpfn-api",
        "n_train": len(train),
        "n_test": len(test),
        "runtime_seconds": round(runtime, 1),
        **evaluate(test["y"].to_numpy(), probs[:, order]),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "tabpfn.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
