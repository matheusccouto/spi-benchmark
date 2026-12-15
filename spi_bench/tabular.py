"""TabICL arm: in-context tabular classifier on form features."""

import json
import time

import numpy as np
from tabicl import TabICLClassifier

from spi_bench.data import RESULTS_DIR, load_matches, split
from spi_bench.features import build_features
from spi_bench.metrics import evaluate

MAX_TRAIN = 10_000
N_ESTIMATORS = 4
PREDICT_BATCH = 500


def main() -> None:
    """Fit TabICL on train, predict the test split, write results and probabilities."""
    matches = load_matches()
    features = build_features(matches)
    train, test = split(matches)
    if len(train) > MAX_TRAIN:
        train = train.tail(MAX_TRAIN)
    start = time.perf_counter()
    clf = TabICLClassifier(n_estimators=N_ESTIMATORS)
    clf.fit(features.loc[train.index].to_numpy(dtype=float), train["y"].to_numpy())
    x_test = features.loc[test.index].to_numpy(dtype=float)
    chunk_dir = RESULTS_DIR / "cache" / "tabicl_form_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunks = []
    for i in range(0, len(x_test), PREDICT_BATCH):
        chunk_file = chunk_dir / f"{i}.npy"
        if chunk_file.exists():
            chunks.append(np.load(chunk_file))
            continue
        chunk = clf.predict_proba(x_test[i : i + PREDICT_BATCH])
        np.save(chunk_file, chunk)
        chunks.append(chunk)
    raw = np.concatenate(chunks)
    runtime = time.perf_counter() - start
    order = [list(clf.classes_).index(label) for label in (0, 1, 2)]
    probs = raw[:, order]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(RESULTS_DIR / "tabicl_probs.npy", probs)
    out = {
        "model": "tabicl",
        "n_train": len(train),
        "n_test": len(test),
        "n_estimators": N_ESTIMATORS,
        "runtime_seconds": round(runtime, 1),
        **evaluate(test["y"].to_numpy(), probs),
    }
    (RESULTS_DIR / "tabicl.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
