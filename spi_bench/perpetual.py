"""Control arm: PerpetualBooster (Rust GBM, no hyperparameters) on form features."""

import json
import time

import numpy as np
from perpetual import PerpetualBooster

from spi_bench.data import RESULTS_DIR, load_matches, split
from spi_bench.features import build_features
from spi_bench.metrics import evaluate


def main() -> None:
    """Fit PerpetualBooster with defaults on the train split, predict test."""
    matches = load_matches()
    features = build_features(matches)
    train, test = split(matches)
    start = time.perf_counter()
    model = PerpetualBooster(objective="LogLoss", budget=1.0)
    model.fit(
        features.loc[train.index].to_numpy(dtype=float),
        train["y"].to_numpy(),
    )
    raw = model.predict_proba(features.loc[test.index].to_numpy(dtype=float))
    runtime = time.perf_counter() - start
    probs = np.asarray(raw, dtype=float).reshape(len(test), -1)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(RESULTS_DIR / "perpetual_probs.npy", probs)
    out = {
        "model": "perpetual-budget-1.0",
        "budget": 1.0,
        "n_train": len(train),
        "n_test": len(test),
        "runtime_seconds": round(runtime, 1),
        **evaluate(test["y"].to_numpy(), probs),
    }
    (RESULTS_DIR / "perpetual.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
