"""Train TabPFN-4 on the frozen features and score it against SPI once."""

import json
import os

import numpy as np
import tabpfn_client
from tabpfn_client import TabPFNClassifier

from spi_bench.data import RESULTS_DIR, clean_mask, load_matches, spi_probs, split
from spi_bench.features import build_all
from spi_bench.metrics import bootstrap_ci, evaluate


def main() -> None:
    """Fit on the train split, save test probabilities, then score."""
    if not os.environ.get("TABPFN_TOKEN"):
        print("TABPFN_TOKEN is not set.")  # noqa: T201
        return
    matches = load_matches()
    features = build_all(matches)
    train, test = split(matches)
    tabpfn_client.init()
    clf = TabPFNClassifier()
    clf.fit(features.loc[train.index].to_numpy(dtype=float), train["y"].to_numpy())
    raw = clf.predict_proba(features.loc[test.index].to_numpy(dtype=float))
    probs = raw[:, [list(clf.classes_).index(label) for label in (0, 1, 2)]]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(RESULTS_DIR / "tabpfn_probs.npy", probs)

    y, spi, clean = test["y"].to_numpy(), spi_probs(test), clean_mask(test)
    out = {
        "model": "TabPFN-4 via Prior Labs API, default settings",
        "features": list(features.columns),
        "n_train": len(train),
        "clean": {
            "n": int(clean.sum()),
            "spi": evaluate(y[clean], spi[clean]),
            "tabpfn": evaluate(y[clean], probs[clean]),
            "log_loss_diff_vs_spi": bootstrap_ci(y[clean], probs[clean], spi[clean]),
        },
        "full": {
            "n": len(test),
            "spi": evaluate(y, spi),
            "tabpfn": evaluate(y, probs),
        },
    }
    (RESULTS_DIR / "result.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["clean"], indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
