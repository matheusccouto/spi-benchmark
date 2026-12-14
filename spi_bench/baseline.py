"""SPI baseline: FiveThirtyEight's own probabilities on the test split."""

import json

from spi_bench.data import RESULTS_DIR, load_matches, spi_probs, split
from spi_bench.metrics import evaluate


def main() -> None:
    """Write SPI test-split metrics to results/baseline.json."""
    _, test = split(load_matches())
    out = {"n_test": len(test), **evaluate(test["y"].to_numpy(), spi_probs(test))}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "baseline.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
