"""The cached Gemini record parses into valid probabilities."""

import numpy as np

from spi_bench.baselines import gemini_record


def test_gemini_record() -> None:
    ids, probs = gemini_record()
    assert len(ids) == len(set(ids)) == 1000
    assert probs.shape == (1000, 3)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert (probs > 0).all()
