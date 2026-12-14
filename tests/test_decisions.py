"""Decision response parsing against a recorded-style fixture."""

import numpy as np
import pytest

from spi_bench.decisions import parse_probabilities

FIXTURE = {
    "id": "gen-123",
    "model": "typesafe/jev-1.14",
    "answers": {
        "outcome": {
            "choice": "home",
            "probabilities": {"home": 0.55, "draw": 0.25, "away": 0.20},
            "confidence": 0.55,
        },
    },
}


def test_parse_fixture() -> None:
    probs = parse_probabilities(FIXTURE)
    assert probs == pytest.approx(np.array([0.55, 0.25, 0.20]))


def test_parse_question_at_top_level() -> None:
    response = {"outcome": {"probabilities": {"home": 0.1, "draw": 0.3, "away": 0.6}}}
    assert parse_probabilities(response) == pytest.approx(np.array([0.1, 0.3, 0.6]))


def test_parse_normalizes() -> None:
    response = {"answers": {"outcome": {"probabilities": {"home": 2.0, "draw": 1.0, "away": 1.0}}}}
    assert parse_probabilities(response) == pytest.approx(np.array([0.5, 0.25, 0.25]))


def test_parse_missing_probabilities() -> None:
    with pytest.raises(ValueError, match="no probabilities"):
        parse_probabilities({"answers": {"outcome": {"choice": "home"}}})
