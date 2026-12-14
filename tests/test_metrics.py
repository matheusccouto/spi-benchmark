"""Metrics against hand-computed values."""

import numpy as np
import pytest

from spi_bench.metrics import accuracy, brier, evaluate, log_loss, rps


def test_perfect_predictions() -> None:
    y = np.array([0, 1, 2])
    probs = np.eye(3)[y]
    assert log_loss(y, probs) == pytest.approx(0.0)
    assert brier(y, probs) == pytest.approx(0.0)
    assert rps(y, probs) == pytest.approx(0.0)
    assert accuracy(y, probs) == pytest.approx(1.0)


def test_uniform_predictions() -> None:
    y = np.array([0])
    probs = np.full((1, 3), 1 / 3)
    assert log_loss(y, probs) == pytest.approx(np.log(3))
    assert brier(y, probs) == pytest.approx(2 / 3)
    assert rps(y, probs) == pytest.approx(5 / 18)


def test_accuracy_argmax() -> None:
    y = np.array([0, 1])
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
    assert accuracy(y, probs) == pytest.approx(0.5)


def test_evaluate_keys() -> None:
    y = np.array([2])
    probs = np.array([[0.2, 0.3, 0.5]])
    assert set(evaluate(y, probs)) == {"log_loss", "brier", "rps", "accuracy"}
