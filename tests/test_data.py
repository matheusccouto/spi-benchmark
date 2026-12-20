"""Leakage guards: no SPI inputs, no own-match or same-day information."""

import numpy as np
import pandas as pd
import pytest

from spi_bench.data import DATA_FILE, load_matches, split
from spi_bench.features import build_all

FORBIDDEN = {
    "spi1",
    "spi2",
    "prob1",
    "prob2",
    "probtie",
    "proj_score1",
    "proj_score2",
    "importance1",
    "importance2",
    "adj_score1",
    "adj_score2",
    "score1",
    "score2",
    "xg1",
    "xg2",
    "nsxg1",
    "nsxg2",
}


def _synthetic() -> pd.DataFrame:
    dates = pd.date_range("2022-06-03", periods=14, freq="7D")
    return pd.DataFrame(
        {
            "date": list(dates) * 2,
            "season": 2022,
            "league": "L",
            "team1": ["A", "B"] * 14,
            "team2": ["B", "C"] * 14,
            "score1": [2.0, 0.0, 1.0, 3.0] * 7,
            "score2": [0.0, 1.0, 1.0, 0.0] * 7,
            "xg1": [1.8, 0.7, 1.1, 2.4] * 7,
            "xg2": [0.4, 1.2, 0.9, 0.3] * 7,
        },
    )


def test_no_forbidden_columns() -> None:
    assert not set(build_all(_synthetic()).columns) & FORBIDDEN


def test_corrupting_future_moves_no_earlier_feature() -> None:
    df = _synthetic()
    cut = pd.Timestamp("2022-08-12")
    corrupted = df.copy()
    corrupted.loc[corrupted["date"] >= cut, ["score1", "score2", "xg1", "xg2"]] = 6.0
    base, rebuilt = build_all(df), build_all(corrupted)
    before = (df["date"] <= cut).to_numpy()
    assert np.allclose(base[before], rebuilt[before], equal_nan=True)
    assert not np.allclose(base[~before], rebuilt[~before], equal_nan=True)


def test_split() -> None:
    df = pd.DataFrame({"date": pd.to_datetime(["2022-07-31", "2022-08-01"])})
    train, test = split(df)
    assert (len(train), len(test)) == (1, 1)


@pytest.mark.skipif(not DATA_FILE.exists(), reason="dataset not downloaded")
def test_real_data_shape() -> None:
    train, test = split(load_matches())
    assert (len(train), len(test)) == (55_907, 11_002)
    assert int((test["probtie"] == 0).sum()) == 50
