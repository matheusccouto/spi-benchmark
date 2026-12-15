"""Dataset guards: leakage and split behaviour."""

import pandas as pd
import pytest

from spi_bench.data import DATA_FILE, POST_MATCH_COLUMNS, load_matches, split
from spi_bench.features import FEATURES, build_features

SPI_COLUMNS = ["spi1", "spi2", "prob1", "prob2", "probtie", "proj_score1", "proj_score2"]


def test_features_have_no_spi_or_post_match_columns() -> None:
    assert not set(FEATURES) & set(POST_MATCH_COLUMNS)
    assert not set(FEATURES) & set(SPI_COLUMNS)


def _synthetic() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2021-01-01", "2021-01-08", "2021-01-15"]),
            "season": [2021, 2021, 2021],
            "league": ["L", "L", "L"],
            "team1": ["A", "B", "A"],
            "team2": ["B", "A", "B"],
            "score1": [2.0, 0.0, 1.0],
            "score2": [0.0, 0.0, 1.0],
        },
    )


def test_features_use_only_past_matches() -> None:
    df = _synthetic()
    changed = df.copy()
    changed.loc[2, "score1"] = 5.0
    changed.loc[2, "score2"] = 0.0
    assert build_features(df).iloc[2].equals(build_features(changed).iloc[2])


def test_features_ignore_same_day_results() -> None:
    df = _synthetic()
    df.loc[2, "date"] = pd.Timestamp("2021-01-08")
    changed = df.copy()
    changed.loc[1, "score1"] = 4.0
    assert build_features(df).iloc[2].equals(build_features(changed).iloc[2])


def test_split_counts_synthetic() -> None:
    df = pd.DataFrame(
        {"date": pd.to_datetime(["2021-05-05", "2022-07-31", "2022-08-01", "2023-01-01"])},
    )
    train, test = split(df)
    assert len(train) == 2
    assert len(test) == 2


@pytest.mark.skipif(not DATA_FILE.exists(), reason="dataset not downloaded")
def test_split_sizes_real_data() -> None:
    train, test = split(load_matches())
    assert len(train) == 55_907
    assert len(test) == 11_002
