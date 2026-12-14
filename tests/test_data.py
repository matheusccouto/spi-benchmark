"""Dataset guards: leakage and split behaviour."""

import pandas as pd
import pytest

from spi_bench.data import (
    DATA_FILE,
    POST_MATCH_COLUMNS,
    PRE_MATCH_COLUMNS,
    load_matches,
    split,
)
from spi_bench.tabular import FEATURES

RAW_FEATURE_SOURCES = [
    "spi1",
    "spi2",
    "proj_score1",
    "proj_score2",
    "importance1",
    "importance2",
]


def test_no_post_match_columns_in_pre_match() -> None:
    assert not set(POST_MATCH_COLUMNS) & set(PRE_MATCH_COLUMNS)


def test_no_post_match_columns_in_tabular_features() -> None:
    assert not set(POST_MATCH_COLUMNS) & set(FEATURES)
    assert not set(POST_MATCH_COLUMNS) & set(RAW_FEATURE_SOURCES)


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
