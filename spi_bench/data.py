"""Load the FiveThirtyEight spi_matches dataset."""

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = (
    "https://web.archive.org/web/20230615000000id_/"
    "https://projects.fivethirtyeight.com/soccer-api/club/spi_matches.csv"
)
ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "spi_matches.csv"
RESULTS_DIR = ROOT / "results"
SPLIT_DATE = pd.Timestamp("2022-08-01")

PRE_MATCH_COLUMNS = [
    "season",
    "date",
    "league_id",
    "league",
    "team1",
    "team2",
    "spi1",
    "spi2",
    "prob1",
    "prob2",
    "probtie",
    "proj_score1",
    "proj_score2",
    "importance1",
    "importance2",
]
POST_MATCH_COLUMNS = [
    "score1",
    "score2",
    "xg1",
    "xg2",
    "nsxg1",
    "nsxg2",
    "adj_score1",
    "adj_score2",
]


def download(path: Path = DATA_FILE) -> Path:
    """Download the dataset to the given path and return it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL) as response:
        path.write_bytes(response.read())
    return path


def load_matches(path: Path = DATA_FILE) -> pd.DataFrame:
    """Return played matches with target `y`: 0 home win, 1 draw, 2 away win."""
    if not path.exists():
        download(path)
    df = pd.read_csv(path, parse_dates=["date"])
    played = df.dropna(subset=["score1", "score2"]).copy()
    played["y"] = np.select(
        [played["score1"] > played["score2"], played["score1"] == played["score2"]],
        [0, 1],
        default=2,
    )
    return played


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split matches into train (before SPLIT_DATE) and test (from SPLIT_DATE)."""
    train = df[df["date"] < SPLIT_DATE]
    test = df[df["date"] >= SPLIT_DATE]
    return train, test


def spi_probs(df: pd.DataFrame) -> np.ndarray:
    """Return SPI probabilities as an (n, 3) array ordered home, draw, away."""
    return df[["prob1", "probtie", "prob2"]].to_numpy(dtype=float)
