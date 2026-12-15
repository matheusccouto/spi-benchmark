"""Rolling form features built from past results only. No SPI columns."""

from collections import defaultdict, deque

import pandas as pd

from spi_bench.data import SPLIT_DATE

WINDOW = 5

FEATURES = [
    "home_ppg5",
    "home_gf5",
    "home_ga5",
    "away_ppg5",
    "away_gf5",
    "away_ga5",
    "home_home_ppg",
    "away_away_ppg",
    "ppg_diff",
    "gf_diff",
    "ga_diff",
]


def _points(goals_for: float, goals_against: float) -> int:
    if goals_for > goals_against:
        return 3
    if goals_for == goals_against:
        return 1
    return 0


def _form_stats(history: deque) -> tuple[float, float, float]:
    n = len(history)
    return (
        sum(p for p, _, _ in history) / n,
        sum(gf for _, gf, _ in history) / n,
        sum(ga for _, _, ga in history) / n,
    )


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return form features for each match, using only earlier matches.

    Matches on the same date never see each other: features for a date are
    computed before that date's results enter the history.
    """
    form: dict[str, deque] = defaultdict(lambda: deque(maxlen=WINDOW))
    home_season: dict[tuple[str, int], list[float]] = defaultdict(lambda: [0.0, 0])
    away_season: dict[tuple[str, int], list[float]] = defaultdict(lambda: [0.0, 0])
    records: dict[object, dict[str, float]] = {}
    ordered = df.sort_values("date", kind="stable")
    columns = ("team1", "team2", "season", "score1", "score2")
    for _, day in ordered.groupby("date", sort=True):
        games = list(zip(day.index, *(day[name] for name in columns), strict=True))
        for index, team1, team2, season, _score1, _score2 in games:
            home, away = form[team1], form[team2]
            home_ppg5, home_gf5, home_ga5 = _form_stats(home) if home else (float("nan"),) * 3
            away_ppg5, away_gf5, away_ga5 = _form_stats(away) if away else (float("nan"),) * 3
            h_pts, h_games = home_season[(team1, season)]
            a_pts, a_games = away_season[(team2, season)]
            records[index] = {
                "home_ppg5": home_ppg5,
                "home_gf5": home_gf5,
                "home_ga5": home_ga5,
                "away_ppg5": away_ppg5,
                "away_gf5": away_gf5,
                "away_ga5": away_ga5,
                "home_home_ppg": h_pts / h_games if h_games else float("nan"),
                "away_away_ppg": a_pts / a_games if a_games else float("nan"),
                "ppg_diff": home_ppg5 - away_ppg5,
                "gf_diff": home_gf5 - away_gf5,
                "ga_diff": home_ga5 - away_ga5,
            }
        for _index, team1, team2, season, score1, score2 in games:
            form[team1].append((_points(score1, score2), score1, score2))
            form[team2].append((_points(score2, score1), score2, score1))
            home_season[(team1, season)][0] += _points(score1, score2)
            home_season[(team1, season)][1] += 1
            away_season[(team2, season)][0] += _points(score2, score1)
            away_season[(team2, season)][1] += 1
    features = pd.DataFrame.from_dict(records, orient="index").reindex(df.index)
    pre_split = features[df["date"] < SPLIT_DATE]
    return features.fillna(pre_split.mean(numeric_only=True))[FEATURES]
