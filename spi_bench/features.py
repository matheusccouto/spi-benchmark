"""The 115 frozen features: rolling form, own ratings, past xG. No SPI columns."""

from collections import defaultdict, deque
from typing import cast

import pandas as pd

from spi_bench.data import SPLIT_DATE
from spi_bench.ratings import build_ratings, build_table, build_venue, build_xg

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
    "home_ppg10",
    "away_ppg10",
    "ppg10_diff",
    "home_attack10",
    "home_defense10",
    "away_attack10",
    "away_defense10",
    "league_home_win_rate",
    "league_draw_rate",
    "league_avg_goals",
    "home_home_ppg5",
    "away_away_ppg5",
    "home_rest_days",
    "away_rest_days",
    "home_form_delta",
    "away_form_delta",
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
    form10: dict[str, deque] = defaultdict(lambda: deque(maxlen=10))
    home_form: dict[str, deque] = defaultdict(lambda: deque(maxlen=WINDOW))
    away_form: dict[str, deque] = defaultdict(lambda: deque(maxlen=WINDOW))
    home_season: dict[tuple[str, int], list[float]] = defaultdict(lambda: [0.0, 0])
    away_season: dict[tuple[str, int], list[float]] = defaultdict(lambda: [0.0, 0])
    season_all: dict[tuple[str, int], list[float]] = defaultdict(lambda: [0.0, 0])
    league_season: dict[tuple[str, int], list[float]] = defaultdict(lambda: [0.0] * 4)
    last_played: dict[str, pd.Timestamp] = {}
    records: dict[object, dict[str, float]] = {}
    ordered = df.sort_values("date", kind="stable")
    columns = ("team1", "team2", "season", "score1", "score2", "league")
    for raw_date, day in ordered.groupby("date", sort=True):
        date = cast("pd.Timestamp", raw_date)
        games = list(zip(day.index, *(day[name] for name in columns), strict=True))
        for index, team1, team2, season, _score1, _score2, league in games:
            home, away = form[team1], form[team2]
            home_ppg5, home_gf5, home_ga5 = _form_stats(home) if home else (float("nan"),) * 3
            away_ppg5, away_gf5, away_ga5 = _form_stats(away) if away else (float("nan"),) * 3
            home_ppg10, home_gf10, home_ga10 = (
                _form_stats(form10[team1]) if form10[team1] else (float("nan"),) * 3
            )
            away_ppg10, away_gf10, away_ga10 = (
                _form_stats(form10[team2]) if form10[team2] else (float("nan"),) * 3
            )
            h_pts, h_games = home_season[(team1, season)]
            a_pts, a_games = away_season[(team2, season)]
            s_pts, s_games = season_all[(team1, season)]
            s2_pts, s2_games = season_all[(team2, season)]
            l_matches, l_home_wins, l_draws, l_goals = league_season[(league, season)]
            league_avg = l_goals / l_matches if l_matches else float("nan")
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
                "home_ppg10": home_ppg10,
                "away_ppg10": away_ppg10,
                "ppg10_diff": home_ppg10 - away_ppg10,
                "home_attack10": home_gf10 / league_avg if l_goals else float("nan"),
                "home_defense10": home_ga10 / league_avg if l_goals else float("nan"),
                "away_attack10": away_gf10 / league_avg if l_goals else float("nan"),
                "away_defense10": away_ga10 / league_avg if l_goals else float("nan"),
                "league_home_win_rate": l_home_wins / l_matches if l_matches else float("nan"),
                "league_draw_rate": l_draws / l_matches if l_matches else float("nan"),
                "league_avg_goals": league_avg,
                "home_home_ppg5": (
                    sum(home_form[team1]) / len(home_form[team1])
                    if home_form[team1]
                    else float("nan")
                ),
                "away_away_ppg5": (
                    sum(away_form[team2]) / len(away_form[team2])
                    if away_form[team2]
                    else float("nan")
                ),
                "home_rest_days": (
                    min((date - last_played[team1]).days, 30)
                    if team1 in last_played
                    else float("nan")
                ),
                "away_rest_days": (
                    min((date - last_played[team2]).days, 30)
                    if team2 in last_played
                    else float("nan")
                ),
                "home_form_delta": home_ppg5 - s_pts / s_games if s_games else float("nan"),
                "away_form_delta": away_ppg5 - s2_pts / s2_games if s2_games else float("nan"),
            }
        for _index, team1, team2, season, score1, score2, league in games:
            form[team1].append((_points(score1, score2), score1, score2))
            form[team2].append((_points(score2, score1), score2, score1))
            form10[team1].append((_points(score1, score2), score1, score2))
            form10[team2].append((_points(score2, score1), score2, score1))
            home_form[team1].append(_points(score1, score2))
            away_form[team2].append(_points(score2, score1))
            home_season[(team1, season)][0] += _points(score1, score2)
            home_season[(team1, season)][1] += 1
            away_season[(team2, season)][0] += _points(score2, score1)
            away_season[(team2, season)][1] += 1
            season_all[(team1, season)][0] += _points(score1, score2)
            season_all[(team1, season)][1] += 1
            season_all[(team2, season)][0] += _points(score2, score1)
            season_all[(team2, season)][1] += 1
            entry = league_season[(league, season)]
            entry[0] += 1
            entry[1] += 1 if score1 > score2 else 0
            entry[2] += 1 if score1 == score2 else 0
            entry[3] += score1 + score2
            last_played[team1] = date
            last_played[team2] = date
    features = pd.DataFrame.from_dict(records, orient="index").reindex(df.index)
    pre_split = features[df["date"] < SPLIT_DATE]
    return features.fillna(pre_split.mean(numeric_only=True))[FEATURES]


def build_all(df: pd.DataFrame) -> pd.DataFrame:
    """Return the frozen 115-feature matrix, imputed with train-period means."""
    base = pd.concat([build_features(df), build_ratings(df)], axis=1)
    matrix = pd.concat([base, build_venue(df), build_table(df, base), build_xg(df)], axis=1)
    means = matrix[df["date"] < SPLIT_DATE].mean(numeric_only=True)
    return matrix.fillna(means)
