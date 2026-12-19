"""Team ratings and past-xG features, from earlier dates only.

Every builder records a date's features before that date's results
update any state, so same-date matches never see each other. Team and
league names build the ratings; they never enter the model.
"""

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import cast

import pandas as pd

RHO = -0.10  # Dixon-Coles low-score draw correction
ELO_K, HOME_ADV, POIS_LR, GD_LR = 20.0, 70.0, 0.02, 0.08
VENUE_LR, XG_LR = 0.03, 0.06
CONGESTION_DAYS, LEAGUE_PRIOR_N = 14, 20.0
COLUMNS = ("team1", "team2", "season", "score1", "score2", "league")


def _poisson_probs(lam_h: float, lam_a: float) -> tuple[float, float, float]:
    ph, pa = [math.exp(-lam_h)], [math.exp(-lam_a)]
    for k in range(1, 11):
        ph.append(ph[-1] * lam_h / k)
        pa.append(pa[-1] * lam_a / k)
    tau = {
        (0, 0): 1 - lam_h * lam_a * RHO,
        (0, 1): 1 + lam_h * RHO,
        (1, 0): 1 + lam_a * RHO,
        (1, 1): 1 - RHO,
    }
    probs = [0.0, 0.0, 0.0]
    for i in range(11):
        for j in range(11):
            probs[0 if i > j else 1 if i == j else 2] += ph[i] * pa[j] * tau.get((i, j), 1.0)
    total = sum(probs)
    return probs[0] / total, probs[1] / total, probs[2] / total


def _days(df: pd.DataFrame, columns: tuple[str, ...] = COLUMNS) -> list:
    ordered = df.sort_values("date", kind="stable")
    return [
        (cast("pd.Timestamp", date), list(zip(day.index, *(day[n] for n in columns), strict=True)))
        for date, day in ordered.groupby("date", sort=True)
    ]


def _frame(records: dict, df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame.from_dict(records, orient="index").reindex(df.index)


@dataclass
class _Team:
    elo: float = 1500.0
    att: float = 0.0
    def_: float = 0.0
    gd: float = 0.0
    matches: int = 0
    season_matches: int = 0
    season: int | None = None
    draw_ewma: float = 0.26
    resid: deque = field(default_factory=lambda: deque(maxlen=10))
    elo_hist: deque = field(default_factory=lambda: deque(maxlen=11))
    dates: deque = field(default_factory=deque)
    leagues: dict = field(default_factory=lambda: defaultdict(set))


def _side(team: _Team, prefix: str, date: pd.Timestamp, season: int, league: str) -> dict:
    resid = list(team.resid)
    return {
        f"{prefix}_resid5": _mean([r for r, _ in resid[-5:]]),
        f"{prefix}_resid10": _mean([r for r, _ in resid]),
        f"{prefix}_opp_elo10": _mean([o for _, o in resid], 1500.0),
        f"{prefix}_elo_momentum": team.elo - team.elo_hist[0] if team.elo_hist else 0.0,
        f"{prefix}_matches": min(team.matches, 150),
        f"{prefix}_season_matches": team.season_matches,
        f"{prefix}_congestion14": sum(
            1 for d in team.dates if 0 < (date - d).days <= CONGESTION_DAYS
        ),
        f"{prefix}_new_to_league": float(league not in team.leagues.get(season - 1, set())),
        f"{prefix}_draw_ewma": team.draw_ewma,
    }


def _mean(values: list, default: float = 0.0) -> float:
    return sum(values) / len(values) if values else default


def build_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """Return Elo, Poisson and goal-difference ratings for each match."""
    teams: dict[str, _Team] = defaultdict(_Team)
    league_teams: dict[str, set] = defaultdict(set)
    # expanding league sums with a weak prior: [n, home goals, away goals, draws]
    league: dict[str, list] = defaultdict(lambda: [20.0, 30.0, 23.8, 5.2])
    records: dict = {}

    for date, games in _days(df):
        staged = []
        for index, t1, t2, season, s1, s2, lg in games:
            h, a = teams[t1], teams[t2]
            for team in (h, a):
                if team.season != season:
                    team.season, team.season_matches = season, 0
            n, hg, ag, dr = league[lg]
            mu_h, mu_a = hg / n, ag / n
            lam_h = mu_h * math.exp(h.att + a.def_)
            lam_a = mu_a * math.exp(a.att + h.def_)
            p = _poisson_probs(lam_h, lam_a)
            diff = h.elo + HOME_ADV - a.elo
            exp_h = 1 / (1 + 10 ** (-diff / 400))
            exp_gd = h.gd - a.gd + (mu_h - mu_a)
            peers = [teams[t].elo for t in league_teams[lg] if t in teams]
            records[index] = {
                "elo_home": h.elo,
                "elo_away": a.elo,
                "elo_diff": diff,
                "elo_exp_home": exp_h,
                "gd_diff": exp_gd,
                "gd_home": h.gd,
                "gd_away": a.gd,
                "lam_home": lam_h,
                "lam_away": lam_a,
                "lam_total": lam_h + lam_a,
                "lam_diff": lam_h - lam_a,
                "pois_home": p[0],
                "pois_draw": p[1],
                "pois_away": p[2],
                "att_home": h.att,
                "def_home": h.def_,
                "att_away": a.att,
                "def_away": a.def_,
                "league_mu_home": mu_h,
                "league_mu_away": mu_a,
                "league_draw_hist": dr / n,
                "league_elo": _mean(peers, 1500.0),
                **_side(h, "home", date, season, lg),
                **_side(a, "away", date, season, lg),
            }
            staged.append((h, a, t1, t2, season, s1, s2, lg, lam_h, lam_a, exp_h, exp_gd, diff))
        for h, a, t1, t2, season, s1, s2, lg, lam_h, lam_a, exp_h, exp_gd, diff in staged:
            score_h = 1.0 if s1 > s2 else 0.5 if s1 == s2 else 0.0
            mov = math.log(abs(s1 - s2) + 1) * 2.2 / (abs(diff) * 0.001 + 2.2) if s1 != s2 else 1.0
            h.resid.append((score_h - exp_h, a.elo))
            a.resid.append(((1 - score_h) - (1 - exp_h), h.elo))
            h.elo_hist.append(h.elo)
            a.elo_hist.append(a.elo)
            delta = ELO_K * mov * (score_h - exp_h)
            h.elo += delta
            a.elo -= delta
            h.att += POIS_LR * (s1 - lam_h)
            a.def_ += POIS_LR * (s1 - lam_h)
            a.att += POIS_LR * (s2 - lam_a)
            h.def_ += POIS_LR * (s2 - lam_a)
            err = (s1 - s2) - exp_gd
            h.gd += GD_LR * err
            a.gd -= GD_LR * err
            for team, name in ((h, t1), (a, t2)):
                team.matches += 1
                team.season_matches += 1
                team.draw_ewma += 0.05 * ((1.0 if s1 == s2 else 0.0) - team.draw_ewma)
                team.dates.append(date)
                while team.dates and (date - team.dates[0]).days > CONGESTION_DAYS:
                    team.dates.popleft()
                team.leagues[season].add(lg)
                league_teams[lg].add(name)
            entry = league[lg]
            entry[0] += 1
            entry[1] += s1
            entry[2] += s2
            entry[3] += 1 if s1 == s2 else 0
    return _frame(records, df)


def build_venue(df: pd.DataFrame) -> pd.DataFrame:
    """Return Poisson ratings split by venue."""
    state: dict[str, list] = defaultdict(lambda: [0.0] * 4)  # att/def home, att/def away
    league: dict[str, list] = defaultdict(lambda: [20.0, 30.0, 23.8])
    records: dict = {}
    for _date, games in _days(df):
        staged = []
        for index, t1, t2, _season, s1, s2, lg in games:
            n, hg, ag = league[lg]
            h, a = state[t1], state[t2]
            lh = hg / n * math.exp(h[0] + a[3])
            la = ag / n * math.exp(a[2] + h[1])
            p = _poisson_probs(lh, la)
            records[index] = {
                "lam_home_venue": lh,
                "lam_away_venue": la,
                "pois_home_venue": p[0],
                "pois_draw_venue": p[1],
                "pois_away_venue": p[2],
                "venue_att_home": h[0],
                "venue_def_home": h[1],
                "venue_att_away": a[2],
                "venue_def_away": a[3],
            }
            staged.append((t1, t2, s1, s2, lg, lh, la))
        for t1, t2, s1, s2, lg, lh, la in staged:
            h, a = state[t1], state[t2]
            h[0] += VENUE_LR * (s1 - lh)
            a[3] += VENUE_LR * (s1 - lh)
            a[2] += VENUE_LR * (s2 - la)
            h[1] += VENUE_LR * (s2 - la)
            entry = league[lg]
            entry[0] += 1
            entry[1] += s1
            entry[2] += s2
    return _frame(records, df)


def _points(gf: float, ga: float) -> int:
    return 3 if gf > ga else 1 if gf == ga else 0


def build_table(df: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Return league table state, goal residuals and head-to-head."""
    table: dict[tuple, dict] = defaultdict(dict)  # (league, season) -> team -> [pts, n, gd]
    h2h: dict[tuple, list] = defaultdict(lambda: [0.0, 0.0, 0])
    gres: dict[str, deque] = defaultdict(lambda: deque(maxlen=10))
    clean: dict[str, list] = defaultdict(lambda: [0.26, 0.26])
    records: dict = {}
    for _date, games in _days(df):
        for index, t1, t2, season, _s1, _s2, lg in games:
            tab = table[(lg, season)]
            ppgs = {t: (v[0] / v[1] if v[1] else 1.35) for t, v in tab.items()}

            def side(t: str, prefix: str, tab: dict = tab, ppgs: dict = ppgs) -> dict:
                pts, m, gd = tab.get(t, [0, 0, 0])
                ppg = pts / m if m else 1.35
                resid = list(gres[t])
                return {
                    f"{prefix}_table_pct": (
                        sum(1 for x in ppgs.values() if x < ppg) / len(ppgs) if ppgs else 0.5
                    ),
                    f"{prefix}_pts_behind": max(v[0] for v in tab.values()) - pts if tab else 0,
                    f"{prefix}_pts_above_bottom": (
                        pts - min(v[0] for v in tab.values()) if tab else 0
                    ),
                    f"{prefix}_gd_per_match": gd / m if m else 0.0,
                    f"{prefix}_gf_resid5": _mean([x[0] for x in resid[-5:]]),
                    f"{prefix}_ga_resid5": _mean([x[1] for x in resid[-5:]]),
                    f"{prefix}_gf_resid10": _mean([x[0] for x in resid]),
                    f"{prefix}_ga_resid10": _mean([x[1] for x in resid]),
                    f"{prefix}_clean_ewma": clean[t][0],
                    f"{prefix}_blank_ewma": clean[t][1],
                }

            key = tuple(sorted((t1, t2)))
            first, second, n = h2h[key]
            mine, theirs = (first, second) if key[0] == t1 else (second, first)
            records[index] = {
                **side(t1, "home"),
                **side(t2, "away"),
                "h2h_n": min(n, 10),
                "h2h_pts_diff": (mine - theirs) / n if n else 0.0,
            }
        for index, t1, t2, season, s1, s2, lg in games:
            tab = table[(lg, season)]
            for t, gf, ga in ((t1, s1, s2), (t2, s2, s1)):
                entry = tab.setdefault(t, [0, 0, 0])
                entry[0] += _points(gf, ga)
                entry[1] += 1
                entry[2] += gf - ga
                clean[t][0] += 0.07 * ((ga == 0) - clean[t][0])
                clean[t][1] += 0.07 * ((gf == 0) - clean[t][1])
            lh, la = base.loc[index, ["lam_home", "lam_away"]]
            gres[t1].append((s1 - lh, s2 - la))
            gres[t2].append((s2 - la, s1 - lh))
            key = tuple(sorted((t1, t2)))
            entry = h2h[key]
            p1, p2 = _points(s1, s2), _points(s2, s1)
            entry[0] += p1 if key[0] == t1 else p2
            entry[1] += p2 if key[0] == t1 else p1
            entry[2] += 1
    return _frame(records, df)


@dataclass
class _XgTeam:
    recent: deque = field(default_factory=lambda: deque(maxlen=10))
    n: int = 0
    att: float = 0.0
    def_: float = 0.0


def build_xg(df: pd.DataFrame) -> pd.DataFrame:
    """Return Poisson ratings from past xG, plus coverage.

    Ratings update only when xG exists, so uncovered teams stay at the
    league average and the coverage features say so.
    """
    teams: dict[str, _XgTeam] = defaultdict(_XgTeam)
    league: dict[str, list] = defaultdict(lambda: [20.0, 30.0, 23.8, 20.0])
    records: dict = {}
    columns = ("team1", "team2", "league", "xg1", "xg2")
    for _date, games in _days(df, columns):
        staged = []
        for index, t1, t2, lg, x1, x2 in games:
            h, a = teams[t1], teams[t2]
            xn, xhg, xag, gn = league[lg]
            lh = xhg / xn * math.exp(h.att + a.def_)
            la = xag / xn * math.exp(a.att + h.def_)
            p = _poisson_probs(lh, la)
            cov_h = _mean(list(h.recent))
            cov_a = _mean(list(a.recent))
            records[index] = {
                "xlam_home": lh,
                "xlam_away": la,
                "xlam_total": lh + la,
                "xlam_diff": lh - la,
                "xpois_home": p[0],
                "xpois_draw": p[1],
                "xpois_away": p[2],
                "xatt_home": h.att,
                "xdef_home": h.def_,
                "xatt_away": a.att,
                "xdef_away": a.def_,
                "home_xg_n": min(h.n, 50),
                "home_xg_cov10": cov_h,
                "away_xg_n": min(a.n, 50),
                "away_xg_cov10": cov_a,
                "league_xg_cov": (xn - 20.0) / (gn - 20.0) if gn > LEAGUE_PRIOR_N else 0.0,
                "both_xg_cov": min(cov_h, cov_a),
            }
            staged.append((h, a, lg, x1, x2, lh, la))
        for h, a, lg, x1, x2, lh, la in staged:
            has = pd.notna(x1) and pd.notna(x2)
            entry = league[lg]
            entry[3] += 1
            h.recent.append(1.0 if has else 0.0)
            a.recent.append(1.0 if has else 0.0)
            if not has:
                continue
            entry[0] += 1
            entry[1] += x1
            entry[2] += x2
            h.att += XG_LR * (x1 - lh)
            a.def_ += XG_LR * (x1 - lh)
            a.att += XG_LR * (x2 - la)
            h.def_ += XG_LR * (x2 - la)
            h.n += 1
            a.n += 1
    return _frame(records, df)
