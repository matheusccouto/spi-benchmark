"""Baselines: Perpetual on the same 115 features, Gemini Decision 2 from cache.

Perpetual reruns locally. Gemini never calls an API here; the module
scores the saved record in ``results/gemini_decision2_distilled.jsonl``,
which holds the exact state sent for each match and the raw response.
"""

import json
from typing import TYPE_CHECKING

import numpy as np
from perpetual import PerpetualBooster

from spi_bench.data import RESULTS_DIR, clean_mask, load_matches, spi_probs, split
from spi_bench.features import build_all
from spi_bench.metrics import bootstrap_ci, evaluate

if TYPE_CHECKING:
    import pandas as pd

GEMINI_MODEL = "google/gemini-decision-2 (served as google/gemini-decision-2-20261215)"
GEMINI_INSTRUCTIONS = (
    "Predict the result of a soccer match from summary team ratings built "
    "only from past results. elo_diff is the home team's Elo rating minus "
    "the away team's, with home advantage already included: 0 means the "
    "teams are evenly matched, +100 corresponds to roughly a 64% expected "
    "score for the home team counting a draw as half a win, +200 to "
    "roughly 76%, and negative values favor the away team by the same "
    "scale. expected_goals_home and expected_goals_away are the goals each "
    "team is expected to score, from online attack and defense ratings "
    "combined with the league's scoring level; a typical match is around "
    "1.45 for the home team and 1.12 for the away team. "
    "league_home_win_rate, league_draw_rate and league_avg_goals describe "
    "the league so far this season. home_rest_days and away_rest_days are "
    "days since each team's previous match, capped at 30. Soccer is "
    "low-scoring, so draws are common even when one team is clearly "
    "stronger. Return calibrated probabilities: avoid 0 or 1 unless an "
    "outcome is nearly certain."
)
GEMINI_OPTIONS = {
    "home": "the home team wins the match",
    "draw": "the match ends in a draw",
    "away": "the away team wins the match",
}


def perpetual_probs(matches: pd.DataFrame, features: pd.DataFrame) -> np.ndarray:
    """Fit PerpetualBooster on the train split and return test probabilities."""
    train, test = split(matches)
    model = PerpetualBooster(objective="LogLoss", budget=1.0)
    model.fit(features.loc[train.index].to_numpy(dtype=float), train["y"].to_numpy())
    raw = np.asarray(model.predict_proba(features.loc[test.index].to_numpy(dtype=float)))
    return raw[:, [list(model.classes_).index(label) for label in (0, 1, 2)]]


def gemini_record() -> tuple[list[int], np.ndarray]:
    """Return match ids and probabilities from the cached Gemini responses."""
    lines = (RESULTS_DIR / "gemini_decision2_distilled.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    probs = np.array(
        [
            [r["response"]["answers"]["outcome"]["probabilities"][opt] for opt in GEMINI_OPTIONS]
            for r in records
        ],
        dtype=float,
    )
    return [r["match_id"] for r in records], probs / probs.sum(axis=1, keepdims=True)


def _scored(y: np.ndarray, probs: np.ndarray, spi: np.ndarray) -> dict:
    return {**evaluate(y, probs), "log_loss_diff_vs_spi": bootstrap_ci(y, probs, spi)}


def main() -> None:
    """Run Perpetual, score the Gemini cache, and write results/baselines.json."""
    matches = load_matches()
    features = build_all(matches)
    _, test = split(matches)
    y, spi, clean = test["y"].to_numpy(), spi_probs(test), clean_mask(test)

    perpetual = perpetual_probs(matches, features)
    np.save(RESULTS_DIR / "perpetual_probs.npy", perpetual)

    ids, gemini = gemini_record()
    sample = matches.loc[ids]
    position = {mid: i for i, mid in enumerate(test.index)}
    rows = np.array([position[mid] for mid in ids])
    keep = clean_mask(sample)
    sy, sspi = y[rows][keep], spi[rows][keep]
    tabpfn = np.load(RESULTS_DIR / "tabpfn_probs.npy")[rows][keep]

    out = {
        "perpetual": {
            "model": "PerpetualBooster, objective LogLoss, budget 1.0, no tuning",
            "features": "the same frozen 115 features as TabPFN",
            "clean": {"n": int(clean.sum()), **_scored(y[clean], perpetual[clean], spi[clean])},
            "full": {"n": len(test), **evaluate(y, perpetual)},
        },
        "gemini_decision_2": {
            "model": GEMINI_MODEL,
            "sample": "1,000 test matches stratified by outcome, seed 42; 996 after cleaning",
            "state": "distilled: Elo difference, expected goals, league base rates, rest days",
            "instructions": GEMINI_INSTRUCTIONS,
            "options": GEMINI_OPTIONS,
            "record": "results/gemini_decision2_distilled.jsonl (state sent, raw response)",
            "clean_sample": {
                "n": int(keep.sum()),
                "spi": evaluate(sy, sspi),
                "tabpfn": _scored(sy, tabpfn, sspi),
                "gemini": _scored(sy, gemini[keep], sspi),
            },
        },
    }
    (RESULTS_DIR / "baselines.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
