"""Decision models (Jev, Gemini Decision) via the OpenRouter decisions API."""

import argparse
import json
import os
from typing import TYPE_CHECKING

import httpx
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

from spi_bench.data import RESULTS_DIR, ROOT, load_matches, spi_probs, split
from spi_bench.features import FEATURES, build_features
from spi_bench.metrics import evaluate

API_URL = "https://openrouter.ai/api/alpha/decisions"
MODELS = ("typesafe/jev-1.14", "google/gemini-decision-1")
QUESTION_ID = "outcome"
OPTIONS = ("home", "draw", "away")
OPTION_DESCRIPTIONS = {
    "home": "the home team wins the match",
    "draw": "the match ends in a draw",
    "away": "the away team wins the match",
}
INSTRUCTIONS = (
    "Predict the result of a soccer match from recent form statistics. "
    "ppg5, gf5 and ga5 are points, goals scored and goals conceded per game "
    "over each team's last 5 matches; ppg10 is points per game over the "
    "last 10. attack10 and defense10 are goals scored and conceded per "
    "game over the last 10, divided by the league's average goals per "
    "game. league_home_win_rate, league_draw_rate and league_avg_goals "
    "describe the league so far this season. home_home_ppg5 is the home "
    "team's points per game in its last 5 home matches, away_away_ppg5 "
    "the away team's in its last 5 away matches. rest_days are days since "
    "each team's previous match. form_delta is last-5 points per game "
    "minus the team's season average. The _diff fields are home minus "
    "away. Return calibrated probabilities: avoid 0 or 1 unless an "
    "outcome is nearly certain."
)
CACHE_DIR = RESULTS_DIR / "cache"
TIMEOUT = 60


def build_state(row: pd.Series) -> dict[str, float]:
    """Return the form features of one match as a JSON-ready state."""
    return {name: round(float(row[name]), 2) for name in FEATURES}


def build_payload(model: str, state: dict[str, float]) -> dict[str, object]:
    """Return one decisions request with a single Choice question."""
    return {
        "model": model,
        "state": state,
        "questions": {
            QUESTION_ID: {
                "type": "choice",
                "instructions": INSTRUCTIONS,
                "criteria": OPTION_DESCRIPTIONS,
            },
        },
    }


def _find_probabilities(node: object) -> dict[str, float]:
    if isinstance(node, dict):
        probs = node.get("probabilities")
        if (
            isinstance(probs, dict)
            and all(opt in probs for opt in OPTIONS)
            and all(isinstance(probs[opt], (int, float)) for opt in OPTIONS)
        ):
            return {opt: float(probs[opt]) for opt in OPTIONS}
        for value in node.values():
            try:
                return _find_probabilities(value)
            except ValueError:
                continue
    if isinstance(node, list):
        for item in node:
            try:
                return _find_probabilities(item)
            except ValueError:
                continue
    msg = "no probabilities for the outcome options found in response"
    raise ValueError(msg)


def parse_probabilities(response: Mapping[str, object]) -> np.ndarray:
    """Extract normalized [home, draw, away] probabilities from a response."""
    probs = _find_probabilities(response)
    values = np.array([float(probs[opt]) for opt in OPTIONS], dtype=float)
    total = values.sum()
    if total <= 0:
        msg = f"probabilities sum to {total}, expected a positive total"
        raise ValueError(msg)
    return values / total


def cache_path(model: str) -> Path:
    """Return the JSONL cache file for a model."""
    return CACHE_DIR / f"{model.replace('/', '_')}_form_v3.jsonl"


def load_cache(model: str) -> dict[str, dict[str, object]]:
    """Return cached raw responses keyed by match index."""
    path = cache_path(model)
    if not path.exists():
        return {}
    cached = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        cached[str(record["match_id"])] = record["response"]
    return cached


def append_cache(model: str, match_id: str, response: dict[str, object]) -> None:
    """Append one raw response to the model's cache file."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with cache_path(model).open("a") as handle:
        handle.write(json.dumps({"match_id": match_id, "response": response}) + "\n")


def fetch(model: str, state: dict[str, float], api_key: str) -> dict[str, object]:
    """Call the decisions endpoint for one match and return the raw response."""
    last_error: Exception = RuntimeError("no attempt made")
    for _ in range(3):
        try:
            response = httpx.post(
                API_URL,
                json=build_payload(model, state),
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=TIMEOUT,
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            last_error = error
        else:
            result: dict[str, object] = response.json()
            return result
    raise last_error


def stratified_sample(test: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Return n test matches, stratified by outcome with largest remainders."""
    if n >= len(test):
        return test
    counts = test["y"].value_counts().sort_index()
    quotas = counts / len(test) * n
    seats = quotas.astype(int)
    order = (quotas - seats).sort_values(ascending=False)
    for label in order.index[: n - int(seats.sum())]:
        seats.loc[label] += 1
    parts = [
        group.sample(n=int(seats.loc[label]), random_state=seed)
        for label, group in test.groupby("y")
    ]
    return pd.concat(parts).sample(frac=1, random_state=seed)


def api_key() -> str:
    """Return OPENROUTER_API_KEY from the environment or the project .env."""
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if key:
        return key
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                return line.partition("=")[2].strip()
    return ""


def main(argv: list[str] | None = None) -> None:
    """Score a stratified test sample with one decision model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default=MODELS[0])
    parser.add_argument("--sample", type=int, default=1000)
    args = parser.parse_args(argv)

    key = api_key()
    matches = load_matches()
    features = build_features(matches)
    _, test = split(matches)
    sample = stratified_sample(test, args.sample)
    cached = load_cache(args.model)
    probs = []
    for match_id, _row in sample.iterrows():
        response = cached.get(str(match_id))
        if response is None:
            if not key:
                msg = "OPENROUTER_API_KEY is not set and the cache is incomplete"
                raise RuntimeError(msg)
            response = fetch(args.model, build_state(features.loc[match_id]), key)
            append_cache(args.model, str(match_id), response)
        probs.append(parse_probabilities(response))

    y = sample["y"].to_numpy()
    prob_array = np.array(probs)
    slug = args.model.replace("/", "_")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(RESULTS_DIR / f"{slug}_probs.npy", prob_array)
    out = {
        "model": args.model,
        "n": len(sample),
        "instructions": INSTRUCTIONS,
        "sample_ids": [int(i) for i in sample.index],
        "metrics": evaluate(y, prob_array),
        "spi_metrics": evaluate(y, spi_probs(sample)),
    }
    (RESULTS_DIR / f"{slug}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
