# spi-benchmark

Benchmark foundation models against FiveThirtyEight's SPI club soccer
predictions. SPI's own probabilities (`prob1`/`probtie`/`prob2`) are the
baseline every arm is compared against, on the same matches.

Arms:

- `baseline`: SPI itself, test split (date >= 2022-08-01).
- `tabular`: TabICL on pre-match numeric features.
- `decisions`: Jev and Gemini Decision via the OpenRouter decisions
  endpoint, on a stratified sample of the test split (needs
  `OPENROUTER_API_KEY` in `.env` or the environment).

## Run

```bash
uv sync
uv run python -m spi_bench.baseline
uv run python -m spi_bench.tabular
uv run python -m spi_bench.decisions --model typesafe/jev-1.14 --sample 300
uv run pytest
```

Results land in `results/*.json`. Decision API responses are cached in
`results/cache/`, so re-runs cost nothing.

## Data

`spi_matches` from FiveThirtyEight, downloaded once into `data/` from the
Internet Archive snapshot (the original projects.fivethirtyeight.com link
is dead):

https://web.archive.org/web/20230615000000id_/https://projects.fivethirtyeight.com/soccer-api/club/spi_matches.csv

## Leakage

Only pre-match columns are features. Post-match columns (`score1`,
`score2`, `xg1`, `xg2`, `nsxg1`, `nsxg2`, `adj_score1`, `adj_score2`) are
used solely to build the target and are guarded by a test.
