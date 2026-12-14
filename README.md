# spi-benchmark

Benchmark foundation models against FiveThirtyEight's SPI club soccer
predictions. SPI's own probabilities (`prob1`/`probtie`/`prob2`) are the
baseline every arm is compared against, on the same matches.

Arms:

- `baseline`: SPI itself, test split (date >= 2022-08-01).
- `tabular`: TabICL on pre-match numeric features.
- `tabpfn_api`: TabPFN via the Prior Labs API, same features and split
  (needs `TABPFN_TOKEN`).
- `decisions`: Jev and Gemini Decision via the OpenRouter decisions
  endpoint, on a stratified sample of the test split (needs
  `OPENROUTER_API_KEY` in `.env` or the environment).

## Results

Test split, n = 11,002:

| model | log loss | Brier | RPS | accuracy |
|---|---|---|---|---|
| SPI (baseline) | 1.0318 | 0.5998 | 0.2056 | 0.5044 |
| TabICL | 1.0039 | 0.6003 | 0.2058 | 0.5038 |
| TabPFN (API) | 1.0034 | 0.5999 | 0.2056 | 0.5042 |

Stratified sample of the test split, n = 300 (SPI scored on the same 300):

| model | log loss | Brier | RPS | accuracy |
|---|---|---|---|---|
| SPI (baseline) | 0.9978 | 0.5970 | 0.2058 | 0.4800 |
| Jev 1.14 | 2.9651 | 0.7637 | 0.2812 | 0.4833 |
| Gemini Decision 1 | 1.0005 | 0.5978 | 0.2055 | 0.4767 |

The tabular models beat SPI on log loss and tie it elsewhere. Gemini
Decision ties SPI on every metric. Jev matches SPI on accuracy but its
probabilities are far too confident, which the log loss punishes.

## Run

```bash
uv sync
uv run python -m spi_bench.baseline
uv run python -m spi_bench.tabular
uv run python -m spi_bench.tabpfn_api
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
