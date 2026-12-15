# spi-benchmark

Do today's foundation models, in default mode with minimal setup and
minimal information, match FiveThirtyEight's SPI, a hand-crafted model
refined over years?

Design:

- SPI probabilities are the yardstick only, never an input.
- Every arm gets the same feature vector: rolling form from past results
  (last 5 matches, home/away season points), built with a strict date
  cutoff, no leakage. No SPI columns, no team or league names, no dates,
  so decision models cannot recall matches from training.
- One date cut: train before 2022-08-01, test from 2022-08-01
  (11,002 matches). Decision models are evaluated on a stratified
  1,000-match sample of the same test set.
- Every arm saves its raw probabilities next to its metrics.

## Phase 1 results

Test set, 11,002 matches:

| model | log loss | Brier | RPS | accuracy |
|---|---|---|---|---|
| SPI | 1.0318 | 0.5998 | 0.2056 | 0.5044 |
| TabPFN (API, full train) | 1.0299 | 0.6182 | 0.2143 | 0.4843 |
| TabICL (local, 10k train cap) | 1.0347 | 0.6213 | 0.2158 | 0.4821 |

Decision sample, 1,000 matches:

| model | log loss | Brier | RPS | accuracy |
|---|---|---|---|---|
| SPI | 0.9933 | 0.5936 | 0.2028 | 0.5180 |
| Gemini Decision | 1.0184 | 0.6100 | 0.2106 | 0.4990 |
| Jev | 1.2887 | 0.6959 | 0.2495 | 0.4660 |

## Run

```bash
uv sync
uv run python -m spi_bench.baseline
uv run python -m spi_bench.tabular
uv run python -m spi_bench.tabpfn_api
uv run python -m spi_bench.decisions --model google/gemini-decision-1
uv run pytest
```

TabPFN needs `TABPFN_TOKEN`, the decision models `OPENROUTER_API_KEY`.
Decision API responses are cached in `results/cache/`, so re-runs cost
nothing.

## Data

`spi_matches` from FiveThirtyEight (archived), downloaded once into
`data/`:

https://web.archive.org/web/20230615000000id_/https://projects.fivethirtyeight.com/soccer-api/club/spi_matches.csv

Post-match columns are leakage: used only to build the target and the
rolling form, never as pre-match inputs beyond past results.
