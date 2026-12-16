# spi-benchmark

Do today's foundation models, in default mode with minimal setup and
minimal information, match FiveThirtyEight's SPI, a hand-crafted soccer
model refined over years?

Short answer: on log loss, yes, statistically they tie. On every other
metric, SPI still wins, by a small margin.

## Method

- SPI probabilities are the yardstick only, never an input.
- Every model gets the same features: rolling aggregates of past
  results (form over the last 5 and 10 matches, attack and defense
  relative to the league average, league base rates, venue form, rest
  days), built with a strict date cutoff. No leakage, no SPI columns,
  no team or league names, no dates, so decision models cannot recall
  matches from training.
- One date cut: train before 2022-08-01, test from 2022-08-01
  (11,002 matches). All models below are scored on the full test set.
- Feature set was selected on the 2021-22 season and evaluated once on
  the test set. Every model saves its raw probabilities in `results/`.

## Results

Test set, 11,002 matches. The last column is the log loss difference
against SPI with a paired bootstrap 95% confidence interval: negative
is better than SPI, and an interval containing zero is a tie.

| model | log loss | Brier | RPS | accuracy | log loss vs SPI |
|---|---|---|---|---|---|
| SPI | 1.0318 | 0.5998 | 0.2056 | 0.5044 | |
| TabPFN | 1.0224 | 0.6132 | 0.2120 | 0.4891 | -0.009 [-0.029, +0.008] |
| TabICL | 1.0347 | 0.6213 | 0.2158 | 0.4821 | +0.003 [-0.017, +0.021] |
| Gemini Decision | 1.0441 | 0.6270 | 0.2182 | 0.4719 | +0.012 [-0.009, +0.030] |
| Perpetual (control) | 1.1192 | 0.6621 | 0.2314 | 0.4642 | +0.088 [+0.065, +0.109] |
| Jev | 1.2487 | 0.7044 | 0.2535 | 0.4536 | +0.217 [+0.191, +0.240] |

TabPFN runs via the Prior Labs API on the full train set. TabICL ran
locally with phase 1 features and a 10,000-row context cap (hardware
limit). The decision models answered one call per match, zero-shot,
from the numeric features alone. Perpetual is the control: a classic
gradient boosting machine with no hyperparameters, on the same
features, at its documented budget of 1.0.

## What the numbers say

1. **Log loss is a tie at the top.** TabPFN, TabICL and Gemini Decision
   are statistically indistinguishable from SPI. TabPFN has the best
   point estimate, but its interval includes zero, so this benchmark
   does not establish that it beats SPI.
2. **SPI still wins Brier, RPS and accuracy against every model.**
   The remaining gap is not explained by calibration (next point).
3. **Calibration is not the gap for the leaders.** One temperature per
   model, fitted on the 2021-22 season and applied to the test set,
   moves TabPFN from 1.0224 to 1.0225 and Gemini from 1.0441 to 1.0420.
   Both were already calibrated. For Jev (temperature 4.8) and
   Perpetual (2.8), overconfidence was most of the deficit: they
   improve to 1.0635 and 1.0420, still behind SPI.
4. **The features alone do not explain the result.** The control, a
   strong classic GBM on identical features, is clearly worse than
   SPI (+0.088, interval excludes zero) and far behind TabPFN on the
   same inputs. The foundation models extract more from the same
   minimal information.

## Limitations

- SPI was built with richer inputs (player data, transfer values)
  that this benchmark deliberately withholds from the challengers.
- TabICL's context cap and phase 1 features understate it somewhat.
- Perpetual at its constructor default barely trains (log loss
  1.3543); the control uses budget 1.0, the setting its documentation
  recommends once features are ready, still with no tuning.
- Decision model features are rounded to two decimals in the JSON
  state. Total decision cost across every run in this project was
  well under one US dollar.

## Run

```bash
uv sync
uv run python -m spi_bench.baseline
uv run python -m spi_bench.tabular
uv run python -m spi_bench.tabpfn_api
uv run python -m spi_bench.perpetual
uv run python -m spi_bench.decisions --model google/gemini-decision-1
uv run python -m spi_bench.calibration
uv run pytest
```

TabPFN needs `TABPFN_TOKEN`, the decision models `OPENROUTER_API_KEY`.
Decision API responses are cached in `results/cache/`, so re-runs cost
nothing. The decision rows in the table score the full test set;
`spi_bench.decisions` defaults to a 1,000-match sample for cheap
iteration and accepts `--sample 11002` for the full run.

## Data

`spi_matches` from FiveThirtyEight (archived), downloaded once into
`data/`:

https://web.archive.org/web/20230615000000id_/https://projects.fivethirtyeight.com/soccer-api/club/spi_matches.csv

Post-match columns are leakage: used only to build the target and the
rolling form, never as pre-match inputs beyond past results.
