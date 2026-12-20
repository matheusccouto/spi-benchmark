# spi-benchmark

Can TabPFN-4, given only the FiveThirtyEight match file and none of
SPI's own outputs, match SPI itself? Yes, statistically: it ties on
log loss, edges accuracy, and stays slightly behind on Brier and RPS.

## Result

Clean test set, 10,952 matches from 2022-08-01. The interval is a
paired bootstrap 95% confidence interval for the log loss difference.

| model | log loss | Brier | RPS | accuracy | log loss vs SPI |
|---|---|---|---|---|---|
| SPI | 1.0028 | 0.5997 | 0.2056 | 0.5041 | |
| TabPFN-4, own ratings + past xG | 1.0042 | 0.6006 | 0.2061 | 0.5079 | +0.0014 [-0.0011, +0.0039] |
| Perpetual (GBM), same 115 features | 1.1528 | 0.6629 | 0.2287 | 0.4809 | +0.1500 [+0.1375, +0.1633] |

TabPFN's interval includes zero, so neither a win nor a loss can be claimed.

"Clean" matters. Fifty knockout matches in the test set carry
`probtie = 0`, because SPI published probabilities of advancement
there, not of the 90-minute result. Ten drew, each took the maximum
clipped log loss, and SPI's log loss rose by 0.029 (1.0318 on the full
11,002, against TabPFN's 1.0040). That apparent TabPFN lead is the
artifact, not superiority, so those matches come out of the headline.

## Baselines

Perpetual is the classic gradient-boosting control, trained on exactly
the matrix TabPFN sees, at the documented budget of 1.0 (the constructor
default barely trains) and with no tuning. It lands far behind on every
metric. Much of the log loss gap is overconfidence: its average top
probability is 0.63 against TabPFN's 0.49, and it prices draws at 0.19
on average. The features alone don't explain TabPFN.

Gemini Decision 2 can't take 115 numeric features sensibly, so it ran on
a sample with a distilled state instead: Elo difference, expected goals,
league base rates and rest days, for 1,000 test matches stratified by
outcome (seed 42), 996 after cleaning. Its row isn't comparable to the
table above. The comparison that means something is all three models on
those same 996 matches:

| model, clean sample of 996 | log loss | Brier | RPS | accuracy | log loss vs SPI |
|---|---|---|---|---|---|
| SPI | 0.9955 | 0.5949 | 0.2030 | 0.5161 | |
| TabPFN-4, 115 features | 0.9925 | 0.5931 | 0.2024 | 0.5171 | -0.0030 [-0.0112, +0.0052] |
| Gemini Decision 2, distilled state | 1.0074 | 0.6014 | 0.2064 | 0.5110 | +0.0119 [+0.0003, +0.0241] |

A decision model judging eight numbers per match gets within about 0.012
of SPI, but the interval is wide at this sample size and TabPFN, which
trains on the past rather than judging one match at a time, stays ahead
of it. `results/gemini_decision2_distilled.jsonl` holds the exact state
sent for each match and the raw response; the prompt is in
`spi_bench/baselines.py`, which scores that record without calling an API.

## Method

- SPI is the yardstick only. No SPI-derived column and no `adj_score`
  enters the model, and neither do team or league names.
- 115 features, all from earlier dates: rolling form, Elo with home
  advantage and margin of victory, Poisson attack/defense ratings
  (overall, by venue, and from past xG), schedule-adjusted form,
  league table state, head-to-head, and xG coverage. Same-date matches
  never see each other. A test corrupts every score and xG from a date
  onward and confirms no feature on or before that date moves.
- Train before 2022-08-01 (55,907 matches), test after. Imputation uses
  train-period means. The feature set was selected on the 2021-22
  season (clean log loss 1.0163 against SPI's 1.0170), frozen, and the
  test set evaluated once.
- TabPFN-4 runs through the Prior Labs API at default settings.
  Requesting v4 explicitly returned probabilities identical to the
  default, so the version isn't a guess.

Past xG is ordinary pre-match information, of the same kind as past
goals; a match's own xG would be leakage and never enters. Coverage is
only 55.6% of matches, nearly binary by league, so xG ratings update
only when xG exists and coverage features say so. The number therefore
mixes a real xG signal with a coverage signal.

## What didn't close the rest

Rolling validation across 2019-20, 2020-21 and 2021-22, test untouched:
Thinking mode changed sign between seasons, context curation and
pruning to 39 features hurt, predicting goals lost the classifier's
calibration, and calibration learned from earlier seasons hurt too.
Averaging three seeds gained 0.0001. Details are in
`results/tabpfn_round2_usage.json`. The model side is exhausted; about
0.005 of log loss still separates this from passing SPI with
confidence, and squad data, which SPI had and this dataset doesn't, is
the only lever we've identified at that size.

Removing the knockout matches also means the test set no longer covers
those competitions. A declared probability clip would be an
alternative; it wouldn't change the ordering.

## Run

```bash
uv sync
TABPFN_TOKEN=... uv run python -m spi_bench.run
uv run python -m spi_bench.baselines  # Perpetual locally, Gemini from cache
uv run pytest
```

The run downloads the archived dataset if needed, saves raw test
probabilities to `results/tabpfn_probs.npy`, then writes
`results/result.json`.

Data: `spi_matches` from FiveThirtyEight (archived):
https://web.archive.org/web/20230615000000id_/https://projects.fivethirtyeight.com/soccer-api/club/spi_matches.csv
