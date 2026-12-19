# spi-benchmark

Do today's foundation models, in default mode with minimal setup and
minimal information, match FiveThirtyEight's SPI, a hand-crafted soccer
model refined over years?

Short answer: no. They get close, and with proper team ratings they get
very close, but SPI still leads every minimal-setup model on every
metric. The closest follow-up, which adds past xG on top of those
ratings, ties SPI on log loss and edges it on accuracy while staying
behind on Brier and RPS.

## Correction (2026-12-19)

An earlier version of this report said TabPFN, TabICL and Gemini
Decision statistically tied SPI on log loss. That conclusion was an
artifact of the dataset, and it does not hold.

Fifty knockout matches in the test set carry `probtie = 0`, because for
those matches SPI published probabilities of advancement, not of the
90-minute result. Ten of them drew. Each draw took the maximum clipped
log loss, which inflated SPI's log loss by 0.029 while the challengers,
which never predict exactly zero, barely moved. Brier, RPS and accuracy
hardly feel those ten matches, and they had SPI ahead all along.

The tables below use the clean test set, with those 50 matches removed.
The full-set numbers appear once, as a note, so the size of the artifact
stays visible.

## Method

- SPI probabilities are the yardstick only, never an input.
- Every model in the main comparison gets the same features: rolling
  aggregates of past results (form over the last 5 and 10 matches,
  attack and defense relative to the league average, league base rates,
  venue form, rest days), built with a strict date cutoff. No leakage,
  no SPI columns, no team or league names, no dates, so decision models
  cannot recall matches from training.
- One date cut: train before 2022-08-01, test from 2022-08-01. The test
  set has 11,002 matches, 10,952 after removing the knockout artifact.
- Feature sets were selected on the 2021-22 season and evaluated once on
  the test set. Every model saves its raw probabilities in `results/`.

## Results

Clean test set, 10,952 matches. The last column is the log loss
difference against SPI with a paired bootstrap 95% confidence interval:
positive means worse than SPI.

| model | log loss | Brier | RPS | accuracy | log loss vs SPI |
|---|---|---|---|---|---|
| SPI | 1.0028 | 0.5997 | 0.2056 | 0.5041 | |
| TabPFN | 1.0227 | 0.6134 | 0.2120 | 0.4889 | +0.020 [+0.016, +0.024] |
| TabICL | 1.0350 | 0.6215 | 0.2159 | 0.4816 | +0.032 [+0.027, +0.037] |
| Gemini Decision 1 | 1.0444 | 0.6273 | 0.2183 | 0.4715 | +0.042 [+0.036, +0.047] |
| Perpetual (control) | 1.1198 | 0.6624 | 0.2314 | 0.4641 | +0.117 [+0.106, +0.128] |
| Jev | 1.2494 | 0.7048 | 0.2536 | 0.4533 | +0.247 [+0.231, +0.262] |

TabPFN runs via the Prior Labs API on the full train set, and it was
TabPFN-4 throughout. An earlier version of this report didn't name a
version, because the client doesn't report which checkpoint it serves.
We checked it directly in round 2: requesting TabPFN-4 explicitly
returned probabilities identical to the default in all three validation
seasons, maximum difference 0.0, and the Prior Labs docs say the API
has served TabPFN-4 by default since client 0.11.0, while this repo
pins 0.11.5. Version 3 scored 0.0042 worse in aggregate, so the
generation change had already been collected. TabICL ran locally with
phase 1 features and a 10,000-row context cap (hardware limit). The
decision models answered
one call per match, zero-shot, from the numeric features alone.
Perpetual is the control: a classic gradient boosting machine with no
hyperparameters, on the same features, at its documented budget of 1.0.

On the full 11,002 matches, SPI scores 1.0318 and TabPFN 1.0224. That
apparent TabPFN lead is the ten knockout draws, not match-by-match
superiority.

## What the numbers say

1. **SPI wins every metric against every minimal-setup model.** The
   closest challenger, TabPFN, trails by 0.020 of log loss, and the
   interval is nowhere near zero. The gap is small, but it is real.
2. **Calibration is not the gap for the leaders.** One temperature per
   model, fitted on the 2021-22 season and applied to the test set,
   barely moves TabPFN (temperature 1.006) or Gemini (1.508). Both were
   already calibrated, and this finding survives the cleaning, since
   the artifact lived in SPI's column, not in theirs. For Jev
   (temperature 4.8) and Perpetual (2.8), overconfidence was most of the
   deficit, and recalibration still leaves them well behind.
3. **The features alone do not explain the foundation models.** The
   control, a strong classic GBM on identical features, trails SPI by
   0.117 and sits far behind TabPFN on the same inputs.

## Follow-up: how close can ratings and past xG get?

The main comparison deliberately withheld any notion of team strength.
A follow-up asked what happens when the model gets proper ratings built
from the same dataset, with no external data and no SPI-derived
columns. A second arm then added past xG on top of those ratings.

The ratings arm adds Elo with home advantage and margin of victory,
Poisson-style attack and defense ratings, schedule-adjusted form, table
state and similar extras, 98 features in total, all computed from past
results with the same strict date cutoff. The set was selected on the
2021-22 validation season and evaluated on the test set once.

| model | log loss | Brier | RPS | accuracy | log loss vs SPI |
|---|---|---|---|---|---|
| SPI | 1.0028 | 0.5997 | 0.2056 | 0.5041 | |
| TabPFN with own ratings | 1.0067 | 0.6022 | 0.2069 | 0.5035 | +0.0038 [+0.0012, +0.0065] |
| Ratings plus past xG | 1.0042 | 0.6006 | 0.2061 | 0.5079 | +0.0014 [-0.0011, +0.0039] |

Ratings closed most of the deficit, from +0.020 to +0.0038, and nearly
tied accuracy. The interval is narrow because the two models agree
closely match by match, so the remaining gap is well measured: against
that arm, SPI still leads on all four metrics.

Past xG bought a genuine statistical tie, not a win. The xG arm adds
Poisson-style ratings updated from `xg1` and `xg2` in earlier matches,
115 features in total. Its log loss interval against SPI includes
zero, so neither a win nor a loss can be claimed. Against the ratings
arm, which is the comparison that says whether xG itself earned
anything, the gain is -0.0024 [-0.0039, -0.0008]: real, and small.
Accuracy moved ahead of SPI, 0.5079 against 0.5041, while Brier and
RPS stayed behind. The model picks the right outcome more often and
still calibrates a touch worse. On the full 11,002 matches the arm
scores 1.0040 against SPI's 1.0318, which is the knockout artifact
talking again, not superiority.

Only xG from earlier dates enters, under the same strict cutoff, and a
guard check corrupts all xG from a date onward and confirms that no
feature on or before that date moves. Current-match xG would be
leakage; past xG is ordinary pre-match information, of the same kind as
the past goals the main comparison already uses. It was excluded
earlier for experimental purity, since it comes from event data SPI
also had, not because it leaks. `adj_score` stayed out entirely, as
did every SPI-derived column, and `nsxg` was tested on validation and
didn't win. Eight variants were selected on the 2021-22 season, where
the winner made 1.0163 on the clean set against SPI's 1.0170, then the
set was frozen and the test run once.

Coverage is the arm's weak point. Only 55.6% of matches have xG, in
validation and test alike, and the absence is nearly binary by league.
The xG ratings update only when xG exists, uncovered teams stay at the
league average, coverage features tell the model so, and imputation
used train-period means. The gain didn't concentrate where you would
expect: -0.0026 where both teams had coverage, -0.0022 elsewhere,
which suggests part of it comes from the coverage signal itself and
from partial coverage through European competitions.

What is missing still looks like information rather than modeling. SPI
had squad and player data; these arms had past scorelines, and then
past xG on top.

Gemini Decision 2 told the same story from the other side. It ran only
on the 1,000-match stratified sample (seed 42), 996 matches after
cleaning, where SPI scores 0.9955 with 0.516 accuracy. With the raw 27
features it scored 1.0276 (+0.032), basically unchanged from Decision
1. With a distilled state of Elo difference, expected goals, league
base rates and rest, it scored 1.0074 (+0.012, interval [-0.0003,
+0.024], accuracy 0.511). The representation mattered; the model
generation did not. At this sample size the interval touches zero, so
the distilled arm supports neither a tie nor a confident loss.

Result files for the follow-up arms, including raw probabilities, are
in `results/` (`tabpfn_ratings.json`, `tabpfn_ratings_xg.json`,
`google_gemini-decision-2_sample.json`). The ratings and xG exploration
code is not in this repo yet. It was written for exploration, it does
not pass the repo's lint and type checks, and landing it properly
deserves its own cleanup rather than a ride-along in a correction.

## Round 2: using TabPFN better didn't close the gap

The last round tried to close what remains by using the model better,
rather than by adding more features of the same kind. Nothing worked,
which is itself the finding: we weren't calling the API wrong.

Everything ran on rolling validation across 2019-20, 2020-21 and
2021-22, on the clean set, always training only on the past. The test
set wasn't touched again. The reference was the 115-feature arm above,
which made 1.0164, 1.0222 and 1.0163 in those seasons against SPI's
1.0158, 1.0213 and 1.0170. It already lives in a technical tie with
SPI outside the test set, which fits the +0.0014 we saw there.

Thinking mode was the main hope and it didn't deliver. At micro effort,
with the frozen features plus the date column, it moved log loss by
+0.0008, -0.0009 and +0.0006. The paired intervals exclude zero in all
three seasons, but the sign flips, and that's configuration noise
rather than signal, so larger efforts weren't worth the API budget.
Context curation didn't help either, because the full context is
already the best context: cutting old seasons, balancing leagues and
weighting by recency only removed information the ratings still use.
Pruning to 39 features hurt in all three seasons, so the collinear 115
aren't diluting anything that matters. Reformulating the target didn't
help, since predicting each side's goals and converting through
Poisson loses the calibration the classifier has for free, and
calibration learned from earlier seasons, global, per league or per
xG coverage, hurt in 2021-22. That's what you'd expect from a model
that comes out calibrated.

The only idea that gained anything consistently was averaging three
seeds, and the gain was 0.0001. That isn't a reason to reopen the test
set. An expected gain of 0.0001 against a hole of about 0.005 isn't a
hypothesis, it's an excuse to look again.

Prior Labs' Autofit wasn't usable here, for method reasons rather than
quality ones. Its agent runs only in Claude Code, time becomes a
single holdout instead of rolling multi-season validation, and its
transforms can't rebuild online ratings that update inside the
validation period.

So the model side is exhausted. TabPFN-4 was already the default,
Thinking didn't find a better configuration than its own, and the full
context with every feature beat every curation we tried. What remains
is information that isn't in this dataset, with squad data the only
lever we've identified at the right size. Numbers for every idea, per
season and pooled, are in `results/tabpfn_round2_usage.json`. The
per-arm validation probabilities and exploration scripts aren't in this
repo, for the same reason the ratings code isn't.

## Limitations

- SPI was built with richer inputs (player data, transfer values) that
  this benchmark deliberately withholds from the challengers. About
  0.005 of log loss still separates the past-xG arm from passing SPI
  with confidence, and squad data is the only lever we've identified
  at that size. That's a statement about where the information sits,
  not a promise that adding it would close the gap.
- Past xG covers only 55.6% of matches, nearly binary by league, so
  that arm's number mixes a real xG signal with a coverage signal.
- Removing the 50 knockout matches is the cleanest fix available, but
  it does mean the test set no longer covers those competitions. A
  declared probability clip would be an alternative; it would not
  change the ordering.
- TabICL's context cap and phase 1 features understate it somewhat.
- Perpetual at its constructor default barely trains (log loss 1.3543
  on the full set); the control uses budget 1.0, the setting its
  documentation recommends once features are ready, still with no
  tuning.
- Decision model features are rounded to two decimals in the JSON
  state, and Gemini Decision 2 covers a sample, not the full test set.
  Total decision cost across every run in this project was well under
  one US dollar.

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
nothing. The decision rows in the main table score the full test set;
`spi_bench.decisions` defaults to a 1,000-match sample for cheap
iteration and accepts `--sample 11002` for the full run. Note that
`spi_bench.calibration` still scores the full test set, so its SPI row
and its differences against SPI carry the knockout artifact described
above; the temperatures themselves do not.

## Data

`spi_matches` from FiveThirtyEight (archived), downloaded once into
`data/`:

https://web.archive.org/web/20230615000000id_/https://projects.fivethirtyeight.com/soccer-api/club/spi_matches.csv

Post-match columns are leakage for the match they belong to. They enter
only through earlier dates: the target, the rolling form, and, in one
follow-up arm, past xG. No arm ever sees a match's own score or xG, and
same-date matches never see each other.
