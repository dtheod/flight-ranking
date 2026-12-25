# Results

What the project has found so far. For how to run anything, see the [README](README.md).

All numbers are on a 10% sample of the training data. "Validation" is September 2024 and "holdout" is October 2024 (see [Data and splits](README.md#data-and-splits)). The metric is **HitRate@3**: the share of searches whose booked option is ranked in the top 3. Only searches with more than 10 options count.

## Current model

The current model averages 3 LightGBM LambdaRank models trained with different seeds, on 63 features.

| Model | HitRate@3 validation | HitRate@3 holdout |
|---|---|---|
| Random order | ≈ 0.07 | |
| Shortest, then cheapest (best simple rule) | ≈ 0.31 | |
| LambdaRank, 62 features, 300 rounds (starting model) | 0.408 | 0.450 |
| After agent-model-tuner (current `src/train_model.py`) | **0.429** | **0.478** |

The tuning gain is statistically significant on both splits. These are 95% paired bootstrap intervals over searches:
- validation: +0.021 [+0.008, +0.035]
- holdout: +0.016 [+0.001, +0.030]

Retraining the same model with a different seed moves the score by about ±0.01, so smaller differences are noise. The holdout values of 0.465 to 0.478 reached after tuning sit within that noise. A fair estimate for October is about 0.47.

The tuner kept step 3 because HitRate@3 moved from 0.4076 to 0.4095. That step, and the feature-group effects described below, have not been re-tested here with a paired test: the competition data is not in git. After `make all`, `make compare` writes per-search HitRate@3 and reports LambdaRank against "shortest, then cheapest" and the ensemble seeds, with a paired bootstrap 95% interval and a paired randomization p-value. Those real-data numbers are not filled in on this page until that command is run.

![All ranking metrics of the current model against the cutoff k: September solid, October dashed](results/metrics.png)

*All ranking metrics of the current model at k = 1, 3, 5 and 10. Solid lines are September (validation) and dashed lines are October (holdout). All lines meet at k = 1 because, with one booked option per search, every metric at k = 1 is the same number.*

`make all` rewrites the chart and the metrics after every training run, in [results/](results/):
- [results/README.md](results/README.md): a table of HitRate, NDCG and Precision at 3 and 10.
- [results/metrics.json](results/metrics.json): every metric, with the model's settings and its MLflow run.

The table above is written by hand, so update it when the model changes.

## Exploration

[experiments/01_data_exploration.ipynb](experiments/01_data_exploration.ipynb) studies the full data and the sample:
- The train/test split is by time.
- Search sizes are very skewed, with a median of 50 options.
- Travellers choose direct flights about 97% of the time and economy cabins about 97% of the time.
- Policy-compliant options are strongly preferred.
- The booked option is usually short and cheap, but not always the cheapest.
- Many rows are different fares for the same itinerary.
- The provider's row order carries signal.

## Features

[src/features.py](src/features.py) builds 62 features in five groups:

| Group | Features | Contents |
|---|---|---|
| `base` | 37 | price, durations, stops, cabin, times, lead time, baggage, policy flag, fare rules, traveller flags |
| `relative` | 11 | price and duration position within the search |
| `itinerary` | 5 | fares per itinerary, fare rank, premium over the itinerary's cheapest fare |
| `history` | 7 | traveller and company past choices, using only earlier searches |
| `row_order` | 2 | position in the provider's list |

[experiments/03_feature_engineering.ipynb](experiments/03_feature_engineering.ipynb) checks the features and runs a group ablation, scored on October:
- LambdaRank on `base` alone reaches about 0.47, well above the best simple rule (0.31).
- The other groups each change the score by less than the seed noise on this sample.
- History covers only about 20% of searches here, so its value needs the full data.
- `make compare` is the paired test for these small gaps; it needs the Kaggle data and a finished `make all`.

## Pointwise against LambdaRank

A side experiment (not in the repo) trains both on the same 62 features, with three seeds each and early stopping on September:

| Model | HitRate@3 holdout (mean of 3 seeds) |
|---|---|
| Pointwise (LightGBM binary) | 0.435 (seeds 0.426 to 0.443) |
| LambdaRank | 0.462 |

LambdaRank is ahead by 0.027, with a 95% paired bootstrap interval of [0.016, 0.039] over October searches. It also shows a symptom of the pointwise objective: its booking probabilities don't add up to one booking per search. Their per-search sums have a median of 0.87 and range from 0.29 to 1.72 (5th to 95th percentile).

## Tuning run of 2026-12-07

[agent-model-tuner](README.md#tuning-with-agent-model-tuner) tried 10 changes to `src/train_model.py`. Three were kept, each building on the previous one:

| Step | Change | HitRate@3 (val) | Result |
|---|---|---|---|
| 0 | starting model: 62 features, fixed 300 rounds | 0.4076 | baseline |
| 1–2 | carrier as a categorical, plus search-size features | – | crashed (feature-name clash) |
| 3 | first-segment carrier (`carrier0`) as a LightGBM categorical (carriers with at least 200 training rows), plus the carrier's share of the search | 0.4095 | kept |
| 4 | train only on searches with more than 10 options | 0.4053 | discarded |
| 5 | within-search percentile rank of every `base` feature | 0.4025 | discarded |
| 6 | choose the number of rounds by early stopping on the latest 15% of train searches (NDCG@3), then refit on all of train | 0.4166 | kept |
| 7 | traveller→carrier and company→carrier affinity features | 0.3992 | discarded |
| 8 | average the scores of 3 models trained with different seeds | 0.4288 | kept |
| 9 | blend in 3 `rank_xendcg` models | 0.3765 | discarded |
| 10 | search size and number of itineraries per search | 0.4227 | discarded |

On the holdout, the best model (step 8) scored 0.4654, against 0.4498 for the baseline, so the gain carried over. The run's full report is `tuner_runs/20261207-135759/report.md`, and the best file is in `best/train_model.py`.

**Follow-up fixes after the run** (now in `src/train_model.py`):
- Every seed's model is saved, not just one, so that MLflow can log the whole ensemble.
- A carrier-share column that duplicated an existing feature was dropped.

These fixes give the current 0.429 validation and 0.478 holdout. The holdout rise from 0.465 comes from LightGBM's random column sampling (`feature_fraction`) and is within seed noise. The score didn't rise because a column was removed.

## Next steps

- Train and validate on the full data. History features can only show their value there, since about 65% of test searches come from a known traveller.
- Build a submission for the unlabelled test set.
