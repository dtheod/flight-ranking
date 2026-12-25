# Flight Ranking Recommendation

Rank the flight options of a business traveller's search so that the option they actually book appears near the top.

Each row of the data is one flight option, and each search (`ranker_id`) has exactly one booked option (`selected = 1`). The metric is **HitRate@3**: the share of searches whose booked option is ranked in the top 3. Only searches with more than 10 options count.

The repo contains:
- a reproducible pipeline that goes from the raw data to features, a LightGBM LambdaRank model, scores, MLflow runs and a committed results summary, all with `make all`
- automated tuning of the training script with [agent-model-tuner](https://github.com/dtheod/agent-model-tuner), in which a Claude agent edits the script
- exploration and feature notebooks, in [experiments/](experiments/)

The current model ranks the booked option in the top 3 for **0.429** of September searches and **0.478** of October searches. The best simple rule ("shortest, then cheapest") reaches about 0.31. **[RESULTS.md](RESULTS.md)** has all the results: baselines, feature findings, pointwise against LambdaRank, and the tuning run. `make compare` reports paired HitRate@3 tests (bootstrap interval and randomization p-value) once predictions exist.

## Quick start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and Make.

```bash
make install    # once: uv sync with dev tools
# download the data into data/ (see Data and splits below)
make all        # data check -> sample -> features -> train -> MLflow -> scores -> results/
```

From scratch, `make all` takes about a minute. Each step only re-runs when one of its inputs has changed, so a second run with nothing changed only re-scores, in a few seconds. Run `make help` to list every target.

## Data and splits

The data is not in git: Kaggle competition data usually may not be redistributed, and the files are large (about 600 MB). To get it:

1. Sign in to Kaggle, open the FlightRank competition and accept its rules.
2. From its Data tab, download `train.parquet` and `test.parquet` (about 540 MB together; `sample_submission.parquet` is optional).
3. Put them in `data/`, so that you have `data/train.parquet` and `data/test.parquet`.

`make data` checks that both files are there; every other step needs them. `make sample` then keeps 10% of the searches, always with all of their options, in `data/sample/`: 10,553 of 105,539 searches and 1.75M rows. Everything else uses the sample. The test set has no labels, so the labelled sample is split by time:

| Split | Request dates | Searches | Scored searches (more than 10 options) | Use |
|---|---|---|---|---|
| train | before 2024-09-01 | 5,458 | 4,689 | fitting |
| val | September 2024 | 2,522 | 2,122 | comparing models and tuning |
| holdout | from 2024-10-01 | 2,573 | 2,123 | final check only, never shown to the tuner |

History features for a search only use choices made before its split starts, because later choices would not be known at prediction time.

## Running the pipeline

`make all` runs these steps in order. Each one can also be run on its own:

| Step | Target | Reads | Writes |
|---|---|---|---|
| 1. check the data | `make data` | | (fails with download instructions if `data/` is incomplete) |
| 2. sample | `make sample` | `data/*.parquet` | `data/sample/` |
| 3. features | `make features` | `data/sample/` | `outputs/features/` |
| 4. train | `make train` | `outputs/features/` | `outputs/models/`, `outputs/predictions/` |
| 5. track | `make track` | `outputs/` | a new MLflow run (validation metrics) |
| 6. score | `make score`, `make holdout` | `outputs/predictions/` | prints HitRate@3; adds holdout metrics to the MLflow run |
| 7. results | `make results` | `outputs/` | `results/` (committed) |

`make compare` is optional after training. It writes per-search HitRate@3 to `outputs/hits/` and prints, for LambdaRank against "shortest, then cheapest" and for each pair of ensemble seeds: the HitRate@3 difference, a paired bootstrap 95% interval, and a paired randomization p-value.

Other commands:

```bash
make mlflow     # MLflow UI at http://127.0.0.1:5000
make compare    # paired HitRate@3 tests vs the baseline and across seeds
make tune       # run agent-model-tuner (calls Claude; not part of make all)
make test       # pytest
make lint       # ruff check + format check
make clean      # delete outputs/ (keeps the sample, results/ and the MLflow runs)
```

### The code behind each step

| File | Role | Changed during tuning? |
|---|---|---|
| [scripts/make_sample.py](scripts/make_sample.py) | draws the 10% sample | no |
| [src/features.py](src/features.py) | feature definitions (62 features in five groups) | no |
| [src/data.py](src/data.py) | splits; writes `outputs/features/{train,val,holdout}.parquet`; `read_features()` | no |
| [src/train_model.py](src/train_model.py) | trains the ranker; writes `outputs/models/*.txt`, ensemble `outputs/predictions/{val,holdout}.parquet`, and per-seed `{val,holdout}_seed*.parquet` | **yes** |
| [src/score.py](src/score.py) | Precision@k, Recall@k, NDCG@k, HitRate@k (k = 1, 3, 5, 10); prints `hitrate_at_3` | no |
| [src/compare.py](src/compare.py) | per-search HitRate@3; paired bootstrap interval and randomization test | no |
| [src/track.py](src/track.py) | logs a run to MLflow | no |
| [src/results.py](src/results.py) | writes `results/`: metrics, chart and settings of the current model | no |

The features, splits and scorer are fixed so that models can be compared fairly; the training script is the only file that changes between experiments. Ties in the scorer are broken randomly with a fixed seed, so a model that gives every option the same score earns nothing.

### Paired HitRate@3 comparisons

A gain of a few thousandths on HitRate@3 can sit inside seed noise. `python -m src.compare val` (or `make compare`) therefore:

1. Scores each run with the same HitRate@3 definition as `src.score`: one value per search with more than 10 options, ties broken randomly with seed 0. The mean of those per-search values equals the printed `hitrate_at_3`.
2. Saves the per-search table to `outputs/hits/<split>.parquet`.
3. Reports, for LambdaRank against the "shortest, then cheapest" baseline and for every pair of saved seeds: the difference in HitRate@3, a paired bootstrap 95% interval over searches, and a two-sided paired randomization p-value.

The randomization test follows [ranx](https://github.com/AmenRa/ranx) Fisher's randomization: on each search the two runs' scores are swapped independently. ranx `hit_rate@3` is the same 0/1 hit when a search has one relevant option and scores have no ties. Two differences are intentional: this repo scores only searches with more than 10 options, and it breaks remaining ties with the scorer's random seed. ranx does not apply that filter and does not use that seed (equal scores keep an argsort order). Comparisons here always go through `src.score`, so they match the tuning metric.

Reproduce on real data (needs the Kaggle files in `data/`):

```bash
make all
make compare
```

Without those files the command exits and asks for the download. CI has no competition data; `tests/test_compare.py` checks the metric, the baseline order, the bootstrap interval and the randomization test on synthetic searches.

### Results files

`make results` writes [results/](results/), which is committed so the current model's numbers are visible without running anything:
- `metrics.json`: every metric for validation and holdout, plus the model's settings and MLflow run ID.
- `metrics.png`: all metrics against k in one chart.
- `README.md`: a summary table.

None of these files records when it was written, so re-running an unchanged model leaves them unchanged. [RESULTS.md](RESULTS.md) is the hand-written account of what the numbers mean.

## Tuning with agent-model-tuner

[agent-model-tuner](https://github.com/dtheod/agent-model-tuner) is a tool in which a Claude agent improves a training script step by step. Its settings are in [tune.yaml](tune.yaml):

- **Editable file:** `src/train_model.py`, the only file the agent may change. The features, splits and scorer stay fixed, so the agent cannot change how models are scored.
- **Run:** `make features`, then retrain, then log the candidate to MLflow (tagged `source=tuner`).
- **Score:** `python -m src.score val`, which reports HitRate@3 on September. Each step's change is kept if this score improves and discarded otherwise.
- **Holdout:** `python -m src.score holdout` is run only on the starting model and on the final best model, and the agent never sees it. If a validation gain doesn't show up on the holdout, the agent has overfitted to September.
- **Agent:** `claude-code` backend with `claude-opus-5-5`, 10 iterations, and a 600-second timeout for each command.
- **Instructions:** describe the task, the columns and the rules. The rules forbid reading validation or holdout labels and forbid using IDs as inputs. They also require deterministic training. They warn that differences below about 0.01 are noise, so the agent should favour changes with a clear rationale over parameter nudges.

To run it:

```bash
make tune                              # installs the tuner from GitHub
make tune TUNER=../agent-model-tuner   # or use a local clone
```

Each run writes its logs and report to `tuner_runs/`, and each candidate appears in MLflow with `source=tuner`. What the 2026-12-07 run tried and kept is in [RESULTS.md](RESULTS.md#tuning-run-of-2026-12-07).

## Experiment tracking (MLflow)

`make all` (or `make track`, then `make holdout`) logs one MLflow run per trained model to the `flight-ranking-sample` experiment. Run data is stored in `mlflow.db` and its files in `mlruns/`; both are gitignored. `make mlflow` opens the UI.

- **Metrics:** `val_*` and `holdout_*` versions of `precision_at_k`, `recall_at_k`, `ndcg_at_k` and `hitrate_at_k` for k = 1, 3, 5 and 10.
- **Parameters:** `n_features`, `feature_set` (a hash of the feature names, so identical feature sets share a value), `n_models`, `num_trees`, and LightGBM settings such as `learning_rate`, `num_leaves` and `feature_fraction`.
- **Tags:** `source` (`manual` or `tuner`), the git commit, and hashes of `train_model.py` and `features.py`.
- **Files:** `metrics.png` (all metrics against k in one chart), `feature_names.txt`, a copy of the code, and the saved models.

The tracker reads parameters and feature names from the saved model files. This keeps tracking working whatever the tuner does to the training script.

Every search has exactly one booked option, so some metrics repeat information. Recall@k always equals HitRate@k, and Precision@k equals HitRate@k / k. NDCG@k adds information because it also rewards ranking the booked option higher within the top k.

## Tests and CI

`make test` runs the tests in [tests/](tests/), and `make lint` runs ruff on the pipeline code. GitHub Actions ([.github/workflows/tests.yml](.github/workflows/tests.yml)) runs both on every pull request and every push to `main`. CI has no data, so [tests/test_data.py](tests/test_data.py) is skipped there.

## Project structure

```bash
.
├── Makefile                          # pipeline entry points (make help)
├── README.md                         # this file: what the repo is and how to run it
├── RESULTS.md                        # what the project has found
├── pyproject.toml, uv.lock           # dependencies (uv)
├── tune.yaml                         # agent-model-tuner config
├── .github/workflows/tests.yml       # CI: lint and tests
├── data/                             # not in git: see Data and splits
│   ├── train.parquet                 # downloaded from Kaggle
│   ├── test.parquet                  # downloaded from Kaggle (no labels)
│   └── sample/                       # 10% sample of the searches (make sample)
├── experiments/
│   ├── eda.ipynb                     # first look at the raw data
│   ├── 01_data_exploration.ipynb     # exploration of the full data and the sample
│   └── 03_feature_engineering.ipynb  # feature checks and group ablation
├── scripts/
│   └── make_sample.py                # draws the 10% sample
├── src/
│   ├── features.py                   # feature definitions (62 features in five groups)
│   ├── data.py                       # splits and feature files
│   ├── train_model.py                # the ranker (edited by the tuner)
│   ├── score.py                      # fixed scorer
│   ├── compare.py                    # paired HitRate@3 comparisons
│   ├── track.py                      # MLflow logging and metrics chart
│   └── results.py                    # writes results/
├── tests/
│   ├── test_data.py                  # splits and history features (needs the data)
│   ├── test_score.py                 # scorer
│   └── test_compare.py               # paired HitRate@3 tests (synthetic)
├── results/                          # generated by make results, committed
│   ├── README.md                     # summary table
│   ├── metrics.json                  # every metric and the model's settings
│   └── metrics.png                   # all metrics against k
├── outputs/                          # generated, not in git
│   ├── features/                     # train/val/holdout features
│   ├── models/                       # saved LightGBM models
│   ├── predictions/                  # val/holdout scores
│   └── mlflow_run_id.txt             # MLflow run of the current model
├── tuner_runs/                       # agent-model-tuner logs (generated, not in git)
├── mlflow.db, mlruns/                # MLflow runs (generated, not in git)
└── config/, docs/, models/, Dockerfile, docker-compose.yaml, .pre-commit-config.yaml,
    src/{app,process,utils}.py, tests/test_{process,train_model}.py   # project template, not used yet
```

## Tools used in this project

* [pandas](https://pandas.pydata.org/): data loading, feature engineering and scoring
* [polars](https://pola.rs/): only in `scripts/make_sample.py`, which draws the sample
* [LightGBM](https://lightgbm.readthedocs.io/): LambdaRank ranker
* [MLflow](https://mlflow.org/): experiment tracking
* [Make](https://www.gnu.org/software/make/): pipeline runner
* [agent-model-tuner](https://github.com/dtheod/agent-model-tuner): a tool in which a Claude agent tunes the training script
* [uv](https://github.com/astral-sh/uv): Python package installer and resolver
* [ruff](https://docs.astral.sh/ruff/): linting and formatting

## Project template extras

The repo started from a template that also sets up pre-commit hooks, a FastAPI app and Docker. The ranking pipeline does not use them yet.

- **pre-commit:** `uv run pre-commit install` runs ruff and mypy (see `.pre-commit-config.yaml`) on every commit.
- **API server:** `uv run uvicorn src.app:app --reload` serves the template API at `http://localhost:8000` (docs at `/docs`).
- **Docker:** `docker-compose up --build`, or `docker build -t flight_ranking_recommendation .` then `docker run -p 8000:8000 flight_ranking_recommendation`.
