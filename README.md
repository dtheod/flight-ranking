# Flight Ranking Recommendation

Rank the flight options of a business traveller's search so that the option they actually book appears near the top.

Each row of the data is one flight option, and each search (`ranker_id`) has exactly one chosen option (`selected = 1`). The metric is **HitRate@3**: the share of searches whose chosen option is ranked in the top 3. Only searches with more than 10 options count.

## Results so far

All numbers are on a 10% sample of the training data. The model is a LightGBM LambdaRank ranker. "Validation" is September 2024 and "holdout" is October 2024 (see [Data and splits](#data-and-splits)).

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

![All ranking metrics of the current model against the cutoff k: September solid, October dashed](docs/images/metrics.png)

*All ranking metrics of the current model at k = 1, 3, 5 and 10. Solid lines are September (validation) and dashed lines are October (holdout). `src/track.py` draws this chart for every MLflow run, and this copy comes from run `dbeff215`. All lines meet at k = 1 because, with one chosen option per search, every metric at k = 1 is the same number.*

## What we did

1. **Exploration.** [experiments/01_data_exploration.ipynb](experiments/01_data_exploration.ipynb) studies the full data and a 10% sample. The main findings:
   - The train/test split is by time.
   - Search sizes are very skewed, with a median of 50 options.
   - Travellers choose direct flights about 97% of the time and economy cabins about 97% of the time.
   - Policy-compliant options are strongly preferred.
   - The chosen option is usually short and cheap, but not always the cheapest.
   - Many rows are different fares for the same itinerary.
   - The provider's row order carries signal.
2. **Sample.** [scripts/make_sample.py](scripts/make_sample.py) keeps 10% of searches, always with all of their options: 10,553 of 105,539 searches and 1.75M rows.
3. **Feature engineering.** [src/features.py](src/features.py) builds 62 features in five groups:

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
4. **Training pipeline.** Fixed splits and a fixed scorer, so that models can be compared fairly. The training script is the only file that changes between experiments (see [Pipeline](#pipeline)).
5. **Automated tuning with agent-model-tuner** (see [How the model was tuned](#how-the-model-was-tuned)).
6. **Experiment tracking with MLflow.** Every trained model is logged, with:
   - its metrics
   - its feature set
   - its training parameters
   - its code
   - a chart of all its metrics

## Data and splits

The raw Kaggle-style files are in `data/` (`train.parquet`, `test.parquet`), and the sample is in `data/sample/`. The test set has no labels, so the labelled sample is split by time:

| Split | Request dates | Searches | Scored searches (more than 10 options) | Use |
|---|---|---|---|---|
| train | before 2024-09-01 | 5,458 | 4,689 | fitting |
| val | September 2024 | 2,522 | 2,122 | comparing models and tuning |
| holdout | from 2024-10-01 | 2,573 | 2,123 | final check only, never shown to the tuner |

History features for a search only use choices made before its split starts, because later choices would not be known at prediction time.

## Pipeline

| File | Role | Changed during tuning? |
|---|---|---|
| [src/features.py](src/features.py) | feature definitions | no |
| [src/data.py](src/data.py) | splits; writes `outputs/features/{train,val,holdout}.parquet`; `read_features()` | no |
| [src/train_model.py](src/train_model.py) | trains the ranker; writes `outputs/models/*.txt` and `outputs/predictions/{val,holdout}.parquet` | **yes** |
| [src/score.py](src/score.py) | Precision@k, Recall@k, NDCG@k, HitRate@k (k = 1, 3, 5, 10); prints `hitrate_at_3` | no |
| [src/track.py](src/track.py) | logs a run to MLflow | no |

Ties in the scorer are broken randomly with a fixed seed, so a model that gives every option the same score earns nothing.

Everything runs through `make`, and a step only re-runs when one of its inputs has changed:

```bash
make install    # uv sync with dev tools
make sample     # build data/sample/ from data/
make features   # outputs/features/
make train      # train and predict
make all        # train, log to MLflow, print validation and holdout HitRate@3
make mlflow     # MLflow UI at http://127.0.0.1:5000
make tune       # run agent-model-tuner (calls Claude)
make test       # pytest
make lint       # ruff check + format check
make clean      # delete outputs/ (keeps the sample and the MLflow runs)
```

## How the model was tuned

[agent-model-tuner](https://github.com/dtheod/agent-model-tuner) is a tool in which a Claude agent improves a training script step by step. Its settings are in [tune.yaml](tune.yaml):

- **Editable file:** `src/train_model.py`, the only file the agent may change. The features, splits and scorer stay fixed, so the agent cannot change how models are scored.
- **Run:** `make features`, then retrain, then log the candidate to MLflow (tagged `source=tuner`).
- **Score:** `python -m src.score val`, which reports HitRate@3 on September. Each step's change is kept if this score improves and discarded otherwise.
- **Holdout:** `python -m src.score holdout` is run only on the starting model and on the final best model, and the agent never sees it. If a validation gain doesn't show up on the holdout, the agent has overfitted to September.
- **Agent:** `claude-code` backend with `claude-opus-5-5`, 10 iterations, and a 600-second timeout for each command.
- **Instructions:** describe the task, the columns and the rules. The rules forbid reading validation or holdout labels and forbid using IDs as inputs. They also require deterministic training. They warn that differences below about 0.01 are noise, so the agent should favour changes with a clear rationale over parameter nudges.

The run of 2026-12-07 (in `tuner_runs/20261207-135759/`) tried 10 changes. Three were kept, each building on the previous one:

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

To run the tuner again:

```bash
make tune                              # installs the tuner from GitHub
make tune TUNER=../agent-model-tuner   # or use a local clone
```

Each candidate appears in MLflow with `source=tuner`.

## Experiment tracking (MLflow)

`make all` (or `make track`, then `make holdout`) logs one MLflow run per trained model to the `flight-ranking-sample` experiment. Run data is stored in `mlflow.db` and its files in `mlruns/`; both are gitignored.

- **Metrics:** `val_*` and `holdout_*` versions of `precision_at_k`, `recall_at_k`, `ndcg_at_k` and `hitrate_at_k` for k = 1, 3, 5 and 10.
- **Parameters:** `n_features`, `feature_set` (a hash of the feature names, so identical feature sets share a value), `n_models`, `num_trees`, and LightGBM settings such as `learning_rate`, `num_leaves` and `feature_fraction`.
- **Tags:** `source` (`manual` or `tuner`), the git commit, and hashes of `train_model.py` and `features.py`.
- **Files:** `metrics.png` (all metrics against k in one chart, as shown [above](#results-so-far)), `feature_names.txt`, a copy of the code, and the saved models.

The tracker reads parameters and feature names from the saved model files. This keeps tracking working whatever the tuner does to the training script.

Every search has exactly one chosen option, so some metrics repeat information. Recall@k always equals HitRate@k, and Precision@k equals HitRate@k / k. NDCG@k adds information because it also rewards ranking the chosen option higher within the top k.

## Next steps

- Train and validate on the full data. History features can only show their value there, since about 65% of test searches come from a known traveller.
- Build a submission for the unlabelled test set.

## Project structure

```bash
.
├── Makefile                        # pipeline entry points (make help)
├── tune.yaml                       # agent-model-tuner config
├── data/                           # raw parquet files and data/sample/ (not in git)
├── experiments/                    # notebooks: 01 exploration, 03 feature engineering
├── scripts/make_sample.py          # builds the 10% sample
├── src/
│   ├── features.py                 # feature definitions
│   ├── data.py                     # splits and feature files
│   ├── train_model.py              # the ranker (edited by the tuner)
│   ├── score.py                    # fixed scorer
│   └── track.py                    # MLflow logging and metrics chart
├── tests/                          # scorer and split tests
├── docs/images/metrics.png         # metrics chart used in this README
├── outputs/                        # features, models, predictions (generated)
├── tuner_runs/                     # agent-model-tuner logs (generated)
├── mlflow.db, mlruns/              # MLflow runs (generated)
└── config/, src/app.py, src/process.py, Dockerfile   # project template, not used yet
```

## Tools used in this project

* [polars](https://pola.rs/): data loading and feature engineering
* [LightGBM](https://lightgbm.readthedocs.io/): LambdaRank ranker
* [MLflow](https://mlflow.org/): experiment tracking
* [Make](https://www.gnu.org/software/make/): pipeline runner
* [agent-model-tuner](https://github.com/dtheod/agent-model-tuner): a tool in which a Claude agent tunes the training script
* [pre-commit plugins](https://pre-commit.com/): Automate code reviewing formatting
* [uv](https://github.com/astral-sh/uv): Ultra-fast Python package installer and resolver
* [FastAPI](https://fastapi.tiangolo.com/): Modern, fast (high-performance), web framework for building APIs
* [Docker](https://www.docker.com/): Platform for developing, shipping, and running applications

---

The sections below come from the project template (environment setup, pre-commit, FastAPI, Docker). The ranking pipeline above does not use them yet.

## Version Control Setup

1. Initialize Git in your project directory:
```bash
git init
```

2. Add your remote repository:
```bash
# For HTTPS
git remote add origin https://github.com/username/repository-name.git

# For SSH
git remote add origin git@github.com:username/repository-name.git
```

3. Create and switch to a new branch:
```bash
git checkout -b main
```

4. Add and commit your files:
```bash
git add .
git commit -m "Initial commit"
```

5. Push to your remote repository:
```bash
git push -u origin main
```

## Set up the environment
1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/)

2. Install dependencies:

- To install all dependencies from pyproject.toml, run:

```bash
uv sync --all-extras
```

- To install only production dependencies, run:

```bash
uv sync
```

Note: To follow the rest of the instructions in this README (including running tests, generating documentation, and using pre-commit hooks), it is recommended to install all dependencies using `uv sync --all-extras`.

3. Run Python scripts:

```bash
uv run src/process.py
```

## Set up pre-commit hooks
Set up pre-commit:
```bash
uv run pre-commit install
```

The pre-commit configuration is already set up in `.pre-commit-config.yaml`. This includes:
* `ruff`: A fast Python linter and code formatter that will automatically fix issues when possible
* `black`: Python code formatting to ensure consistent code style
* `mypy`: Static type checking for Python to catch type-related errors before runtime

Pre-commit will now run automatically on every commit. If any checks fail, the commit will be aborted and the issues will be automatically fixed when possible.

## Run API Server

You can run the API server locally using `uvicorn`:
```bash
uv run uvicorn src.app:app --reload
```

The API will be available at `http://localhost:8000`. You can access the automatic API documentation at `http://localhost:8000/docs`.

## Docker

You can also run the application using Docker.

1. Build and run the container using Docker Compose:

```bash
docker-compose up --build
```

The API will be available at `http://localhost:8000`.

2. Alternatively, build the image manually:

```bash
docker build -t flight_ranking_recommendation .
```

3. Run the container:

```bash
docker run -p 8000:8000 flight_ranking_recommendation
```
