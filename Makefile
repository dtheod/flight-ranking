# Flight ranking pipeline, end to end with `make all`:
#   raw data -> sample -> features -> train -> MLflow -> scores -> results/
# Run `make help` for the targets. A step only re-runs when one of its inputs changed.

PY := uv run python
# the competition files, downloaded by hand from Kaggle (see README: Data and splits)
RAW := data/train.parquet data/test.parquet
SAMPLE := data/sample/train.parquet
FEATURES := outputs/features/train.parquet
# written last by training, so it marks a finished run
PREDICTIONS := outputs/predictions/holdout.parquet
# id of the MLflow run that logged the current predictions
TRACKED := outputs/mlflow_run_id.txt
# committed summary of the current model's metrics
RESULTS := results/metrics.json
# agent-model-tuner source for uvx; set TUNER=../agent-model-tuner to use a local clone
TUNER ?= git+https://github.com/dtheod/agent-model-tuner
LINT_PATHS := src/features.py src/data.py src/score.py src/compare.py src/train_model.py src/track.py src/results.py scripts tests

.DEFAULT_GOAL := help
.PHONY: help install data sample features train track score holdout compare results all mlflow tune test lint blog clean

help: ## Show the targets
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-9s %s\n", $$1, $$2}'

install: ## Install dependencies, including dev tools
	uv sync --extra dev

data: $(RAW) ## Check the competition data is in data/ (download it by hand: see README)

sample: $(SAMPLE) ## Build the 10% search-level sample in data/sample/

features: $(FEATURES) ## Build train/val/holdout features in outputs/features/

train: $(PREDICTIONS) ## Train the ranker; write the models and val/holdout predictions to outputs/

track: $(TRACKED) ## Log val metrics, params, feature set and models to MLflow

score: $(PREDICTIONS) ## HitRate@3 on validation (September)
	$(PY) -m src.score val

holdout: $(TRACKED) ## HitRate@3 on the holdout (October), also logged to MLflow; check only at the end
	$(PY) -m src.score holdout
	$(PY) -m src.track holdout

compare: $(PREDICTIONS) $(FEATURES) ## Paired HitRate@3 tests: LambdaRank vs shortest-then-cheapest, and across seeds
	$(PY) -m src.compare val
	$(PY) -m src.compare holdout

results: $(RESULTS) ## Write results/: metrics and chart of the current model (committed)

all: data track score holdout results ## Run everything: data -> features -> train -> MLflow -> results/

mlflow: ## Open the MLflow UI at http://127.0.0.1:5000
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

tune: $(FEATURES) ## Let agent-model-tuner improve src/train_model.py (config: tune.yaml; calls Claude)
	uvx --from $(TUNER) agent-model-tuner run -c tune.yaml

test: ## Run the tests
	uv run --extra dev pytest -q

lint: ## Ruff lint and format check on the pipeline code
	uvx ruff check $(LINT_PATHS)
	uvx ruff format --check $(LINT_PATHS)

blog: $(FEATURES) ## Render the local learning-to-rank blog (not in git) to blog/_site/; needs Quarto
	@command -v quarto >/dev/null || { echo "Quarto not found: install it with 'brew install --cask quarto', then open a new terminal"; exit 1; }
	@# JUPYTER_PATH: use blog/jupyter's `python3` kernel over any user-level one. It starts
	@# "python", which Jupyter swaps for its own interpreter: the uv env with the project's packages.
	JUPYTER_PATH=$(CURDIR)/blog/jupyter uv run --with jupyter quarto render blog

clean: ## Delete features, models and predictions (keeps data/sample and MLflow runs)
	rm -rf outputs

$(RAW):
	@echo "Missing $@. Download train.parquet and test.parquet from the competition's Data tab on Kaggle into data/ (see README: Data and splits)."
	@exit 1

$(SAMPLE): scripts/make_sample.py $(RAW)
	$(PY) scripts/make_sample.py

$(FEATURES): $(SAMPLE) src/features.py src/data.py
	$(PY) -m src.data

$(PREDICTIONS): $(FEATURES) src/train_model.py
	$(PY) -m src.train_model

$(TRACKED): $(PREDICTIONS) src/track.py src/score.py
	$(PY) -m src.track val

$(RESULTS): $(TRACKED) src/results.py
	$(PY) -m src.results
