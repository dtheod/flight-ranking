# Flight ranking pipeline: sample -> features -> train -> score.
# Run `make help` for the targets. A step only re-runs when one of its inputs changed.

PY := uv run python
SAMPLE := data/sample/train.parquet
FEATURES := outputs/features/train.parquet
# written last by training, so it marks a finished run
PREDICTIONS := outputs/predictions/holdout.parquet
# id of the MLflow run that logged the current predictions
TRACKED := outputs/mlflow_run_id.txt
# agent-model-tuner source for uvx; set TUNER=../agent-model-tuner to use a local clone
TUNER ?= git+https://github.com/dtheod/agent-model-tuner
LINT_PATHS := src/features.py src/data.py src/score.py src/train_model.py src/track.py scripts tests

.DEFAULT_GOAL := help
.PHONY: help install sample features train track score holdout all mlflow tune test lint clean

help: ## Show the targets
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-9s %s\n", $$1, $$2}'

install: ## Install dependencies, including dev tools
	uv sync --extra dev

sample: $(SAMPLE) ## Build the 10% search-level sample in data/sample/

features: $(FEATURES) ## Build train/val/holdout features in outputs/features/

train: $(PREDICTIONS) ## Train the ranker; write the models and val/holdout predictions to outputs/

track: $(TRACKED) ## Log val metrics, params, feature set and models to MLflow

score: $(PREDICTIONS) ## HitRate@3 on validation (September)
	$(PY) -m src.score val

holdout: $(TRACKED) ## HitRate@3 on the holdout (October), also logged to MLflow; check only at the end
	$(PY) -m src.score holdout
	$(PY) -m src.track holdout

all: track score holdout ## Run the whole pipeline, log it to MLflow and print both scores

mlflow: ## Open the MLflow UI at http://127.0.0.1:5000
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

tune: $(FEATURES) ## Let agent-model-tuner improve src/train_model.py (config: tune.yaml; calls Claude)
	uvx --from $(TUNER) agent-model-tuner run -c tune.yaml

test: ## Run the tests
	uv run --extra dev pytest -q

lint: ## Ruff lint and format check on the pipeline code
	uvx ruff check $(LINT_PATHS)
	uvx ruff format --check $(LINT_PATHS)

clean: ## Delete features, models and predictions (keeps data/sample and MLflow runs)
	rm -rf outputs

$(SAMPLE): scripts/make_sample.py data/train.parquet data/test.parquet
	$(PY) scripts/make_sample.py

$(FEATURES): $(SAMPLE) src/features.py src/data.py
	$(PY) -m src.data

$(PREDICTIONS): $(FEATURES) src/train_model.py
	$(PY) -m src.train_model

$(TRACKED): $(PREDICTIONS) src/track.py src/score.py
	$(PY) -m src.track val
