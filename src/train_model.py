"""Train the flight ranker and write predictions for the val and holdout splits.

Usage: python -m src.train_model   (after `python -m src.data` has written the features)
Outputs: outputs/models/seed<seed>.txt (one per ensemble seed; average their predictions)
and outputs/predictions/{val,holdout}.parquet (Id, score), plus
outputs/predictions/{val,holdout}_seed<seed>.parquet for per-seed comparison.
Score them with: python -m src.score val

This is the file agent-model-tuner edits. Only the `train` split has labels here; the
split definitions, features and scorer live in src/data.py, src/features.py, src/score.py.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data import OUTPUTS, read_features
from src.features import FEATURE_GROUPS

FEATURES = [c for cols in FEATURE_GROUPS.values() for c in cols]
# Derived columns get an `x_` prefix so they can never collide with existing feature names.
EXTRA = ["x_carrier0"]
ALL_FEATURES = list(dict.fromkeys(FEATURES)) + [c for c in EXTRA if c not in FEATURES]
CATEGORICAL = ["x_carrier0"]
MIN_CARRIER_ROWS = 200
PARAMS = {
	"objective": "lambdarank",
	"metric": "ndcg",
	"eval_at": [3],
	"learning_rate": 0.05,
	"num_leaves": 63,
	"min_data_in_leaf": 50,
	"feature_fraction": 0.8,
	"seed": 0,
	"deterministic": True,
	"num_threads": 8,
	"verbose": -1,
}
MAX_ROUNDS = 1000
MIN_ROUNDS = 50
EARLY_STOPPING = 100
# Latest fraction of train searches used to pick the number of rounds (time-based, like the scored split).
TUNE_FRACTION = 0.15
MIN_SCORED_OPTIONS = 10
# Final models are refit with these seeds and their scores averaged to reduce seed variance.
ENSEMBLE_SEEDS = [0, 1, 2]


def carrier_mapping(train: pd.DataFrame) -> dict[str, float]:
	frequent = (
		train["carrier0"].value_counts().loc[lambda n: n >= MIN_CARRIER_ROWS].index
	)
	return {c: float(i) for i, c in enumerate(sorted(frequent))}


def add_features(frame: pd.DataFrame, mapping: dict[str, float]) -> pd.DataFrame:
	# carriers outside the mapping (rare or unseen in train) become NaN
	return frame.assign(x_carrier0=frame["carrier0"].map(mapping).astype("float32"))


def to_X(frame: pd.DataFrame) -> np.ndarray:
	X = frame[ALL_FEATURES].astype("float32").to_numpy()
	assert X.shape[1] == len(ALL_FEATURES), (X.shape, len(ALL_FEATURES))
	return X


def to_dataset(
	frame: pd.DataFrame, reference: lgb.Dataset | None = None
) -> lgb.Dataset:
	# options per search, in the order the searches appear (frames are sorted by ranker_id)
	groups = frame.groupby("ranker_id", sort=False).size().to_numpy()
	return lgb.Dataset(
		to_X(frame),
		frame["selected"].to_numpy(),
		group=groups,
		feature_name=ALL_FEATURES,
		categorical_feature=CATEGORICAL,
		reference=reference,
		free_raw_data=False,
	)


def best_num_rounds(train: pd.DataFrame) -> int:
	searches = train.groupby("ranker_id", sort=False).agg(
		d=("requestDate", "min"), n=("Id", "size")
	)
	dates = searches["d"].sort_values().to_numpy()
	cutoff = dates[int(len(dates) * (1 - TUNE_FRACTION))]
	fit_ids = searches.index[searches["d"] < cutoff]
	tune_ids = searches.index[
		(searches["d"] >= cutoff) & (searches["n"] > MIN_SCORED_OPTIONS)
	]
	fit_data = to_dataset(train[train["ranker_id"].isin(fit_ids)])
	tune_data = to_dataset(train[train["ranker_id"].isin(tune_ids)], reference=fit_data)
	model = lgb.train(
		PARAMS,
		fit_data,
		num_boost_round=MAX_ROUNDS,
		valid_sets=[tune_data],
		callbacks=[
			lgb.early_stopping(EARLY_STOPPING, first_metric_only=True, verbose=False)
		],
	)
	best = max(MIN_ROUNDS, model.best_iteration or MAX_ROUNDS)
	print(
		f"tuning: {len(fit_ids):,} fit / {len(tune_ids):,} tune searches; "
		f"best iteration {best}, ndcg@3 {model.best_score['valid_0']['ndcg@3']:.4f}"
	)
	return best


def main() -> None:
	frames = read_features()
	mapping = carrier_mapping(frames["train"])
	frames = {k: add_features(v, mapping) for k, v in frames.items()}
	train = frames["train"]
	num_rounds = best_num_rounds(train)
	train_data = to_dataset(train)
	models = [
		lgb.train({**PARAMS, "seed": seed}, train_data, num_boost_round=num_rounds)
		for seed in ENSEMBLE_SEEDS
	]

	(OUTPUTS / "predictions").mkdir(parents=True, exist_ok=True)
	(OUTPUTS / "models").mkdir(exist_ok=True)
	for stale in (OUTPUTS / "models").glob(
		"*.txt"
	):  # MLflow tracking logs every file here
		stale.unlink()
	for seed, model in zip(ENSEMBLE_SEEDS, models, strict=True):
		model.save_model(OUTPUTS / "models" / f"seed{seed}.txt")
	for split in ("val", "holdout"):
		frame = frames[split]
		X = to_X(frame)
		seed_scores = [m.predict(X) for m in models]
		for seed, seed_score in zip(ENSEMBLE_SEEDS, seed_scores, strict=True):
			frame[["Id"]].assign(score=seed_score.astype("float64")).to_parquet(
				OUTPUTS / "predictions" / f"{split}_seed{seed}.parquet",
				index=False,
			)
		score = np.mean(seed_scores, axis=0)
		frame[["Id"]].assign(score=score.astype("float64")).to_parquet(
			OUTPUTS / "predictions" / f"{split}.parquet", index=False
		)
	print(
		f"trained {len(models)} seeds on {train['ranker_id'].nunique():,} searches "
		f"for {num_rounds} rounds; predictions in {OUTPUTS / 'predictions'}"
	)


if __name__ == "__main__":
	main()
