"""Train the flight ranker and write predictions for the val and holdout splits.

Usage: python -m src.train_model   (after `python -m src.data` has written the features)
Outputs: outputs/models/seed<seed>.txt (one per ensemble seed; average their predictions)
and outputs/predictions/{val,holdout}.parquet (Id, score).
Score them with: python -m src.score val

This is the file agent-model-tuner edits. Only the `train` split has labels here; the
split definitions, features and scorer live in src/data.py, src/features.py, src/score.py.
"""

import lightgbm as lgb
import numpy as np
import polars as pl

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


def carrier_mapping(train: pl.DataFrame) -> dict[str, float]:
	counts = (
		train.select(c=pl.col("carrier0").cast(pl.Utf8))
		.drop_nulls()
		.group_by("c")
		.len()
		.filter(pl.col("len") >= MIN_CARRIER_ROWS)
	)
	return {c: float(i) for i, c in enumerate(sorted(counts["c"].to_list()))}


def add_features(frame: pl.DataFrame, mapping: dict[str, float]) -> pl.DataFrame:
	carrier = pl.col("carrier0").cast(pl.Utf8)
	return frame.with_columns(
		x_carrier0=carrier.replace_strict(
			mapping, default=None, return_dtype=pl.Float32
		),
	)


def to_X(frame: pl.DataFrame) -> np.ndarray:
	X = frame.select([pl.col(c).cast(pl.Float32) for c in ALL_FEATURES]).to_numpy()
	assert X.shape[1] == len(ALL_FEATURES), (X.shape, len(ALL_FEATURES))
	return X


def to_dataset(
	frame: pl.DataFrame, reference: lgb.Dataset | None = None
) -> lgb.Dataset:
	groups = frame.group_by("ranker_id", maintain_order=True).len()["len"].to_numpy()
	return lgb.Dataset(
		to_X(frame),
		frame["selected"].to_numpy(),
		group=groups,
		feature_name=ALL_FEATURES,
		categorical_feature=CATEGORICAL,
		reference=reference,
		free_raw_data=False,
	)


def best_num_rounds(train: pl.DataFrame) -> int:
	searches = train.group_by("ranker_id", maintain_order=True).agg(
		d=pl.col("requestDate").min(), n=pl.len()
	)
	dates = searches["d"].sort()
	cutoff = dates[int(len(dates) * (1 - TUNE_FRACTION))]
	fit_ids = searches.filter(pl.col("d") < cutoff)["ranker_id"]
	tune_ids = searches.filter(
		(pl.col("d") >= cutoff) & (pl.col("n") > MIN_SCORED_OPTIONS)
	)["ranker_id"]
	fit_data = to_dataset(train.filter(pl.col("ranker_id").is_in(fit_ids.implode())))
	tune_data = to_dataset(
		train.filter(pl.col("ranker_id").is_in(tune_ids.implode())), reference=fit_data
	)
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
		score = np.mean([m.predict(X) for m in models], axis=0)
		frame.select("Id", score=pl.Series(score, dtype=pl.Float64)).write_parquet(
			OUTPUTS / "predictions" / f"{split}.parquet"
		)
	print(
		f"trained {len(models)} seeds on {train['ranker_id'].n_unique():,} searches "
		f"for {num_rounds} rounds; predictions in {OUTPUTS / 'predictions'}"
	)


if __name__ == "__main__":
	main()
