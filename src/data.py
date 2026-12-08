"""Fixed data splits for training and scoring. Not edited during tuning.

Time-based splits of the labelled sample (the real test set has no labels):
- train:   requestDate <  2024-09-01
- val:     2024-09-01 <= requestDate < 2024-10-01   (used to compare models)
- holdout: requestDate >= 2024-10-01                 (checked only at the end)

History features of a search use only choices made before its split starts (train
searches use earlier train choices), because later labels would not be known yet.

Usage: python -m src.data   (writes outputs/features/{train,val,holdout}.parquet)
"""

from datetime import datetime
from pathlib import Path

import polars as pl

from src.features import add_history_features, build_features

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "sample" / "train.parquet"
OUTPUTS = ROOT / "outputs"
FEATURES_DIR = OUTPUTS / "features"
SPLITS: dict[str, tuple[datetime | None, datetime | None]] = {
	"train": (None, datetime(2024, 9, 1)),
	"val": (datetime(2024, 9, 1), datetime(2024, 10, 1)),
	"holdout": (datetime(2024, 10, 1), None),
}


def in_split(name: str) -> pl.Expr:
	start, end = SPLITS[name]
	expr = pl.lit(True)
	if start is not None:
		expr &= pl.col("requestDate") >= start
	if end is not None:
		expr &= pl.col("requestDate") < end
	return expr


def load_features() -> dict[str, pl.DataFrame]:
	"""Feature frames per split, sorted by ranker_id. Only `train` keeps `selected`."""
	options = build_features(pl.scan_parquet(RAW))
	frames = {}
	for name, (start, _) in SPLITS.items():
		history = options.filter(pl.col("selected") == 1)
		if start is not None:
			history = history.filter(pl.col("requestDate") < start)
		frame = add_history_features(options.filter(in_split(name)), history)
		if name != "train":
			frame = frame.drop("selected")
		frames[name] = frame.collect().sort("ranker_id", maintain_order=True)
	return frames


def read_features() -> dict[str, pl.DataFrame]:
	"""The frames of `load_features`, as saved by `python -m src.data`."""
	return {name: pl.read_parquet(FEATURES_DIR / f"{name}.parquet") for name in SPLITS}


def load_labels(name: str) -> pl.DataFrame:
	"""Id, ranker_id, selected for one split. Used by the scorer only."""
	return (
		pl.scan_parquet(RAW)
		.filter(in_split(name))
		.select("Id", "ranker_id", "selected")
		.collect()
	)


if __name__ == "__main__":
	FEATURES_DIR.mkdir(parents=True, exist_ok=True)
	for name, frame in load_features().items():
		frame.write_parquet(FEATURES_DIR / f"{name}.parquet")
		print(
			f"{name}: {frame['ranker_id'].n_unique():,} searches, {frame.height:,} rows"
		)
