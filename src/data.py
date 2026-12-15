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

import pandas as pd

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


def in_split(df: pd.DataFrame, name: str) -> pd.Series:
	"""True for the rows of `df` whose requestDate falls in split `name`."""
	start, end = SPLITS[name]
	mask = pd.Series(True, index=df.index)
	if start is not None:
		mask &= df["requestDate"] >= start
	if end is not None:
		mask &= df["requestDate"] < end
	return mask


def load_features() -> dict[str, pd.DataFrame]:
	"""Feature frames per split, sorted by ranker_id. Only `train` keeps `selected`."""
	options = pd.read_parquet(RAW).pipe(build_features)
	chosen = options[options["selected"] == 1]
	frames = {}
	for name, (start, _) in SPLITS.items():
		history = chosen if start is None else chosen[chosen["requestDate"] < start]
		frames[name] = (
			options[in_split(options, name)]
			.pipe(add_history_features, history)
			.drop(columns=[] if name == "train" else ["selected"])
			.sort_values("ranker_id", kind="stable")
			.reset_index(drop=True)
		)
	return frames


def read_features() -> dict[str, pd.DataFrame]:
	"""The frames of `load_features`, as saved by `python -m src.data`."""
	return {name: pd.read_parquet(FEATURES_DIR / f"{name}.parquet") for name in SPLITS}


def load_labels(name: str) -> pd.DataFrame:
	"""Id, ranker_id, selected for one split. Used by the scorer only."""
	return (
		pd.read_parquet(RAW, columns=["Id", "ranker_id", "selected", "requestDate"])
		.loc[lambda d: in_split(d, name), ["Id", "ranker_id", "selected"]]
		.reset_index(drop=True)
	)


if __name__ == "__main__":
	FEATURES_DIR.mkdir(parents=True, exist_ok=True)
	for name, frame in load_features().items():
		frame.to_parquet(FEATURES_DIR / f"{name}.parquet", index=False)
		print(f"{name}: {frame['ranker_id'].nunique():,} searches, {len(frame):,} rows")
