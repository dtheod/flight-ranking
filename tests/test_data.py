import pandas as pd
import pytest

from src.data import RAW, SPLITS, in_split, load_features

# the sample is built from the competition data, which is not in git (so not in CI)
pytestmark = pytest.mark.skipif(
	not RAW.exists(), reason="needs data/sample/train.parquet: run `make sample`"
)


def test_splits_are_disjoint_ordered_and_cover_all_rows():
	raw = pd.read_parquet(RAW, columns=["requestDate"])
	counts = {name: int(in_split(raw, name).sum()) for name in SPLITS}
	assert counts["train"] + counts["val"] + counts["holdout"] == len(raw)
	starts = [start for start, _ in SPLITS.values() if start is not None]
	assert starts == sorted(starts)


def test_only_train_has_labels_and_history_comes_from_before_each_split():
	frames = load_features()
	assert "selected" in frames["train"].columns
	assert (
		"selected" not in frames["val"].columns
		and "selected" not in frames["holdout"].columns
	)
	# a val search can only see train-period choices, so its traveller history is never
	# larger than the number of train choices by that traveller
	train = frames["train"]
	train_choices = (
		train[train["selected"] == 1].groupby("profileId").size().rename("n_choices")
	)
	val = (
		frames["val"]
		.groupby("ranker_id")[["profileId", "hist_n"]]
		.first()
		.join(train_choices, on="profileId")
		.fillna({"n_choices": 0})
	)
	assert (val["hist_n"] <= val["n_choices"]).all()
	assert (val["hist_n"] == val["n_choices"]).all()
