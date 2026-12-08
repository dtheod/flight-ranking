import polars as pl

from src.data import RAW, SPLITS, in_split, load_features


def test_splits_are_disjoint_ordered_and_cover_all_rows():
	counts = (
		pl.scan_parquet(RAW)
		.select(
			*[in_split(name).sum().alias(name) for name in SPLITS],
			pl.len().alias("all"),
		)
		.collect()
		.row(0, named=True)
	)
	assert counts["train"] + counts["val"] + counts["holdout"] == counts["all"]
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
	train_choices = (
		frames["train"].filter(pl.col("selected") == 1).group_by("profileId").len()
	)
	val = (
		frames["val"]
		.group_by("ranker_id")
		.agg(pl.first("profileId", "hist_n"))
		.join(train_choices, on="profileId", how="left")
		.with_columns(pl.col("len").fill_null(0))
	)
	assert (val["hist_n"] <= val["len"]).all()
	assert (val["hist_n"] == val["len"]).all()
