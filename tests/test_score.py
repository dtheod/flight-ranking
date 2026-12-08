import math

import polars as pl
import pytest

from src.score import hitrate_at_3, ranking_metrics


def search(ranker_id: str, n: int, chosen: int, start_id: int) -> pl.DataFrame:
	return pl.DataFrame(
		{
			"Id": range(start_id, start_id + n),
			"ranker_id": [ranker_id] * n,
			"selected": [int(i == chosen) for i in range(n)],
		}
	)


LABELS = pl.concat(
	[
		search("a", 12, chosen=0, start_id=0),
		search("b", 12, chosen=5, start_id=100),
		search("small", 5, chosen=4, start_id=200),  # <= 10 options: not scored
	]
)


def test_counts_top3_hits_on_searches_with_more_than_10_options():
	# score = -position: "a" chosen at rank 1 (hit), "b" chosen at rank 6 (miss)
	preds = LABELS.select("Id", score=-(pl.col("Id") % 100).cast(pl.Float64))
	assert hitrate_at_3(LABELS, preds) == 0.5


def test_constant_scores_are_broken_randomly_not_by_row_order():
	preds = LABELS.select("Id", score=pl.lit(1.0))
	rates = {hitrate_at_3(LABELS, preds, seed=s) for s in range(20)}
	assert len(rates) > 1


@pytest.mark.parametrize(
	"preds",
	[
		LABELS.head(-1).select("Id", score=pl.lit(1.0)),  # missing Id
		LABELS.select("Id", score=pl.lit(float("nan"))),  # not finite
		pl.concat([LABELS, LABELS]).select("Id", score=pl.lit(1.0)),  # duplicate Id
	],
)
def test_rejects_invalid_predictions(preds):
	with pytest.raises(ValueError):
		hitrate_at_3(LABELS, preds)


def test_ranking_metrics_for_one_chosen_option_per_search():
	# "a": chosen ranked 1st, "b": chosen ranked 6th, "small" is not scored
	preds = LABELS.select("Id", score=-(pl.col("Id") % 100).cast(pl.Float64))
	m = ranking_metrics(LABELS, preds)
	assert m["hitrate_at_1"] == m["recall_at_1"] == 0.5
	assert m["precision_at_1"] == 0.5 and m["precision_at_5"] == pytest.approx(0.1)
	assert m["hitrate_at_10"] == m["recall_at_10"] == 1.0
	assert m["ndcg_at_1"] == 0.5
	assert m["ndcg_at_10"] == pytest.approx((1 + 1 / math.log2(7)) / 2)
	assert m["hitrate_at_3"] == hitrate_at_3(LABELS, preds)
