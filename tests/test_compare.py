import numpy as np
import pandas as pd
import pytest

from src.compare import (
	compare_hit_vectors,
	paired_bootstrap_ci,
	paired_randomization_pvalue,
	per_search_hits_table,
	shortest_then_cheapest_predictions,
)
from src.score import hitrate_at_3, per_search_hitrate_at_3


def search(ranker_id: str, n: int, chosen: int, start_id: int) -> pd.DataFrame:
	return pd.DataFrame(
		{
			"Id": range(start_id, start_id + n),
			"ranker_id": [ranker_id] * n,
			"selected": [int(i == chosen) for i in range(n)],
		}
	)


LABELS = pd.concat(
	[
		search("a", 12, chosen=0, start_id=0),
		search("b", 12, chosen=5, start_id=100),
		search("small", 5, chosen=4, start_id=200),  # <= 10 options: not scored
	],
	ignore_index=True,
)


def test_per_search_hitrate_mean_matches_scorer():
	preds = LABELS[["Id"]].assign(score=-(LABELS["Id"] % 100).astype(float))
	hits = per_search_hitrate_at_3(LABELS, preds)
	assert list(hits.index) == ["a", "b"]
	assert hits.loc["a"] == 1.0 and hits.loc["b"] == 0.0
	assert float(hits.mean()) == hitrate_at_3(LABELS, preds) == 0.5


def test_per_search_hits_use_the_scorer_random_tie_break():
	preds = LABELS[["Id"]].assign(score=1.0)
	hits_0 = per_search_hitrate_at_3(LABELS, preds, seed=0)
	# same seed as the scorer: mean matches, and another seed can change hits
	assert float(hits_0.mean()) == hitrate_at_3(LABELS, preds, seed=0)
	other = {per_search_hitrate_at_3(LABELS, preds, seed=s).mean() for s in range(20)}
	assert len(other) > 1


def test_shortest_then_cheapest_prefers_duration_then_price():
	frame = pd.DataFrame(
		{
			"Id": [1, 2, 3, 4],
			"ranker_id": ["s", "s", "s", "s"],
			"total_dur_min": [100.0, 80.0, 80.0, 90.0],
			"totalPrice": [10.0, 50.0, 20.0, 5.0],
		}
	)
	preds = shortest_then_cheapest_predictions(frame).set_index("Id")["score"]
	# 80 min / 20 (id 3) > 80 min / 50 (id 2) > 90 min (id 4) > 100 min (id 1)
	assert preds[3] > preds[2] > preds[4] > preds[1]


def test_shortest_then_cheapest_ties_share_a_score():
	frame = pd.DataFrame(
		{
			"Id": [1, 2, 3],
			"ranker_id": ["s", "s", "s"],
			"total_dur_min": [80.0, 80.0, 90.0],
			"totalPrice": [20.0, 20.0, 5.0],
		}
	)
	preds = shortest_then_cheapest_predictions(frame).set_index("Id")["score"]
	assert preds[1] == preds[2] > preds[3]


def test_identical_runs_have_zero_difference_and_a_large_p_value():
	hits = pd.Series([1.0, 0.0, 1.0, 0.0, 1.0, 1.0], name="hitrate_at_3")
	stats = compare_hit_vectors(hits, hits, n_bootstrap=500, n_permutations=500)
	assert stats["difference"] == 0.0
	assert stats["bootstrap_ci_low"] == 0.0 and stats["bootstrap_ci_high"] == 0.0
	assert stats["randomization_p"] == 1.0


def test_consistent_gain_is_detected_on_synthetic_searches():
	# SYNTHETIC: treatment hits every search, control misses every search
	n = 40
	treatment = pd.Series(np.ones(n))
	control = pd.Series(np.zeros(n))
	stats = compare_hit_vectors(
		treatment, control, n_bootstrap=1000, n_permutations=2000, seed=0
	)
	assert stats["difference"] == 1.0
	assert stats["bootstrap_ci_low"] == 1.0 and stats["bootstrap_ci_high"] == 1.0
	assert stats["randomization_p"] < 0.01


def test_bootstrap_interval_covers_zero_when_runs_only_swap_a_few_hits():
	rng = np.random.default_rng(1)
	base = rng.integers(0, 2, size=80).astype(float)
	# flip two searches each way: mean difference 0
	a = base.copy()
	b = base.copy()
	a[0], b[0] = 1.0, 0.0
	a[1], b[1] = 0.0, 1.0
	stats = compare_hit_vectors(
		pd.Series(a), pd.Series(b), n_bootstrap=2000, n_permutations=2000, seed=0
	)
	assert stats["difference"] == 0.0
	assert stats["bootstrap_ci_low"] <= 0.0 <= stats["bootstrap_ci_high"]
	assert stats["randomization_p"] > 0.05


def test_randomization_pvalue_is_deterministic_for_a_fixed_seed():
	a = np.array([1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0])
	b = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
	p1 = paired_randomization_pvalue(a, b, n_permutations=1000, seed=7)
	p2 = paired_randomization_pvalue(a, b, n_permutations=1000, seed=7)
	assert p1 == p2
	lo, hi = paired_bootstrap_ci(a - b, n_bootstrap=500, seed=7)
	assert lo <= (a - b).mean() <= hi


def test_hits_table_scores_model_and_baseline_on_the_same_searches():
	labels = LABELS
	model = labels[["Id"]].assign(score=-(labels["Id"] % 100).astype(float))
	features = labels[["Id", "ranker_id"]].assign(
		total_dur_min=(labels["Id"] % 100).astype(float),
		totalPrice=1.0,
	)
	baseline = shortest_then_cheapest_predictions(features)
	table = per_search_hits_table(
		labels, {"lambdarank": model, "shortest_then_cheapest": baseline}
	)
	assert list(table.index) == ["a", "b"]
	assert table.loc["a", "lambdarank"] == 1.0
	assert table.loc["b", "lambdarank"] == 0.0
	# duration = Id % 100, so search b ranks chosen Id 105 (duration 5) near the top
	assert table["shortest_then_cheapest"].mean() == hitrate_at_3(labels, baseline)


def test_compare_rejects_mismatched_search_ids():
	a = pd.Series([1.0, 0.0], index=["a", "b"])
	b = pd.Series([1.0, 0.0], index=["a", "c"])
	with pytest.raises(ValueError):
		compare_hit_vectors(a, b)
