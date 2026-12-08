"""Fixed scorer: ranking metrics of saved predictions. Not edited during tuning.

Usage: python -m src.score val|holdout
Reads outputs/predictions/<split>.parquet (columns Id, score; higher = better) and
prints one line: `hitrate_at_3 <value>` (the tuning metric).

All metrics are averaged over searches with more than 10 options (the competition's
rule). Ties are broken randomly with a fixed seed, so constant scores earn nothing.
"""

import sys

import polars as pl

from src.data import OUTPUTS, load_labels

MIN_OPTIONS = 10
KS = (1, 3, 5, 10)


def rank_options(
	labels: pl.DataFrame, predictions: pl.DataFrame, seed: int = 0
) -> pl.DataFrame:
	"""Labels with each option's rank in its search (1 = highest score)."""
	scored = labels.join(predictions.select("Id", "score"), on="Id", how="left")
	bad = (~scored["score"].is_finite()).fill_null(True).sum()
	if bad or predictions["Id"].n_unique() != predictions.height:
		raise ValueError(
			f"predictions must hold one finite score per Id ({bad} of {labels.height} missing or not finite)"
		)
	return (
		scored.with_columns(_tiebreak=pl.int_range(pl.len()).shuffle(seed=seed))
		.sort(["ranker_id", "score", "_tiebreak"], descending=[False, True, False])
		.with_columns(
			rank=pl.int_range(1, pl.len() + 1).over("ranker_id"),
			n_options=pl.len().over("ranker_id"),
		)
	)


def ranking_metrics(
	labels: pl.DataFrame,
	predictions: pl.DataFrame,
	ks: tuple[int, ...] = KS,
	seed: int = 0,
) -> dict[str, float]:
	"""Precision@k, Recall@k, NDCG@k and HitRate@k, averaged over searches.

	Every search has exactly one chosen option, so Recall@k equals HitRate@k,
	Precision@k equals HitRate@k / k, and the ideal DCG is 1.
	"""
	ranked = rank_options(labels, predictions, seed).filter(
		pl.col("n_options") > MIN_OPTIONS
	)
	chosen = pl.col("selected") == 1
	per_search = ranked.group_by("ranker_id").agg(
		n_chosen=chosen.sum(),
		**{f"hits_{k}": (chosen & (pl.col("rank") <= k)).sum() for k in ks},
		**{
			f"dcg_{k}": (1 / (pl.col("rank") + 1).log(2))
			.filter(chosen & (pl.col("rank") <= k))
			.sum()
			for k in ks
		},
	)
	if (per_search["n_chosen"] != 1).any():
		raise ValueError("expected exactly one chosen option per search")
	metrics = {}
	for k in ks:
		hits = per_search[f"hits_{k}"]
		metrics[f"precision_at_{k}"] = (hits / k).mean()
		metrics[f"recall_at_{k}"] = hits.mean()
		metrics[f"ndcg_at_{k}"] = per_search[f"dcg_{k}"].mean()
		metrics[f"hitrate_at_{k}"] = (hits > 0).mean()
	return metrics


def hitrate_at_3(
	labels: pl.DataFrame, predictions: pl.DataFrame, seed: int = 0
) -> float:
	return ranking_metrics(labels, predictions, ks=(3,), seed=seed)["hitrate_at_3"]


if __name__ == "__main__":
	split = sys.argv[1]
	if split not in ("val", "holdout"):
		sys.exit("usage: python -m src.score val|holdout")
	predictions = pl.read_parquet(OUTPUTS / "predictions" / f"{split}.parquet")
	print(f"hitrate_at_3 {hitrate_at_3(load_labels(split), predictions):.4f}")
