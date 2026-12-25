"""Fixed scorer: ranking metrics of saved predictions. Not edited during tuning.

Usage: python -m src.score val|holdout
Reads outputs/predictions/<split>.parquet (columns Id, score; higher = better) and
prints one line: `hitrate_at_3 <value>` (the tuning metric).

All metrics are averaged over searches with more than 10 options (the competition's
rule). Ties are broken randomly with a fixed seed, so constant scores earn nothing.
"""

import sys

import numpy as np
import pandas as pd

from src.data import OUTPUTS, load_labels

MIN_OPTIONS = 10
KS = (1, 3, 5, 10)


def rank_options(
	labels: pd.DataFrame, predictions: pd.DataFrame, seed: int = 0
) -> pd.DataFrame:
	"""Labels with each option's rank in its search (1 = highest score)."""
	scored = labels.merge(predictions[["Id", "score"]], on="Id", how="left")
	bad = int((~np.isfinite(scored["score"])).sum())  # missing scores are NaN
	if bad or predictions["Id"].duplicated().any():
		raise ValueError(
			f"predictions must hold one finite score per Id ({bad} of {len(labels)} missing or not finite)"
		)
	return (
		# a random order among equal scores, so ties are not broken by row order
		scored.assign(_tiebreak=np.random.default_rng(seed).permutation(len(scored)))
		.sort_values(["ranker_id", "score", "_tiebreak"], ascending=[True, False, True])
		.assign(
			rank=lambda d: d.groupby("ranker_id").cumcount() + 1,
			n_options=lambda d: d.groupby("ranker_id")["Id"].transform("size"),
		)
	)


def ranking_metrics(
	labels: pd.DataFrame,
	predictions: pd.DataFrame,
	ks: tuple[int, ...] = KS,
	seed: int = 0,
) -> dict[str, float]:
	"""Precision@k, Recall@k, NDCG@k and HitRate@k, averaged over searches.

	Every search has exactly one chosen option, so Recall@k equals HitRate@k,
	Precision@k equals HitRate@k / k, and the ideal DCG is 1.
	"""
	ranked = rank_options(labels, predictions, seed).loc[
		lambda d: d["n_options"] > MIN_OPTIONS
	]
	chosen = ranked[ranked["selected"] == 1]
	n_chosen = chosen.groupby("ranker_id").size()
	if len(n_chosen) != ranked["ranker_id"].nunique() or (n_chosen != 1).any():
		raise ValueError("expected exactly one chosen option per search")
	rank = chosen["rank"]  # rank of the chosen option, one value per search
	metrics = {}
	for k in ks:
		hit = rank <= k
		metrics[f"precision_at_{k}"] = float((hit / k).mean())
		metrics[f"recall_at_{k}"] = float(hit.mean())
		metrics[f"ndcg_at_{k}"] = float((hit / np.log2(rank + 1)).mean())
		metrics[f"hitrate_at_{k}"] = float(hit.mean())
	return metrics


def per_search_hitrate_at_3(
	labels: pd.DataFrame, predictions: pd.DataFrame, seed: int = 0
) -> pd.Series:
	"""HitRate@3 of each scored search (1 if the chosen option is in the top 3).

	Uses the same ranking, tie-break seed and >10-option filter as `hitrate_at_3`.
	The mean of this series equals `hitrate_at_3` on the same inputs.
	"""
	ranked = rank_options(labels, predictions, seed).loc[
		lambda d: d["n_options"] > MIN_OPTIONS
	]
	chosen = ranked[ranked["selected"] == 1]
	n_chosen = chosen.groupby("ranker_id").size()
	if len(n_chosen) != ranked["ranker_id"].nunique() or (n_chosen != 1).any():
		raise ValueError("expected exactly one chosen option per search")
	hits = (chosen["rank"] <= 3).astype("float64")
	return pd.Series(
		hits.to_numpy(),
		index=pd.Index(chosen["ranker_id"].to_numpy(), name="ranker_id"),
		name="hitrate_at_3",
	).sort_index()


def hitrate_at_3(
	labels: pd.DataFrame, predictions: pd.DataFrame, seed: int = 0
) -> float:
	return ranking_metrics(labels, predictions, ks=(3,), seed=seed)["hitrate_at_3"]


if __name__ == "__main__":
	split = sys.argv[1]
	if split not in ("val", "holdout"):
		sys.exit("usage: python -m src.score val|holdout")
	predictions = pd.read_parquet(OUTPUTS / "predictions" / f"{split}.parquet")
	print(f"hitrate_at_3 {hitrate_at_3(load_labels(split), predictions):.4f}")
