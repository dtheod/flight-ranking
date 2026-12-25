"""Paired HitRate@3 comparisons: per-search hits, bootstrap CI, randomization test.

Usage: python -m src.compare val|holdout

Reads labels, feature columns for the "shortest, then cheapest" baseline, the
ensemble predictions in outputs/predictions/<split>.parquet, and any per-seed
files <split>_seed*.parquet written by training. Writes per-search HitRate@3 to
outputs/hits/<split>.parquet and prints each comparison.

HitRate@3 is the repo scorer (`src.score`): searches with more than 10 options,
ties broken randomly with seed 0. The paired randomization test follows ranx's
Fisher randomization (swap the two runs independently on each search). ranx
`hit_rate@3` matches this metric when scores have no ties; ranx does not apply
the >10-option filter and does not break ties with this scorer's random seed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import FEATURES_DIR, OUTPUTS, load_labels
from src.score import hitrate_at_3, per_search_hitrate_at_3

HITS_DIR = OUTPUTS / "hits"
PREDICTIONS_DIR = OUTPUTS / "predictions"
BASELINE = "shortest_then_cheapest"
MODEL = "lambdarank"
N_BOOTSTRAP = 2000
N_PERMUTATIONS = 10000
STAT_SEED = 0
SCORE_SEED = 0


def shortest_then_cheapest_predictions(frame: pd.DataFrame) -> pd.DataFrame:
	"""Scores for the rule: shorter `total_dur_min`, then cheaper `totalPrice`.

	Equal duration and price share a score so `rank_options` breaks those ties
	with the same random seed as every other run. Missing duration or price
	ranks last.
	"""
	tmp = frame[["Id", "ranker_id", "total_dur_min", "totalPrice"]].copy()
	tmp["_dur"] = tmp["total_dur_min"].fillna(np.inf)
	tmp["_price"] = tmp["totalPrice"].fillna(np.inf)
	tmp = tmp.sort_values(["ranker_id", "_dur", "_price", "Id"], kind="mergesort")
	changed = (
		tmp["ranker_id"].ne(tmp["ranker_id"].shift())
		| tmp["_dur"].ne(tmp["_dur"].shift())
		| tmp["_price"].ne(tmp["_price"].shift())
	)
	# 0, -1, -2, ... within each search; higher score ranks first
	tmp["score"] = -(changed.groupby(tmp["ranker_id"]).cumsum() - 1).astype("float64")
	return tmp[["Id", "score"]].reset_index(drop=True)


def paired_bootstrap_ci(
	diff: np.ndarray,
	n_bootstrap: int = N_BOOTSTRAP,
	seed: int = STAT_SEED,
	alpha: float = 0.05,
) -> tuple[float, float]:
	"""Percentile interval for the mean paired difference, resampling searches."""
	rng = np.random.default_rng(seed)
	n = len(diff)
	index = rng.integers(0, n, size=(n_bootstrap, n))
	means = diff[index].mean(axis=1)
	lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
	return float(lo), float(hi)


def paired_randomization_pvalue(
	hits_a: np.ndarray,
	hits_b: np.ndarray,
	n_permutations: int = N_PERMUTATIONS,
	seed: int = STAT_SEED,
) -> float:
	"""Two-sided paired randomization p-value (ranx Fisher test on per-search scores).

	On each search the two runs' HitRate@3 values are swapped with probability
	1/2. The p-value is the share of permutations whose absolute mean difference
	is at least as large as the observed absolute mean difference.
	"""
	diff = np.asarray(hits_a, dtype=float) - np.asarray(hits_b, dtype=float)
	observed = abs(float(diff.mean()))
	rng = np.random.default_rng(seed)
	signs = rng.choice(np.array([-1.0, 1.0]), size=(n_permutations, len(diff)))
	perm = np.abs((signs * diff).mean(axis=1))
	return float((perm >= observed - 1e-15).mean())


def compare_hit_vectors(
	hits_a: pd.Series,
	hits_b: pd.Series,
	n_bootstrap: int = N_BOOTSTRAP,
	n_permutations: int = N_PERMUTATIONS,
	seed: int = STAT_SEED,
) -> dict[str, float]:
	"""Difference in mean HitRate@3, paired bootstrap 95% CI, randomization p-value."""
	aligned = pd.concat({"a": hits_a, "b": hits_b}, axis=1, join="inner")
	if aligned.empty or aligned.isna().any().any():
		raise ValueError("per-search HitRate@3 series must share the same searches")
	if len(aligned) != len(hits_a) or len(aligned) != len(hits_b):
		raise ValueError("per-search HitRate@3 series must share the same searches")
	a = aligned["a"].to_numpy()
	b = aligned["b"].to_numpy()
	diff = a - b
	lo, hi = paired_bootstrap_ci(diff, n_bootstrap=n_bootstrap, seed=seed)
	return {
		"n_searches": float(len(aligned)),
		"hitrate_at_3_a": float(a.mean()),
		"hitrate_at_3_b": float(b.mean()),
		"difference": float(diff.mean()),
		"bootstrap_ci_low": lo,
		"bootstrap_ci_high": hi,
		"randomization_p": paired_randomization_pvalue(
			a, b, n_permutations=n_permutations, seed=seed
		),
	}


def _read_predictions(path: Path) -> pd.DataFrame:
	if not path.exists():
		raise FileNotFoundError(path)
	return pd.read_parquet(path)


def collect_runs(split: str) -> dict[str, pd.DataFrame]:
	"""Prediction frames for the ensemble, each saved seed, and the baseline."""
	runs = {MODEL: _read_predictions(PREDICTIONS_DIR / f"{split}.parquet")}
	for path in sorted(PREDICTIONS_DIR.glob(f"{split}_seed*.parquet")):
		runs[path.stem.removeprefix(f"{split}_")] = _read_predictions(path)
	features = pd.read_parquet(
		FEATURES_DIR / f"{split}.parquet",
		columns=["Id", "ranker_id", "total_dur_min", "totalPrice"],
	)
	runs[BASELINE] = shortest_then_cheapest_predictions(features)
	return runs


def per_search_hits_table(
	labels: pd.DataFrame, runs: dict[str, pd.DataFrame], seed: int = SCORE_SEED
) -> pd.DataFrame:
	"""One row per scored search; one HitRate@3 column per run."""
	columns = {
		name: per_search_hitrate_at_3(labels, preds, seed=seed)
		for name, preds in runs.items()
	}
	table = pd.DataFrame(columns)
	table.index.name = "ranker_id"
	return table.sort_index()


def save_hits(split: str, table: pd.DataFrame) -> Path:
	HITS_DIR.mkdir(parents=True, exist_ok=True)
	path = HITS_DIR / f"{split}.parquet"
	table.reset_index().to_parquet(path, index=False)
	return path


def format_comparison(name_a: str, name_b: str, stats: dict[str, float]) -> str:
	return (
		f"{name_a} vs {name_b}: "
		f"HitRate@3 {stats['hitrate_at_3_a']:.4f} vs {stats['hitrate_at_3_b']:.4f}; "
		f"difference {stats['difference']:+.4f}; "
		f"paired bootstrap 95% CI [{stats['bootstrap_ci_low']:+.4f}, {stats['bootstrap_ci_high']:+.4f}]; "
		f"paired randomization p={stats['randomization_p']:.4f} "
		f"(n={int(stats['n_searches'])})"
	)


def comparisons_for_table(
	table: pd.DataFrame,
) -> list[tuple[str, str, dict[str, float]]]:
	"""LambdaRank vs baseline, then every pair of seed runs."""
	pairs: list[tuple[str, str]] = []
	if MODEL in table.columns and BASELINE in table.columns:
		pairs.append((MODEL, BASELINE))
	seeds = sorted(c for c in table.columns if c.startswith("seed"))
	for i, left in enumerate(seeds):
		for right in seeds[i + 1 :]:
			pairs.append((left, right))
	return [(a, b, compare_hit_vectors(table[a], table[b])) for a, b in pairs]


def run_split(split: str) -> pd.DataFrame:
	labels = load_labels(split)
	runs = collect_runs(split)
	table = per_search_hits_table(labels, runs)
	# Mean of per-search hits must match the tuning metric for the ensemble.
	model_mean = float(table[MODEL].mean())
	scorer_mean = hitrate_at_3(labels, runs[MODEL], seed=SCORE_SEED)
	if abs(model_mean - scorer_mean) > 1e-12:
		raise RuntimeError(
			f"per-search HitRate@3 mean {model_mean} != scorer {scorer_mean}"
		)
	path = save_hits(split, table)
	print(f"wrote {path} ({len(table):,} scored searches)")
	if not any(c.startswith("seed") for c in table.columns):
		print("no per-seed prediction files found; re-run training to compare seeds")
	for name_a, name_b, stats in comparisons_for_table(table):
		print(format_comparison(name_a, name_b, stats))
	return table


if __name__ == "__main__":
	split = sys.argv[1] if len(sys.argv) > 1 else ""
	if split not in ("val", "holdout"):
		sys.exit("usage: python -m src.compare val|holdout")
	missing = [
		p
		for p in (
			PREDICTIONS_DIR / f"{split}.parquet",
			FEATURES_DIR / f"{split}.parquet",
		)
		if not p.exists()
	]
	if missing:
		sys.exit(
			"missing "
			+ ", ".join(str(p) for p in missing)
			+ ". Download the Kaggle FlightRank data, then run `make all` "
			"(see README: Data and splits)."
		)
	run_split(split)
