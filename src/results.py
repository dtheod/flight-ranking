"""Write results/, the committed record of the current model: its metrics and how it was made.

Usage: python -m src.results   (after training; `make all` runs it)
Writes:
  results/metrics.json   every metric for val and holdout, plus the model's settings
  results/metrics.png    all metrics against k in one chart
  results/README.md      a short summary table (shown when browsing results/ on GitHub)

Nothing here depends on the time of the run, so re-running an unchanged model leaves
results/ unchanged.
"""

import json

from src.data import ROOT
from src.score import KS
from src.track import (
	RUN_ID_FILE,
	metrics_figure,
	model_params,
	short_hash,
	split_metrics,
)

RESULTS = ROOT / "results"
SPLITS = {"val": "September 2024 (validation)", "holdout": "October 2024 (holdout)"}


def main() -> None:
	metrics = split_metrics("val") | split_metrics("holdout")
	params, _ = model_params()
	model = {
		"mlflow_run_id": RUN_ID_FILE.read_text().strip()
		if RUN_ID_FILE.exists()
		else None,
		"train_model.py_sha": short_hash(
			(ROOT / "src" / "train_model.py").read_bytes()
		),
		"features.py_sha": short_hash((ROOT / "src" / "features.py").read_bytes()),
		**params,
	}
	by_split = {
		split: {
			k.removeprefix(f"{split}_"): round(v, 4)
			for k, v in metrics.items()
			if k.startswith(f"{split}_")
		}
		for split in SPLITS
	}

	RESULTS.mkdir(exist_ok=True)
	(RESULTS / "metrics.json").write_text(
		json.dumps({"model": model, "metrics": by_split}, indent=2) + "\n"
	)
	metrics_figure(metrics, "Current model").savefig(RESULTS / "metrics.png")

	rows = [
		f"| {label} | "
		+ " | ".join(
			f"{by_split[split][f'{name}_at_{k}']:.4f}"
			for split in SPLITS
			for k in (3, 10)
		)
		+ " |"
		for name, label in [
			("hitrate", "HitRate"),
			("ndcg", "NDCG"),
			("precision", "Precision"),
		]
	]
	model_line = (
		f"Model: {model['n_models']} LightGBM `{model['objective']}` models of "
		f"{model['num_trees']} trees on {model['n_features']} features "
		f"(`train_model.py` {model['train_model.py_sha']}, MLflow run "
		f"`{model['mlflow_run_id']}`). Every metric for k = {', '.join(map(str, KS))} "
		"is in [metrics.json](metrics.json)."
	)
	lines = [
		"# Results of the current model",
		"",
		"Written by `make all` (`python -m src.results`); do not edit by hand.",
		"Searches with more than 10 options only. Recall@k equals HitRate@k here.",
		"",
		f"| metric | {SPLITS['val']} @3 | @10 | {SPLITS['holdout']} @3 | @10 |",
		"|---|---|---|---|---|",
		*rows,
		"",
		"![All metrics against k](metrics.png)",
		"",
		model_line,
	]
	(RESULTS / "README.md").write_text("\n".join(lines) + "\n")
	hit3 = {split: by_split[split]["hitrate_at_3"] for split in SPLITS}
	print(
		f"results written to results/: HitRate@3 val {hit3['val']:.4f}, "
		f"holdout {hit3['holdout']:.4f}"
	)


if __name__ == "__main__":
	main()
