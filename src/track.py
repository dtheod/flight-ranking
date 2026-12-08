"""Log a trained ranker to MLflow: metrics (plus one chart of them all), training params,
feature set, code and models.

Usage:
  python -m src.track val       new run with validation metrics; its id goes to
                                outputs/mlflow_run_id.txt
  python -m src.track holdout   add holdout metrics to that run

It reads only what training left on disk (outputs/models/*.txt and
outputs/predictions/), so it keeps working whatever src/train_model.py looks like.
Browse runs with `make mlflow`.
"""

import hashlib
import os
import subprocess
import sys

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import polars as pl

from src.data import OUTPUTS, ROOT, load_labels
from src.score import KS, ranking_metrics

EXPERIMENT = "flight-ranking-sample"
TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
RUN_ID_FILE = OUTPUTS / "mlflow_run_id.txt"
LOGGED_PARAMS = (
	"objective",
	"learning_rate",
	"num_leaves",
	"min_data_in_leaf",
	"feature_fraction",
	"bagging_fraction",
	"lambda_l1",
	"lambda_l2",
	"max_depth",
	"lambdarank_truncation_level",
)
FIGURE = "metrics.png"
# metric -> (label, colour, marker). Recall@k equals HitRate@k here, so they share a line.
CURVES = {
	"hitrate": ("HitRate@k = Recall@k", "#257de0", "o"),
	"ndcg": ("NDCG@k", "#f47230", "s"),
	"precision": ("Precision@k", "#00b894", "^"),
}
SPLIT_STYLES = {"val": ("September (val)", "-"), "holdout": ("October (holdout)", "--")}


def short_hash(data: bytes) -> str:
	return hashlib.sha256(data).hexdigest()[:12]


def git(*args: str) -> str:
	return subprocess.run(
		["git", *args], check=False, cwd=ROOT, capture_output=True, text=True
	).stdout.strip()


def split_metrics(split: str) -> dict[str, float]:
	predictions = pl.read_parquet(OUTPUTS / "predictions" / f"{split}.parquet")
	metrics = ranking_metrics(load_labels(split), predictions)
	return {f"{split}_{name}": value for name, value in metrics.items()}


def metrics_figure(metrics: dict[str, float], title: str) -> plt.Figure:
	"""All ranking metrics against k in one chart; one line per metric and split."""
	ink, muted = "#191919", "#666666"
	fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
	for split, (_, style) in SPLIT_STYLES.items():
		for metric, (_, colour, marker) in CURVES.items():
			ys = [metrics.get(f"{split}_{metric}_at_{k}") for k in KS]
			if None in ys:
				continue
			ax.plot(KS, ys, style, color=colour, marker=marker, markersize=6, lw=2)
			if split == "val":
				ax.annotate(
					CURVES[metric][0],
					(KS[-1], ys[-1]),
					xytext=(8, 0),
					textcoords="offset points",
					va="center",
					color=ink,
					fontsize=9,
				)
	# the tuning metric goes in the title
	hit3 = " · ".join(
		f"{label} {metrics[f'{s}_hitrate_at_3']:.3f}"
		for s, (label, _) in SPLIT_STYLES.items()
		if f"{s}_hitrate_at_3" in metrics
	)
	handles = [
		plt.Line2D([], [], color=c, marker=m, lw=2, label=label)
		for label, c, m in CURVES.values()
	] + [
		plt.Line2D([], [], color=muted, ls=style, lw=2, label=label)
		for split, (label, style) in SPLIT_STYLES.items()
		if f"{split}_hitrate_at_3" in metrics
	]
	ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9)
	ax.set_xticks(KS)
	ax.set_xlim(0.5, KS[-1] + 3.5)
	ax.set_ylim(0, 1)
	ax.set_xlabel("k (top-k cutoff)", color=muted)
	ax.set_ylabel("score (searches with > 10 options)", color=muted)
	ax.set_title(f"{title}\nHitRate@3: {hit3}", loc="left", color=ink, fontsize=11)
	ax.grid(axis="y", color="#e6e6e6", lw=0.8)
	ax.tick_params(colors=muted)
	for side in ("top", "right"):
		ax.spines[side].set_visible(False)
	for side in ("left", "bottom"):
		ax.spines[side].set_color("#cccccc")
	fig.tight_layout()
	return fig


def model_params() -> tuple[dict, list[str]]:
	"""Params and feature names read from the saved LightGBM models (empty if none)."""
	files = sorted((OUTPUTS / "models").glob("*.txt"))
	if not files:
		return {}, []
	boosters = [lgb.Booster(model_file=str(f)) for f in files]
	first = boosters[0]
	features = first.feature_name()
	params = {k: first.params[k] for k in LOGGED_PARAMS if k in first.params}
	params |= {
		"n_models": len(boosters),
		"num_trees": first.num_trees(),
		"n_features": len(features),
		"feature_set": short_hash("\n".join(sorted(features)).encode()),
	}
	return params, features


def log_new_run() -> None:
	params, features = model_params()
	code = {
		p.name: p
		for p in (ROOT / "src" / "train_model.py", ROOT / "src" / "features.py")
	}
	tags = {
		"source": os.environ.get("TRACK_SOURCE", "manual"),
		"git_commit": git("rev-parse", "--short", "HEAD"),
		**{f"{name}_sha": short_hash(path.read_bytes()) for name, path in code.items()},
	}
	metrics = split_metrics("val")
	run_name = f"{tags['source']}-{tags['train_model.py_sha']}"
	with mlflow.start_run(run_name=run_name) as run:
		mlflow.set_tags(tags)
		mlflow.log_params(params)
		mlflow.log_metrics(metrics)
		mlflow.log_figure(metrics_figure(metrics, run_name), FIGURE)
		mlflow.log_text("\n".join(features), "feature_names.txt")
		for path in code.values():
			mlflow.log_artifact(str(path), "code")
		for path in sorted((OUTPUTS / "models").glob("*.txt")):
			mlflow.log_artifact(str(path), "models")
	RUN_ID_FILE.write_text(run.info.run_id)
	print(f"MLflow run {run.info.run_id} ({EXPERIMENT})")
	print_metrics(metrics)


def log_holdout() -> None:
	run_id = RUN_ID_FILE.read_text().strip()
	metrics = split_metrics("holdout")
	with mlflow.start_run(run_id=run_id) as run:
		mlflow.log_metrics(metrics)
		# redraw with both splits; replaces the val-only figure
		logged = mlflow.get_run(run_id).data.metrics
		mlflow.log_figure(metrics_figure(logged, run.info.run_name), FIGURE)
	print(f"MLflow run {run_id}: holdout metrics added")
	print_metrics(metrics)


def print_metrics(metrics: dict[str, float]) -> None:
	for name, value in metrics.items():
		print(f"  {name:<24} {value:.4f}")


def setup() -> None:
	mlflow.set_tracking_uri(TRACKING_URI)
	if mlflow.get_experiment_by_name(EXPERIMENT) is None:
		mlflow.create_experiment(
			EXPERIMENT, artifact_location=(ROOT / "mlruns").as_uri()
		)
	mlflow.set_experiment(EXPERIMENT)


if __name__ == "__main__":
	split = sys.argv[1] if len(sys.argv) > 1 else ""
	if split not in ("val", "holdout"):
		sys.exit("usage: python -m src.track val|holdout")
	setup()
	if split == "val":
		log_new_run()
	else:
		log_holdout()
