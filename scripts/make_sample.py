"""Create a search-level sample of train/test for fast experimentation.

Whole searches (ranker_id) are sampled so every kept search has all of its options
(and, in train, its single selected row). Output: data/sample/{train,test}.parquet

Usage: python scripts/make_sample.py
"""

from pathlib import Path

import polars as pl

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA / "sample"
FRACTION = 0.10
SEED = 42


def sample_searches(src: Path, dst: Path) -> None:
	lf = pl.scan_parquet(src)
	# sort before sampling so the result is deterministic for a given seed
	ids = lf.select(pl.col("ranker_id").unique().sort()).collect()["ranker_id"]
	kept = ids.sample(fraction=FRACTION, seed=SEED)
	lf.filter(pl.col("ranker_id").is_in(kept.implode())).sink_parquet(dst)
	rows = pl.scan_parquet(dst).select(pl.len()).collect().item()
	print(
		f"{src.name}: kept {kept.len():,} of {ids.len():,} searches, {rows:,} rows -> {dst}"
	)


if __name__ == "__main__":
	OUT.mkdir(exist_ok=True)
	for name in ("train", "test"):
		sample_searches(DATA / f"{name}.parquet", OUT / f"{name}.parquet")
