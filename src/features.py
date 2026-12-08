"""Feature engineering for FlightRank: one row per flight option, grouped by `ranker_id`.

- `build_features(raw)`: option, within-search, itinerary/fare and traveller features.
- `add_history_features(features, history)`: traveller and company history, using only
  choices made strictly before each search's `requestDate`.

`FEATURE_GROUPS` lists the model features by group (used for ablations). Columns not in
it (`Id`, `ranker_id`, `profileId`, `companyID`, `requestDate`, `carrier0`, `itinerary`,
`selected`) are keys or the label and must not be fed to a model.
"""

import polars as pl

FEATURE_GROUPS: dict[str, list[str]] = {
	"base": [
		"totalPrice",
		"taxes",
		"tax_share",
		"dur0_min",
		"dur1_min",
		"total_dur_min",
		"stops0",
		"stops1",
		"total_stops",
		"one_way",
		"cabin0",
		"cabin1",
		"max_cabin",
		"codeshare0",
		"seats0",
		"has_bag0",
		"dep0_hour",
		"arr0_hour",
		"dep1_hour",
		"arr1_hour",
		"dep0_weekday",
		"overnight0",
		"lead_days",
		"stay_days",
		"req_hour",
		"req_weekday",
		"n_options",
		"is_policy",
		"cancellable",
		"cancel_fee",
		"exchangeable",
		"exchange_fee",
		"isVip",
		"sex",
		"has_corporate_tariff",
		"n_ff",
		"carrier_in_ff",
	],
	"relative": [
		"price_pct",
		"price_ratio_min",
		"log_price_vs_median",
		"is_cheapest",
		"dur_pct",
		"dur_ratio_min",
		"is_shortest",
		"policy_price_pct",
		"is_cheapest_policy",
		"is_cheapest_direct",
		"carrier_share",
	],
	"itinerary": [
		"n_itineraries",
		"fares_in_itin",
		"fare_rank_in_itin",
		"price_over_itin_min",
		"itin_price_pct",
	],
	"history": [
		"hist_n",
		"hist_carrier_share",
		"hist_direct_share",
		"price_pct_vs_hist",
		"dep0_hour_vs_hist",
		"comp_n",
		"comp_carrier_share",
	],
	"row_order": ["row_pos", "row_pct"],
}


def _minutes(col: str) -> pl.Expr:
	"""'[d.]HH:MM:SS' -> minutes."""
	parts = pl.col(col).str.extract_groups(r"^(?:(\d+)\.)?(\d+):(\d+):(\d+)$")
	return (
		parts.struct.field("1").cast(pl.Int32).fill_null(0) * 1440
		+ parts.struct.field("2").cast(pl.Int32) * 60
		+ parts.struct.field("3").cast(pl.Int32)
	)


def _n_segments(leg: int) -> pl.Expr:
	return pl.sum_horizontal(
		pl.col(f"^legs{leg}_segments\\d_duration$").is_not_null().cast(pl.Int8)
	)


def _hour(col: str) -> pl.Expr:
	return pl.col(col).dt.hour() + pl.col(col).dt.minute() / 60


def _pct_rank(col: str, over: list[str]) -> pl.Expr:
	"""0 = smallest in the partition, 1 = largest (ties share the lowest rank)."""
	rank = pl.col(col).rank("min").over(over) - 1
	return (rank / (pl.len().over(over) - 1)).fill_nan(0.0)


def build_features(raw: pl.LazyFrame) -> pl.LazyFrame:
	"""Raw train/test rows -> one feature row per option, in the original row order."""
	label = ["selected"] if "selected" in raw.collect_schema() else []
	ts = {
		c: pl.col(
			f"legs{c[-1]}_{'departureAt' if c.startswith('dep') else 'arrivalAt'}"
		).str.to_datetime()
		for c in ("dep0", "arr0", "dep1", "arr1")
	}
	ff_list = pl.col("frequentFlyer").str.split("/")

	rows = raw.select(
		"Id",
		"ranker_id",
		"profileId",
		"companyID",
		"requestDate",
		*label,
		"totalPrice",
		"taxes",
		"isVip",
		"sex",
		row_pos=pl.int_range(pl.len()).over("ranker_id"),
		tax_share=pl.col("taxes") / pl.col("totalPrice"),
		dur0_min=_minutes("legs0_duration"),
		dur1_min=_minutes("legs1_duration"),
		one_way=pl.col("legs1_duration").is_null(),
		stops0=_n_segments(0) - 1,
		stops1=pl.when(pl.col("legs1_duration").is_not_null()).then(_n_segments(1) - 1),
		cabin0=pl.col("legs0_segments0_cabinClass"),
		cabin1=pl.col("legs1_segments0_cabinClass"),
		max_cabin=pl.max_horizontal(pl.col("^legs\\d_segments\\d_cabinClass$")),
		carrier0=pl.col("legs0_segments0_marketingCarrier_code"),
		codeshare0=pl.col("legs0_segments0_marketingCarrier_code")
		!= pl.col("legs0_segments0_operatingCarrier_code"),
		seats0=pl.col("legs0_segments0_seatsAvailable"),
		# quantity is pieces or kg depending on weightMeasurementType; > 0 means a checked bag either way
		has_bag0=pl.col("legs0_segments0_baggageAllowance_quantity") > 0,
		is_policy=pl.col("pricingInfo_isAccessTP"),
		cancellable=pl.col("miniRules0_statusInfos"),
		cancel_fee=pl.col("miniRules0_monetaryAmount"),
		exchangeable=pl.col("miniRules1_statusInfos"),
		exchange_fee=pl.col("miniRules1_monetaryAmount"),
		has_corporate_tariff=pl.col("corporateTariffCode").is_not_null(),
		n_ff=ff_list.list.len().fill_null(0),
		carrier_in_ff=ff_list.list.contains(
			pl.col("legs0_segments0_marketingCarrier_code")
		).fill_null(False),
		# same flights (possibly different fares) -> same itinerary id
		itinerary=pl.concat_str(
			[
				pl.col("^legs[01]_segments\\d_flightNumber$").fill_null(""),
				pl.col("legs0_departureAt"),
				pl.col("legs1_departureAt").fill_null(""),
			],
			separator="|",
		).hash(),
		**ts,
	)

	rows = rows.with_columns(
		total_dur_min=pl.col("dur0_min") + pl.col("dur1_min").fill_null(0),
		total_stops=pl.col("stops0") + pl.col("stops1").fill_null(0),
		dep0_hour=_hour("dep0"),
		arr0_hour=_hour("arr0"),
		dep1_hour=_hour("dep1"),
		arr1_hour=_hour("arr1"),
		dep0_weekday=pl.col("dep0").dt.weekday(),
		overnight0=pl.col("arr0").dt.date() != pl.col("dep0").dt.date(),
		lead_days=(pl.col("dep0") - pl.col("requestDate")).dt.total_minutes() / 1440,
		stay_days=(pl.col("dep1") - pl.col("arr0")).dt.total_minutes() / 1440,
		req_hour=_hour("requestDate"),
		req_weekday=pl.col("requestDate").dt.weekday(),
		n_options=pl.len().over("ranker_id"),
		row_pct=_pct_rank("row_pos", ["ranker_id"]),
		_itin_min_price=pl.col("totalPrice").min().over("ranker_id", "itinerary"),
	).drop("dep0", "arr0", "dep1", "arr1")

	cheapest = pl.col("totalPrice").min().over("ranker_id")
	shortest = pl.col("total_dur_min").min().over("ranker_id")
	policy = pl.col("is_policy") == 1
	direct = pl.col("total_stops") == 0
	rows = rows.with_columns(
		# within the search
		price_pct=_pct_rank("totalPrice", ["ranker_id"]),
		price_ratio_min=pl.col("totalPrice") / cheapest,
		log_price_vs_median=pl.col("totalPrice").log()
		- pl.col("totalPrice").median().over("ranker_id").log(),
		is_cheapest=pl.col("totalPrice") == cheapest,
		dur_pct=_pct_rank("total_dur_min", ["ranker_id"]),
		dur_ratio_min=pl.col("total_dur_min") / shortest,
		is_shortest=pl.col("total_dur_min") == shortest,
		policy_price_pct=pl.when(policy).then(
			_pct_rank("totalPrice", ["ranker_id", "is_policy"])
		),
		is_cheapest_policy=policy
		& (
			pl.col("totalPrice")
			== pl.col("totalPrice").filter(policy).min().over("ranker_id")
		),
		is_cheapest_direct=direct
		& (
			pl.col("totalPrice")
			== pl.col("totalPrice").filter(direct).min().over("ranker_id")
		),
		carrier_share=pl.len().over("ranker_id", "carrier0") / pl.col("n_options"),
		# itinerary vs fare
		n_itineraries=pl.col("itinerary").n_unique().over("ranker_id"),
		fares_in_itin=pl.len().over("ranker_id", "itinerary"),
		fare_rank_in_itin=pl.col("totalPrice")
		.rank("min")
		.over("ranker_id", "itinerary"),
		price_over_itin_min=pl.col("totalPrice") - pl.col("_itin_min_price"),
		itin_price_pct=(
			(pl.col("_itin_min_price").rank("dense").over("ranker_id") - 1)
			/ (pl.col("itinerary").n_unique().over("ranker_id") - 1)
		).fill_nan(0.0),
	)
	return rows.drop("_itin_min_price")


def add_history_features(features: pl.LazyFrame, history: pl.LazyFrame) -> pl.LazyFrame:
	"""Add traveller/company history from `history`, the chosen rows of labelled searches.

	`history` must have the `build_features` columns (filtered to `selected == 1`). For
	each search only history rows with an earlier `requestDate` are used. To mimic the
	test set, pass only choices whose labels would be known at prediction time.
	"""
	h = history.select(
		"profileId",
		"companyID",
		"requestDate",
		"carrier0",
		"price_pct",
		"dep0_hour",
		direct=(pl.col("total_stops") == 0).cast(pl.Float64),
	).sort("requestDate")

	def cumulative(keys: list[str], prefix: str, sums: list[str]) -> pl.LazyFrame:
		return h.select(
			*keys,
			"requestDate",
			pl.int_range(1, pl.len() + 1).over(keys).alias(f"{prefix}_n"),
			*[pl.col(c).cum_sum().over(keys).alias(f"_{prefix}_{c}") for c in sums],
		)

	def asof(left: pl.LazyFrame, right: pl.LazyFrame, keys: list[str]) -> pl.LazyFrame:
		# last cumulative row strictly before the search's requestDate
		return left.join_asof(
			right,
			on="requestDate",
			by=keys,
			allow_exact_matches=False,
			check_sortedness=False,
		)

	searches = features.select(
		"ranker_id", "profileId", "companyID", "requestDate"
	).unique("ranker_id")
	searches = asof(
		searches.sort("requestDate"),
		cumulative(["profileId"], "hist", ["price_pct", "dep0_hour", "direct"]),
		["profileId"],
	)
	searches = asof(searches, cumulative(["companyID"], "comp", []), ["companyID"])
	searches = searches.select(
		"ranker_id",
		hist_n=pl.col("hist_n").fill_null(0),
		comp_n=pl.col("comp_n").fill_null(0),
		_hist_price_pct=pl.col("_hist_price_pct") / pl.col("hist_n"),
		_hist_dep0_hour=pl.col("_hist_dep0_hour") / pl.col("hist_n"),
		hist_direct_share=pl.col("_hist_direct") / pl.col("hist_n"),
	)

	carriers = features.select(
		"Id", "profileId", "companyID", "carrier0", "requestDate"
	).sort("requestDate")
	carriers = asof(
		carriers,
		cumulative(["profileId", "carrier0"], "pc", []),
		["profileId", "carrier0"],
	)
	carriers = asof(
		carriers,
		cumulative(["companyID", "carrier0"], "cc", []),
		["companyID", "carrier0"],
	)

	return (
		features.join(searches, on="ranker_id", how="left", maintain_order="left")
		.join(
			carriers.select("Id", "pc_n", "cc_n"),
			on="Id",
			how="left",
			maintain_order="left",
		)
		.with_columns(
			hist_carrier_share=pl.when(pl.col("hist_n") > 0).then(
				pl.col("pc_n").fill_null(0) / pl.col("hist_n")
			),
			comp_carrier_share=pl.when(pl.col("comp_n") > 0).then(
				pl.col("cc_n").fill_null(0) / pl.col("comp_n")
			),
			price_pct_vs_hist=pl.col("price_pct") - pl.col("_hist_price_pct"),
			dep0_hour_vs_hist=(pl.col("dep0_hour") - pl.col("_hist_dep0_hour")).abs(),
		)
		.drop("pc_n", "cc_n", "_hist_price_pct", "_hist_dep0_hour")
	)
