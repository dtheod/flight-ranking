"""Feature engineering for FlightRank: one row per flight option, grouped by `ranker_id`.

- `build_features(raw)`: option, within-search, itinerary/fare and traveller features.
- `add_history_features(features, history)`: traveller and company history, using only
  choices made strictly before each search's `requestDate`.

`FEATURE_GROUPS` lists the model features by group (used for ablations). Columns not in
it (`Id`, `ranker_id`, `profileId`, `companyID`, `requestDate`, `carrier0`, `itinerary`,
`selected`) are keys or the label and must not be fed to a model.
"""

import numpy as np
import pandas as pd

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


def _minutes(duration: pd.Series) -> pd.Series:
	"""'[d.]HH:MM:SS' -> minutes (NaN where missing)."""
	parts = duration.str.extract(r"^(?:(\d+)\.)?(\d+):(\d+):(\d+)$").astype(float)
	days, hours, minutes = parts[0].fillna(0), parts[1], parts[2]
	return days * 1440 + hours * 60 + minutes


def _n_segments(raw: pd.DataFrame, leg: int) -> pd.Series:
	"""Number of flight segments in a leg (a segment exists if it has a duration)."""
	return raw.filter(regex=rf"^legs{leg}_segments\d_duration$").notna().sum(axis=1)


def _hour(t: pd.Series) -> pd.Series:
	return t.dt.hour + t.dt.minute / 60


def _days(delta: pd.Series) -> pd.Series:
	"""Time difference in days, counting whole minutes only."""
	return np.trunc(delta.dt.total_seconds() / 60) / 1440


def _pct_rank(df: pd.DataFrame, col: str, by: list[str]) -> pd.Series:
	"""0 = smallest in the group, 1 = largest (ties share the lowest rank)."""
	group = df.groupby(by, dropna=False)[col]
	rank = group.rank(method="min") - 1
	size = group.transform("size")
	# a group of one option gets 0 instead of 0 / 0
	return (rank / (size - 1)).mask((size == 1) & rank.notna(), 0.0)


def _itinerary_id(raw: pd.DataFrame) -> np.ndarray:
	"""Same flights (possibly different fares) -> same itinerary id."""
	flights = (
		raw.filter(regex=r"^legs[01]_segments\d_flightNumber$")
		.assign(dep0=raw["legs0_departureAt"], dep1=raw["legs1_departureAt"])
		.fillna("")
	)
	key = flights.iloc[:, 0].str.cat(flights.iloc[:, 1:], sep="|")
	return pd.util.hash_pandas_object(key, index=False).to_numpy()


def _option_features(df: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
	"""Attributes of the option itself (price, legs, cabin, fare rules, traveller)."""
	one_way = raw["legs1_duration"].isna()
	carrier0 = raw["legs0_segments0_marketingCarrier_code"]
	# quantity is pieces or kg depending on weightMeasurementType; > 0 means a checked bag
	# either way. NaN when the allowance is unknown.
	bags = raw["legs0_segments0_baggageAllowance_quantity"]
	ff_programmes = raw["frequentFlyer"].str.split(
		"/"
	)  # NaN when the traveller has none
	return df.assign(
		row_pos=raw.groupby("ranker_id").cumcount(),
		tax_share=raw["taxes"] / raw["totalPrice"],
		dur0_min=_minutes(raw["legs0_duration"]),
		dur1_min=_minutes(raw["legs1_duration"]),
		one_way=one_way,
		stops0=_n_segments(raw, 0) - 1,
		stops1=(_n_segments(raw, 1) - 1).where(~one_way),
		cabin0=raw["legs0_segments0_cabinClass"],
		cabin1=raw["legs1_segments0_cabinClass"],
		max_cabin=raw.filter(regex=r"^legs\d_segments\d_cabinClass$").max(axis=1),
		carrier0=carrier0,
		codeshare0=carrier0 != raw["legs0_segments0_operatingCarrier_code"],
		seats0=raw["legs0_segments0_seatsAvailable"],
		has_bag0=(bags > 0).astype(float).where(bags.notna()),
		is_policy=raw["pricingInfo_isAccessTP"],
		cancellable=raw["miniRules0_statusInfos"],
		cancel_fee=raw["miniRules0_monetaryAmount"],
		exchangeable=raw["miniRules1_statusInfos"],
		exchange_fee=raw["miniRules1_monetaryAmount"],
		has_corporate_tariff=raw["corporateTariffCode"].notna(),
		n_ff=ff_programmes.str.len().fillna(0),
		carrier_in_ff=[
			isinstance(programmes, list) and carrier in programmes
			for programmes, carrier in zip(ff_programmes, carrier0, strict=True)
		],
		itinerary=_itinerary_id(raw),
	)


def _time_features(df: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
	"""Totals over both legs, departure/arrival hours, lead time and length of stay."""
	dep0, arr0, dep1, arr1 = (
		pd.to_datetime(raw[f"legs{leg}_{event}At"], format="ISO8601")
		for leg, event in [
			(0, "departure"),
			(0, "arrival"),
			(1, "departure"),
			(1, "arrival"),
		]
	)
	return df.assign(
		total_dur_min=df["dur0_min"] + df["dur1_min"].fillna(0),
		total_stops=df["stops0"] + df["stops1"].fillna(0),
		dep0_hour=_hour(dep0),
		arr0_hour=_hour(arr0),
		dep1_hour=_hour(dep1),
		arr1_hour=_hour(arr1),
		dep0_weekday=dep0.dt.day_of_week + 1,  # Monday = 1 ... Sunday = 7
		overnight0=arr0.dt.normalize() != dep0.dt.normalize(),
		lead_days=_days(dep0 - df["requestDate"]),
		stay_days=_days(dep1 - arr0),
		req_hour=_hour(df["requestDate"]),
		req_weekday=df["requestDate"].dt.day_of_week + 1,
	)


def _search_features(df: pd.DataFrame) -> pd.DataFrame:
	"""Position of the option within its search (price and duration vs the others)."""
	search = df.groupby("ranker_id")
	price, duration = df["totalPrice"], df["total_dur_min"]
	cheapest = search["totalPrice"].transform("min")
	shortest = search["total_dur_min"].transform("min")
	return df.assign(
		n_options=search["Id"].transform("size"),
		row_pct=_pct_rank(df, "row_pos", ["ranker_id"]),
		price_pct=_pct_rank(df, "totalPrice", ["ranker_id"]),
		price_ratio_min=price / cheapest,
		log_price_vs_median=np.log(price)
		- np.log(search["totalPrice"].transform("median")),
		is_cheapest=price == cheapest,
		dur_pct=_pct_rank(df, "total_dur_min", ["ranker_id"]),
		dur_ratio_min=duration / shortest,
		is_shortest=duration == shortest,
	)


def _policy_and_carrier_features(df: pd.DataFrame) -> pd.DataFrame:
	"""Cheapest within the travel policy, cheapest direct option, and carrier share."""
	price = df["totalPrice"]
	# the policy flag is missing for some options, so use nullable booleans,
	# where "unknown and False" is False and "unknown and True" stays unknown
	policy = df["is_policy"].astype("Float64").eq(1)
	in_policy = policy.fillna(False).astype(bool)
	cheapest_in_policy = (
		price.where(in_policy).groupby(df["ranker_id"]).transform("min")
	)
	direct = df["total_stops"] == 0
	cheapest_direct = price.where(direct).groupby(df["ranker_id"]).transform("min")
	return df.assign(
		policy_price_pct=_pct_rank(df, "totalPrice", ["ranker_id", "is_policy"]).where(
			in_policy
		),
		is_cheapest_policy=policy
		& price.astype("Float64").eq(cheapest_in_policy.astype("Float64")),
		is_cheapest_direct=direct & (price == cheapest_direct),
		carrier_share=df.groupby(["ranker_id", "carrier0"])["Id"].transform("size")
		/ df["n_options"],
	)


def _itinerary_features(df: pd.DataFrame) -> pd.DataFrame:
	"""Itinerary vs fare: how many fares share the same flights, and how they compare."""
	itinerary = df.groupby(["ranker_id", "itinerary"])["totalPrice"]
	itin_min_price = itinerary.transform("min")
	n_itineraries = df.groupby("ranker_id")["itinerary"].transform("nunique")
	# rank of the itinerary's cheapest fare among the search's itineraries (0 = cheapest)
	itin_rank = itin_min_price.groupby(df["ranker_id"]).rank(method="dense") - 1
	return df.assign(
		n_itineraries=n_itineraries,
		fares_in_itin=itinerary.transform("size"),
		fare_rank_in_itin=itinerary.rank(method="min"),
		price_over_itin_min=df["totalPrice"] - itin_min_price,
		itin_price_pct=(itin_rank / (n_itineraries - 1)).mask(n_itineraries == 1, 0.0),
	)


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
	"""Raw train/test rows -> one feature row per option, in the original row order."""
	label = ["selected"] if "selected" in raw.columns else []
	keys = ["Id", "ranker_id", "profileId", "companyID", "requestDate", *label]
	return (
		raw[[*keys, "totalPrice", "taxes", "isVip", "sex"]]
		.pipe(_option_features, raw)
		.pipe(_time_features, raw)
		.pipe(_search_features)
		.pipe(_policy_and_carrier_features)
		.pipe(_itinerary_features)
	)


def add_history_features(features: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
	"""Add traveller/company history from `history`, the chosen rows of labelled searches.

	`history` must have the `build_features` columns (filtered to `selected == 1`). For
	each search only history rows with an earlier `requestDate` are used. To mimic the
	test set, pass only choices whose labels would be known at prediction time.
	"""
	h = (
		history[
			[
				"profileId",
				"companyID",
				"requestDate",
				"carrier0",
				"price_pct",
				"dep0_hour",
			]
		]
		.assign(direct=(history["total_stops"] == 0).astype(float))
		.sort_values("requestDate", kind="stable")
	)

	def past_choices(
		left: pd.DataFrame, keys: list[str], prefix: str, sums: tuple[str, ...] = ()
	) -> pd.DataFrame:
		"""Add to `left` how many choices (and running sums) per `keys` were made
		strictly before each row's requestDate: `{prefix}_n`, `_{prefix}_{sum}`."""
		group = h.groupby(keys)
		totals = h[[*keys, "requestDate"]].assign(
			**{f"{prefix}_n": group.cumcount() + 1},
			**{f"_{prefix}_{c}": group[c].cumsum() for c in sums},
		)
		return pd.merge_asof(
			left, totals, on="requestDate", by=keys, allow_exact_matches=False
		)

	# per search: the traveller's and the company's earlier choices
	searches = (
		features[["ranker_id", "profileId", "companyID", "requestDate"]]
		.drop_duplicates("ranker_id")
		.sort_values("requestDate", kind="stable")
		.pipe(past_choices, ["profileId"], "hist", ("price_pct", "dep0_hour", "direct"))
		.pipe(past_choices, ["companyID"], "comp")
		.assign(
			_hist_price_pct=lambda s: s["_hist_price_pct"] / s["hist_n"],
			_hist_dep0_hour=lambda s: s["_hist_dep0_hour"] / s["hist_n"],
			hist_direct_share=lambda s: s["_hist_direct"] / s["hist_n"],
			hist_n=lambda s: s["hist_n"].fillna(0),
			comp_n=lambda s: s["comp_n"].fillna(0),
		)
		.loc[
			:,
			[
				"ranker_id",
				"hist_n",
				"comp_n",
				"_hist_price_pct",
				"_hist_dep0_hour",
				"hist_direct_share",
			],
		]
	)

	# per option: how often the traveller / company chose this option's carrier before
	carriers = (
		features[["Id", "profileId", "companyID", "carrier0", "requestDate"]]
		.sort_values("requestDate", kind="stable")
		.pipe(past_choices, ["profileId", "carrier0"], "pc")
		.pipe(past_choices, ["companyID", "carrier0"], "cc")
		.loc[:, ["Id", "pc_n", "cc_n"]]
	)

	return (
		features.merge(searches, on="ranker_id", how="left")
		.merge(carriers, on="Id", how="left")
		.assign(
			hist_carrier_share=lambda d: (d["pc_n"].fillna(0) / d["hist_n"]).where(
				d["hist_n"] > 0
			),
			comp_carrier_share=lambda d: (d["cc_n"].fillna(0) / d["comp_n"]).where(
				d["comp_n"] > 0
			),
			price_pct_vs_hist=lambda d: d["price_pct"] - d["_hist_price_pct"],
			dep0_hour_vs_hist=lambda d: (d["dep0_hour"] - d["_hist_dep0_hour"]).abs(),
		)
		.drop(columns=["pc_n", "cc_n", "_hist_price_pct", "_hist_dep0_hour"])
	)
