from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data/processed/v19")

MARKET_FILE = BASE_DIR / "validation_market_v19.csv"
REGIONS_FILE = BASE_DIR / "validation_regions_v19.csv"
CONTROLS_FILE = BASE_DIR / "validation_random_controls_v19.csv"

ACTUAL_OUTPUT = BASE_DIR / "validation_actual_interactions_v19.csv"
CONTROL_OUTPUT = BASE_DIR / "validation_random_interactions_v19.csv"
MANIFEST_OUTPUT = BASE_DIR / "validation_interactions_manifest_v19.json"

VALIDATION_START_INDEX = 94932

HORIZONS = [3, 6, 12]

REVERSAL_THRESHOLD_ATR = 0.25

CHUNK_SIZE = 100_000

ATR_Q25 = 2.126228
ATR_Q50 = 3.343632
ATR_Q75 = 5.322673

GROUP_COLUMNS = [
    "horizon",
    "approach",
    "time_block",
    "volatility_bin",
]


# ============================================================
# VOLATILITY CLASSIFICATION
# ============================================================

def classify_volatility(atr):

    if atr <= ATR_Q25:
        return 0

    if atr <= ATR_Q50:
        return 1

    if atr <= ATR_Q75:
        return 2

    return 3


# ============================================================
# LOAD MARKET DATA
# ============================================================

def load_market():

    print("Loading validation market data...")

    market = pd.read_csv(MARKET_FILE)

    required = [
        "time",
        "open",
        "high",
        "low",
        "close",
        "atr_14",
    ]

    missing = [
        col for col in required
        if col not in market.columns
    ]

    if missing:
        raise ValueError(
            f"Missing market columns: {missing}"
        )

    market["time"] = pd.to_datetime(
        market["time"],
        utc=True,
    )

    market = market.reset_index(drop=True)

    market["original_index"] = (
        np.arange(len(market))
        + VALIDATION_START_INDEX
    )

    if market["original_index"].duplicated().any():
        raise ValueError("Duplicate market indices.")

    if (market["atr_14"] <= 0).any():
        raise ValueError("Non-positive market ATR detected.")

    print("Market candles:", len(market))

    return market


# ============================================================
# PREPARE ACTUAL REGION OBSERVATIONS
# ============================================================

def prepare_actual_observations(market):

    print("\nLoading actual validation regions...")

    regions = pd.read_csv(REGIONS_FILE)

    regions["time"] = pd.to_datetime(
        regions["time"],
        utc=True,
    )

    required = [
        "index",
        "time",
        "region_id",
        "lower",
        "upper",
        "atr",
        "width",
        "width_atr",
    ]

    missing = [
        col for col in required
        if col not in regions.columns
    ]

    if missing:
        raise ValueError(
            f"Missing region columns: {missing}"
        )

    regions["index"] = regions["index"].astype(int)

    # Retrieve market close and ATR using original index.

    market_lookup = market[
        [
            "original_index",
            "time",
            "close",
            "atr_14",
        ]
    ].rename(
        columns={
            "original_index": "index",
            "time": "market_time",
            "atr_14": "market_atr",
        }
    )

    regions = regions.merge(
        market_lookup,
        on="index",
        how="left",
        validate="many_to_one",
    )

    if regions["close"].isna().any():
        raise ValueError(
            "Missing market close for region observations."
        )

    if not (
        regions["time"] == regions["market_time"]
    ).all():
        raise ValueError(
            "Timestamp alignment failed."
        )

    if not np.allclose(
        regions["atr"],
        regions["market_atr"],
        rtol=0,
        atol=1e-6,
    ):
        raise ValueError(
            "ATR alignment failed."
        )

    print("Timestamp alignment: PASSED")
    print("ATR alignment: PASSED")
    print("Market close retrieval: PASSED")

    # --------------------------------------------------------
    # APPROACH CLASSIFICATION
    # --------------------------------------------------------

    regions["approach"] = np.select(
        [
            regions["close"] > regions["upper"],
            regions["close"] < regions["lower"],
        ],
        [
            "From Above",
            "From Below",
        ],
        default="Already Inside",
    )

    regions["actual_distance"] = np.select(
        [
            regions["approach"] == "From Above",
            regions["approach"] == "From Below",
        ],
        [
            regions["close"] - regions["upper"],
            regions["lower"] - regions["close"],
        ],
        default=np.nan,
    )

    eligible = regions[
        (regions["approach"] != "Already Inside")
        & (regions["actual_distance"] > 0)
        & (regions["atr"] > 0)
    ].copy()

    eligible = eligible.reset_index(drop=True)

    # --------------------------------------------------------
    # OBSERVATION IDENTIFIERS
    # --------------------------------------------------------

    eligible["observation_id"] = np.arange(
        len(eligible)
    )

    # --------------------------------------------------------
    # TIME BLOCKS
    # --------------------------------------------------------

    eligible["time_block"] = (
        (
            eligible["index"]
            - VALIDATION_START_INDEX
        ) // 1440
    ).astype(int)

    # --------------------------------------------------------
    # DEVELOPMENT-FROZEN VOLATILITY BINS
    # --------------------------------------------------------

    eligible["volatility_bin"] = (
        eligible["atr"]
        .apply(classify_volatility)
        .astype(int)
    )

    print("\nOBSERVATION PREPARATION")
    print("=" * 70)

    print("Total regions:", len(regions))
    print("Eligible observations:", len(eligible))

    print("\nApproach distribution:")
    print(
        eligible["approach"]
        .value_counts()
        .to_string()
    )

    print("\nVolatility distribution:")
    print(
        eligible["volatility_bin"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nTime blocks:", eligible["time_block"].nunique())

    if len(eligible) != 17338:
        raise ValueError(
            f"Expected 17338 observations, found {len(eligible)}."
        )

    # --------------------------------------------------------
    # VERIFY CONTROL OBSERVATION IDENTITY
    # --------------------------------------------------------

    print("\nChecking actual/control observation identity...")

    control_check = pd.read_csv(
        CONTROLS_FILE,
        usecols=[
            "observation_id",
            "index",
            "region_id",
            "approach",
            "time_block",
            "volatility_bin",
            "close",
            "atr",
            "width",
        ],
        nrows=17338,
    )

    if control_check["observation_id"].duplicated().any():
        raise ValueError(
            "Duplicate observation IDs in first control repeat."
        )

    actual_check = eligible[
        [
            "observation_id",
            "index",
            "region_id",
            "approach",
            "time_block",
            "volatility_bin",
            "close",
            "atr",
            "width",
        ]
    ]

    comparison = actual_check.merge(
        control_check,
        on="observation_id",
        suffixes=("_actual", "_control"),
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    if not (comparison["_merge"] == "both").all():
        raise ValueError(
            "Actual/control observation IDs do not match."
        )

    for column in [
        "index",
        "region_id",
        "approach",
        "time_block",
        "volatility_bin",
    ]:

        if not (
            comparison[f"{column}_actual"]
            == comparison[f"{column}_control"]
        ).all():

            raise ValueError(
                f"Actual/control mismatch: {column}"
            )

    for column in [
        "close",
        "atr",
        "width",
    ]:

        if not np.allclose(
            comparison[f"{column}_actual"],
            comparison[f"{column}_control"],
            rtol=0,
            atol=1e-6,
        ):

            raise ValueError(
                f"Actual/control mismatch: {column}"
            )

    print("Observation identity: PASSED")
    print("Time-block classification: PASSED")
    print("Volatility classification: PASSED")

    return eligible


# ============================================================
# INTERACTION EVALUATION
# ============================================================

def evaluate_batch(observations, market):

    if observations.empty:
        return pd.DataFrame()

    results = []

    market_high = market["high"].to_numpy()
    market_low = market["low"].to_numpy()
    market_close = market["close"].to_numpy()

    market_length = len(market)

    original_indices = observations[
        "index"
    ].to_numpy(dtype=np.int64)

    local_indices = (
        original_indices
        - VALIDATION_START_INDEX
    )

    if (
        (local_indices < 0).any()
        or (local_indices >= market_length).any()
    ):
        raise ValueError(
            "Observation index outside validation market."
        )

    lower = observations["lower"].to_numpy(dtype=float)
    upper = observations["upper"].to_numpy(dtype=float)
    atr = observations["atr"].to_numpy(dtype=float)

    approach = observations["approach"].to_numpy()

    from_above = approach == "From Above"

    for horizon in HORIZONS:

        # Require all future candles to exist.

        valid = (
            local_indices + horizon
            < market_length
        )

        if not valid.any():
            continue

        positions = np.where(valid)[0]

        base = local_indices[valid]

        offsets = np.arange(
            1,
            horizon + 1,
        )

        future_indices = (
            base[:, None]
            + offsets[None, :]
        )

        future_high = market_high[future_indices]
        future_low = market_low[future_indices]
        future_close = market_close[future_indices]

        batch_lower = lower[valid]
        batch_upper = upper[valid]
        batch_atr = atr[valid]
        batch_from_above = from_above[valid]

        # ----------------------------------------------------
        # ENTRY
        # ----------------------------------------------------

        intersects = (
            (future_high >= batch_lower[:, None])
            & (future_low <= batch_upper[:, None])
        )

        entered = intersects.any(axis=1)

        first_position = intersects.argmax(axis=1)

        entry_delay = np.where(
            entered,
            first_position + 1,
            np.nan,
        )

        # ----------------------------------------------------
        # POST-ENTRY CANDLES
        # ----------------------------------------------------

        candle_positions = np.arange(horizon)[None, :]

        post_entry = (
            candle_positions >= first_position[:, None]
        )

        post_entry &= entered[:, None]

        # ----------------------------------------------------
        # FULL TRAVERSAL
        # ----------------------------------------------------

        crossed_far_boundary = np.where(
            batch_from_above[:, None],
            future_low <= batch_lower[:, None],
            future_high >= batch_upper[:, None],
        )

        fully_traversed = (
            post_entry & crossed_far_boundary
        ).any(axis=1)

        # ----------------------------------------------------
        # CLOSE BEYOND FAR BOUNDARY
        # ----------------------------------------------------

        closed_beyond = np.where(
            batch_from_above[:, None],
            future_close < batch_lower[:, None],
            future_close > batch_upper[:, None],
        )

        closed_beyond_far = (
            post_entry & closed_beyond
        ).any(axis=1)

        # ----------------------------------------------------
        # REVERSAL >= 0.25 ATR
        # ----------------------------------------------------

        reversal_condition = np.where(
            batch_from_above[:, None],

            future_close
            >= (
                batch_upper[:, None]
                + REVERSAL_THRESHOLD_ATR
                * batch_atr[:, None]
            ),

            future_close
            <= (
                batch_lower[:, None]
                - REVERSAL_THRESHOLD_ATR
                * batch_atr[:, None]
            ),
        )

        reversed_025_atr = (
            post_entry & reversal_condition
        ).any(axis=1)

        # ----------------------------------------------------
        # MAXIMUM REVERSAL
        # ----------------------------------------------------

        reversal_distance = np.where(
            batch_from_above[:, None],

            future_high
            - batch_upper[:, None],

            batch_lower[:, None]
            - future_low,
        )

        max_reversal = np.max(
            np.where(
                post_entry,
                reversal_distance,
                -np.inf,
            ),
            axis=1,
        )

        max_reversal[~entered] = np.nan

        # ----------------------------------------------------
        # MAXIMUM PENETRATION
        # ----------------------------------------------------

        penetration_distance = np.where(
            batch_from_above[:, None],

            batch_lower[:, None]
            - future_low,

            future_high
            - batch_upper[:, None],
        )

        max_penetration = np.max(
            np.where(
                post_entry,
                penetration_distance,
                -np.inf,
            ),
            axis=1,
        )

        max_penetration[~entered] = np.nan

        # ----------------------------------------------------
        # BUILD OUTPUT
        # ----------------------------------------------------

        result = observations.iloc[
            positions
        ].copy()

        result["horizon"] = horizon

        result["entered"] = entered.astype(int)

        result["entry_delay"] = entry_delay

        result["fully_traversed"] = (
            fully_traversed.astype(int)
        )

        result["closed_beyond_far_boundary"] = (
            closed_beyond_far.astype(int)
        )

        result["reversed_025_atr"] = (
            reversed_025_atr.astype(int)
        )

        result["max_reversal"] = max_reversal

        result["max_reversal_atr"] = (
            max_reversal / batch_atr
        )

        result["max_penetration"] = max_penetration

        result["max_penetration_atr"] = (
            max_penetration / batch_atr
        )

        results.append(result)

    if not results:
        return pd.DataFrame()

    return pd.concat(
        results,
        ignore_index=True,
    )


# ============================================================
# AGGREGATE RESULTS
# ============================================================

def aggregate_results(detail):

    detail = detail.copy()

    keys = GROUP_COLUMNS.copy()

    if "repeat" in detail.columns:
        keys.insert(0, "repeat")

    detail["entry_delay_sum"] = (
        detail["entry_delay"].fillna(0)
    )

    detail["entry_delay_count"] = detail["entered"]

    detail["max_reversal_atr_sum"] = (
        detail["max_reversal_atr"].fillna(0)
    )

    detail["max_penetration_atr_sum"] = (
        detail["max_penetration_atr"].fillna(0)
    )

    aggregated = (
        detail.groupby(
            keys,
            observed=True,
        )
        .agg(
            observations=("entered", "size"),
            entered_count=("entered", "sum"),
            entry_delay_sum=("entry_delay_sum", "sum"),
            entry_delay_count=("entry_delay_count", "sum"),
            fully_traversed_count=("fully_traversed", "sum"),
            closed_beyond_far_count=(
                "closed_beyond_far_boundary",
                "sum",
            ),
            reversed_025_atr_count=(
                "reversed_025_atr",
                "sum",
            ),
            max_reversal_atr_sum=(
                "max_reversal_atr_sum",
                "sum",
            ),
            max_penetration_atr_sum=(
                "max_penetration_atr_sum",
                "sum",
            ),
        )
        .reset_index()
    )

    return aggregated


# ============================================================
# ACTUAL REGION EVALUATION
# ============================================================

def evaluate_actual(actual, market):

    print("\nEvaluating actual regions...")

    detail = evaluate_batch(
        actual,
        market,
    )

    aggregated = aggregate_results(detail)

    aggregated["source"] = "Actual"

    aggregated.to_csv(
        ACTUAL_OUTPUT,
        index=False,
    )

    print("Actual detail rows:", len(detail))
    print("Actual summary groups:", len(aggregated))

    return aggregated


# ============================================================
# RANDOMIZED CONTROL EVALUATION
# ============================================================

def evaluate_controls(market):

    print("\nEvaluating randomized controls...")
    print("Reading control observations in chunks...")

    aggregate_parts = []

    total_rows = 0
    total_evaluated = 0

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            CONTROLS_FILE,
            chunksize=CHUNK_SIZE,
        ),
        start=1,
    ):

        total_rows += len(chunk)

        evaluated = evaluate_batch(
            chunk,
            market,
        )

        if evaluated.empty:
            continue

        total_evaluated += len(evaluated)

        aggregated = aggregate_results(
            evaluated
        )

        aggregate_parts.append(aggregated)

        if chunk_number == 1 or chunk_number % 5 == 0:

            print(
                f"Processed {total_rows:,} control rows..."
            )

    if not aggregate_parts:
        raise ValueError(
            "No randomized control outcomes were generated."
        )

    combined = pd.concat(
        aggregate_parts,
        ignore_index=True,
    )

    control_keys = [
        "repeat",
        *GROUP_COLUMNS,
    ]

    combined = (
        combined.groupby(
            control_keys,
            observed=True,
        )
        .sum(numeric_only=True)
        .reset_index()
    )

    combined["source"] = "Randomized"

    combined.to_csv(
        CONTROL_OUTPUT,
        index=False,
    )

    print("\nCONTROL EVALUATION")
    print("=" * 70)

    print("Input control rows:", f"{total_rows:,}")
    print("Evaluated outcome rows:", f"{total_evaluated:,}")
    print("Aggregated control groups:", f"{len(combined):,}")

    return combined


# ============================================================
# SUMMARY
# ============================================================

def print_summary(actual, controls):

    print("\n" + "=" * 75)
    print("V19 ACTUAL VS RANDOMIZED INTERACTION RESULTS")
    print("=" * 75)

    random_summary = (
        controls.groupby(
            ["horizon", "approach"],
            observed=True,
        )
        .sum(numeric_only=True)
        .reset_index()
    )

    actual_summary = (
        actual.groupby(
            ["horizon", "approach"],
            observed=True,
        )
        .sum(numeric_only=True)
        .reset_index()
    )

    for _, row in actual_summary.iterrows():

        horizon = row["horizon"]
        approach = row["approach"]

        random_row = random_summary[
            (random_summary["horizon"] == horizon)
            & (random_summary["approach"] == approach)
        ]

        if random_row.empty:
            continue

        random_row = random_row.iloc[0]

        actual_rate = (
            row["entered_count"]
            / row["observations"]
            * 100
        )

        random_rate = (
            random_row["entered_count"]
            / random_row["observations"]
            * 100
        )

        actual_full = (
            row["fully_traversed_count"]
            / row["observations"]
            * 100
        )

        random_full = (
            random_row["fully_traversed_count"]
            / random_row["observations"]
            * 100
        )

        actual_reversal = (
            row["reversed_025_atr_count"]
            / row["observations"]
            * 100
        )

        random_reversal = (
            random_row["reversed_025_atr_count"]
            / random_row["observations"]
            * 100
        )

        print(
            f"\nHorizon: {horizon} candles"
            f"\nApproach: {approach}"
        )

        print(
            f"Actual entry rate:       {actual_rate:.3f}%"
        )

        print(
            f"Random entry rate:       {random_rate:.3f}%"
        )

        print(
            f"Entry difference:        "
            f"{actual_rate - random_rate:+.3f} pp"
        )

        print(
            f"Actual full traversal:   {actual_full:.3f}%"
        )

        print(
            f"Random full traversal:   {random_full:.3f}%"
        )

        print(
            f"Actual reversal:         {actual_reversal:.3f}%"
        )

        print(
            f"Random reversal:         {random_reversal:.3f}%"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("ATLAS V19 - VALIDATION INTERACTION ANALYSIS")
    print("=" * 75)

    market = load_market()

    actual_observations = prepare_actual_observations(
        market
    )

    actual_summary = evaluate_actual(
        actual_observations,
        market,
    )

    control_summary = evaluate_controls(
        market
    )

    print_summary(
        actual_summary,
        control_summary,
    )

    manifest = {
        "project": "ATLAS V19",
        "stage": "Validation interaction analysis",
        "validation_start_index": VALIDATION_START_INDEX,
        "horizons": HORIZONS,
        "reversal_threshold_atr": REVERSAL_THRESHOLD_ATR,
        "random_repeats": 100,
        "actual_eligible_observations": len(
            actual_observations
        ),
        "volatility_thresholds": {
            "q25": ATR_Q25,
            "q50": ATR_Q50,
            "q75": ATR_Q75,
        },
        "time_block_size": 1440,
        "future_candles_start": "index + 1",
        "future_candles_end": "index + horizon",
        "current_candle_excluded": True,
        "incomplete_horizons_excluded": True,
        "full_traversal_definition": (
            "Price reaches the far region boundary "
            "on or after the first entry candle."
        ),
        "post_entry_metrics_include_entry_candle": True,
        "statistical_testing_performed": False,
    }

    with open(
        MANIFEST_OUTPUT,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
        )

    print("\n" + "=" * 75)
    print("OUTPUT FILES")
    print("=" * 75)

    print(ACTUAL_OUTPUT)
    print(CONTROL_OUTPUT)
    print(MANIFEST_OUTPUT)

    print("\nV19 VALIDATION INTERACTION ANALYSIS COMPLETED.")


if __name__ == "__main__":
    main()