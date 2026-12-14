from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data/processed/v19")

V20_11_DIR = BASE_DIR / "v20_11"

V20_16_DIR = BASE_DIR / "v20_16"

MARKET_FILE = BASE_DIR / "validation_market_v19.csv"

REGION_FILES = {
    0.15: V20_11_DIR / "regions" / "validation_regions_015.csv",
    0.25: V20_11_DIR / "regions" / "validation_regions_025.csv",
    0.35: V20_11_DIR / "regions" / "validation_regions_035.csv",
}

CONTROL_FILES = {
    0.15: V20_11_DIR / "random_controls" / "validation_random_controls_015.csv",
    0.25: V20_11_DIR / "random_controls" / "validation_random_controls_025.csv",
    0.35: V20_11_DIR / "random_controls" / "validation_random_controls_035.csv",
}

OUTPUT_DIR = V20_16_DIR / "entry_delay_distribution"

EXPECTED_REPEATS = 999

CHUNK_SIZE = 100_000

VALIDATION_START_INDEX = 94932

HORIZONS = [3, 6, 12]

THRESHOLDS = [0.15, 0.25, 0.35]

APPROACHES = [
    "From Above",
    "From Below",
]


# ============================================================
# LOAD MARKET DATA
# ============================================================

def load_market():

    print("\nLoading validation market data...")

    market = pd.read_csv(MARKET_FILE)

    required = [
        "time",
        "high",
        "low",
        "close",
        "atr_14",
    ]

    missing = [
        column for column in required
        if column not in market.columns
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
        raise ValueError(
            "Duplicate market indices detected."
        )

    if (market["atr_14"] <= 0).any():
        raise ValueError(
            "Non-positive ATR detected."
        )

    print("Market candles:", len(market))

    return market


# ============================================================
# PREPARE ACTUAL OBSERVATIONS
# ============================================================

def prepare_actual_observations(
    market,
    region_file,
    threshold,
):

    print("\nLoading actual regions:")
    print(region_file)

    regions = pd.read_csv(region_file)

    required = [
        "index",
        "time",
        "region_id",
        "lower",
        "upper",
        "atr",
    ]

    missing = [
        column for column in required
        if column not in regions.columns
    ]

    if missing:
        raise ValueError(
            f"Missing region columns: {missing}"
        )

    regions["index"] = (
        regions["index"].astype(int)
    )

    regions["time"] = pd.to_datetime(
        regions["time"],
        utc=True,
    )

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

    eligible["observation_id"] = np.arange(
        len(eligible)
    )

    if eligible.empty:
        raise ValueError(
            "No eligible actual observations."
        )

    print("Threshold:", threshold)
    print("Total regions:", len(regions))
    print("Eligible observations:", len(eligible))

    print("\nApproach distribution:")
    print(
        eligible["approach"]
        .value_counts()
        .to_string()
    )

    return eligible


# ============================================================
# VERIFY CONTROL IDENTITY
# ============================================================

def verify_control_identity(
    actual,
    control_file,
):

    print("\nVerifying first randomized repeat...")

    required = [
        "repeat",
        "observation_id",
        "index",
        "region_id",
        "approach",
        "close",
        "atr",
        "lower",
        "upper",
    ]

    control = pd.read_csv(
        control_file,
        usecols=required,
        nrows=len(actual),
    )

    if len(control) != len(actual):
        raise ValueError(
            "First repeat row count differs from actual observations."
        )

    if not (
        control["repeat"] == 1
    ).all():
        raise ValueError(
            "First control rows are not repeat 1."
        )

    if control["observation_id"].duplicated().any():
        raise ValueError(
            "Duplicate observation IDs in first repeat."
        )

    comparison = actual[
        [
            "observation_id",
            "index",
            "region_id",
            "approach",
            "close",
            "atr",
        ]
    ].merge(
        control[
            [
                "observation_id",
                "index",
                "region_id",
                "approach",
                "close",
                "atr",
            ]
        ],
        on="observation_id",
        how="outer",
        suffixes=("_actual", "_control"),
        validate="one_to_one",
        indicator=True,
    )

    if not (
        comparison["_merge"] == "both"
    ).all():
        raise ValueError(
            "Actual/control observation identity mismatch."
        )

    for column in [
        "index",
        "region_id",
        "approach",
    ]:

        if not (
            comparison[f"{column}_actual"]
            == comparison[f"{column}_control"]
        ).all():
            raise ValueError(
                f"Identity mismatch: {column}"
            )

    for column in [
        "close",
        "atr",
    ]:

        if not np.allclose(
            comparison[f"{column}_actual"],
            comparison[f"{column}_control"],
            rtol=0,
            atol=1e-6,
        ):
            raise ValueError(
                f"Identity mismatch: {column}"
            )

    print("First repeat identity: PASSED")


# ============================================================
# CALCULATE ENTRY-DELAY COUNTS
# ============================================================

def calculate_delay_counts(
    observations,
    market,
    is_randomized,
):

    if observations.empty:
        return pd.DataFrame()

    market_high = market["high"].to_numpy()
    market_low = market["low"].to_numpy()

    market_length = len(market)

    local_indices = (
        observations["index"].to_numpy(dtype=np.int64)
        - VALIDATION_START_INDEX
    )

    if (
        (local_indices < 0).any()
        or (local_indices >= market_length).any()
    ):
        raise ValueError(
            "Observation index outside market data."
        )

    lower = observations["lower"].to_numpy(dtype=float)
    upper = observations["upper"].to_numpy(dtype=float)

    result_parts = []

    for horizon in HORIZONS:

        # ----------------------------------------------------
        # EXCLUDE INCOMPLETE HORIZONS
        # ----------------------------------------------------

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

        future_high = market_high[
            future_indices
        ]

        future_low = market_low[
            future_indices
        ]

        batch_lower = lower[valid]
        batch_upper = upper[valid]

        # ----------------------------------------------------
        # ORIGINAL V20.11 ENTRY DEFINITION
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
            0,
        )

        # Category 0 means no entry.
        # Categories 1..horizon represent entry candle.

        category = np.where(
            entered,
            entry_delay,
            0,
        )

        # ----------------------------------------------------
        # BUILD MINIMAL OUTPUT
        # ----------------------------------------------------

        columns = {
            "horizon": np.full(
                len(positions),
                horizon,
                dtype=int,
            ),
            "approach": observations.iloc[
                positions
            ]["approach"].to_numpy(),
            "entry_delay_category": category,
        }

        if is_randomized:
            columns["repeat"] = (
                observations.iloc[
                    positions
                ]["repeat"].to_numpy(dtype=int)
            )

        result = pd.DataFrame(columns)

        group_columns = [
            "horizon",
            "approach",
        ]

        if is_randomized:
            group_columns.insert(0, "repeat")

        counts = (
            result.groupby(
                [
                    *group_columns,
                    "entry_delay_category",
                ],
                observed=True,
            )
            .size()
            .rename("count")
            .reset_index()
        )

        result_parts.append(counts)

    if not result_parts:
        return pd.DataFrame()

    combined = pd.concat(
        result_parts,
        ignore_index=True,
    )

    group_columns = [
        "horizon",
        "approach",
        "entry_delay_category",
    ]

    if is_randomized:
        group_columns.insert(0, "repeat")

    combined = (
        combined.groupby(
            group_columns,
            observed=True,
        )["count"]
        .sum()
        .reset_index()
    )

    return combined


# ============================================================
# EVALUATE ACTUAL OBSERVATIONS
# ============================================================

def evaluate_actual(
    actual,
    market,
):

    print("\nCalculating actual entry-delay distribution...")

    result = calculate_delay_counts(
        actual,
        market,
        is_randomized=False,
    )

    if result.empty:
        raise ValueError(
            "No actual entry-delay results."
        )

    return result


# ============================================================
# EVALUATE RANDOMIZED CONTROLS
# ============================================================

def evaluate_controls(
    market,
    control_file,
):

    print("\nEvaluating randomized controls...")
    print("Reading in chunks...")

    aggregate_parts = []

    total_rows = 0

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            control_file,
            chunksize=CHUNK_SIZE,
        ),
        start=1,
    ):

        total_rows += len(chunk)

        counts = calculate_delay_counts(
            chunk,
            market,
            is_randomized=True,
        )

        if not counts.empty:
            aggregate_parts.append(counts)

        if (
            chunk_number == 1
            or chunk_number % 20 == 0
        ):
            print(
                f"Processed {total_rows:,} control rows..."
            )

    if not aggregate_parts:
        raise ValueError(
            "No randomized delay counts generated."
        )

    combined = pd.concat(
        aggregate_parts,
        ignore_index=True,
    )

    keys = [
        "repeat",
        "horizon",
        "approach",
        "entry_delay_category",
    ]

    combined = (
        combined.groupby(
            keys,
            observed=True,
        )["count"]
        .sum()
        .reset_index()
    )

    repeats = sorted(
        combined["repeat"].unique()
    )

    expected = list(
        range(1, EXPECTED_REPEATS + 1)
    )

    if repeats != expected:
        raise ValueError(
            "Randomized repeat numbering is incomplete or incorrect."
        )

    print("\nRandomized controls:")
    print("Input rows:", f"{total_rows:,}")
    print("Random repeats:", len(repeats))
    print("Repeat numbering: PASSED")

    return combined


# ============================================================
# BUILD COMPLETE DISTRIBUTION TABLE
# ============================================================

def build_distribution_summary(
    actual_counts,
    random_counts,
    threshold,
    actual_observations,
):

    print("\nBuilding distribution summary...")

    # --------------------------------------------------------
    # EXPECTED DENOMINATORS
    # --------------------------------------------------------

    market_length = None

    # Denominators are determined from the evaluated counts.
    # Every observation must belong to exactly one category.

    actual_denominators = (
        actual_counts.groupby(
            ["horizon", "approach"],
            observed=True,
        )["count"]
        .sum()
    )

    random_denominators = (
        random_counts.groupby(
            ["repeat", "horizon", "approach"],
            observed=True,
        )["count"]
        .sum()
    )

    # --------------------------------------------------------
    # VERIFY REPEAT DENOMINATORS
    # --------------------------------------------------------

    expected_groups = []

    for horizon in HORIZONS:

        for approach in APPROACHES:

            actual_key = (
                horizon,
                approach,
            )

            if actual_key not in actual_denominators.index:
                raise ValueError(
                    f"Missing actual denominator: {actual_key}"
                )

            expected_denominator = int(
                actual_denominators.loc[actual_key]
            )

            for repeat in range(
                1,
                EXPECTED_REPEATS + 1,
            ):

                random_key = (
                    repeat,
                    horizon,
                    approach,
                )

                if random_key not in random_denominators.index:
                    raise ValueError(
                        f"Missing randomized group: {random_key}"
                    )

                random_denominator = int(
                    random_denominators.loc[random_key]
                )

                if (
                    random_denominator
                    != expected_denominator
                ):
                    raise ValueError(
                        "Actual/randomized denominator mismatch: "
                        f"{random_key}"
                    )

            expected_groups.append(
                {
                    "horizon": horizon,
                    "approach": approach,
                    "observations": expected_denominator,
                }
            )

    print("Actual/randomized denominators: PASSED")

    # --------------------------------------------------------
    # CREATE COMPLETE CATEGORY GRID
    # --------------------------------------------------------

    output_rows = []

    for horizon in HORIZONS:

        categories = [
            (delay, f"Candle {delay}")
            for delay in range(1, horizon + 1)
        ]

        categories.append(
            (0, "No Entry")
        )

        for approach in APPROACHES:

            actual_denominator = int(
                actual_denominators.loc[
                    (horizon, approach)
                ]
            )

            actual_group = actual_counts[
                (actual_counts["horizon"] == horizon)
                & (actual_counts["approach"] == approach)
            ]

            for category, category_label in categories:

                matching_actual = actual_group[
                    actual_group["entry_delay_category"]
                    == category
                ]

                actual_count = (
                    int(matching_actual["count"].sum())
                )

                actual_percentage = (
                    actual_count
                    / actual_denominator
                    * 100
                )

                random_group = random_counts[
                    (random_counts["horizon"] == horizon)
                    & (random_counts["approach"] == approach)
                    & (
                        random_counts["entry_delay_category"]
                        == category
                    )
                ]

                random_repeat_counts = (
                    random_group.set_index("repeat")["count"]
                    .reindex(
                        range(
                            1,
                            EXPECTED_REPEATS + 1,
                        ),
                        fill_value=0,
                    )
                )

                random_percentages = (
                    random_repeat_counts.to_numpy()
                    / actual_denominator
                    * 100
                )

                row = {
                    "threshold_atr": threshold,
                    "horizon": horizon,
                    "approach": approach,
                    "entry_category": category_label,
                    "entry_delay_category": category,
                    "actual_observations": actual_denominator,
                    "actual_count": actual_count,
                    "actual_percentage": actual_percentage,
                    "random_mean_percentage": np.mean(
                        random_percentages
                    ),
                    "random_median_percentage": np.median(
                        random_percentages
                    ),
                    "random_std_percentage": np.std(
                        random_percentages,
                        ddof=1,
                    ),
                    "random_p05_percentage": np.quantile(
                        random_percentages,
                        0.05,
                    ),
                    "random_p95_percentage": np.quantile(
                        random_percentages,
                        0.95,
                    ),
                    "actual_minus_random_mean_pp": (
                        actual_percentage
                        - np.mean(random_percentages)
                    ),
                    "random_repeats": EXPECTED_REPEATS,
                }

                output_rows.append(row)

    summary = pd.DataFrame(output_rows)

    # --------------------------------------------------------
    # VERIFY DISTRIBUTIONS SUM TO 100%
    # --------------------------------------------------------

    actual_totals = (
        summary.groupby(
            ["horizon", "approach"],
            observed=True,
        )["actual_percentage"]
        .sum()
    )

    if not np.allclose(
        actual_totals.to_numpy(),
        100.0,
        rtol=0,
        atol=1e-9,
    ):
        raise ValueError(
            "Actual entry-delay percentages do not sum to 100%."
        )

    for repeat in range(
        1,
        EXPECTED_REPEATS + 1,
    ):

        repeat_counts = random_counts[
            random_counts["repeat"] == repeat
        ]

        for horizon in HORIZONS:

            for approach in APPROACHES:

                group = repeat_counts[
                    (repeat_counts["horizon"] == horizon)
                    & (repeat_counts["approach"] == approach)
                ]

                total = group["count"].sum()

                expected = int(
                    actual_denominators.loc[
                        (horizon, approach)
                    ]
                )

                if total != expected:
                    raise ValueError(
                        f"Repeat {repeat} distribution count mismatch: "
                        f"{horizon}, {approach}"
                    )

    print("Actual distributions sum to 100%: PASSED")
    print("All randomized distributions reconcile: PASSED")

    return summary


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_summary(
    summary,
    threshold,
):

    print("\n" + "=" * 100)
    print(
        f"V20.16 ENTRY-DELAY DISTRIBUTION | "
        f"{threshold:.2f} ATR"
    )
    print("=" * 100)

    display_columns = [
        "horizon",
        "approach",
        "entry_category",
        "actual_percentage",
        "random_mean_percentage",
        "actual_minus_random_mean_pp",
        "random_p05_percentage",
        "random_p95_percentage",
    ]

    print(
        summary[display_columns]
        .round(4)
        .to_string(index=False)
    )


# ============================================================
# PROCESS ONE THRESHOLD
# ============================================================

def process_threshold(
    threshold,
    market,
):

    print("\n" + "#" * 90)
    print(f"PROCESSING THRESHOLD: {threshold:.2f} ATR")
    print("#" * 90)

    region_file = REGION_FILES[threshold]
    control_file = CONTROL_FILES[threshold]

    if not region_file.exists():
        raise FileNotFoundError(region_file)

    if not control_file.exists():
        raise FileNotFoundError(control_file)

    actual = prepare_actual_observations(
        market,
        region_file,
        threshold,
    )

    verify_control_identity(
        actual,
        control_file,
    )

    actual_counts = evaluate_actual(
        actual,
        market,
    )

    random_counts = evaluate_controls(
        market,
        control_file,
    )

    summary = build_distribution_summary(
        actual_counts,
        random_counts,
        threshold,
        actual,
    )

    threshold_dir = (
        OUTPUT_DIR
        / f"threshold_{int(threshold * 100):03d}"
    )

    threshold_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    actual_output = (
        threshold_dir
        / f"v20_16_actual_delay_counts_{int(threshold * 100):03d}.csv"
    )

    random_output = (
        threshold_dir
        / f"v20_16_random_delay_counts_{int(threshold * 100):03d}.csv"
    )

    summary_output = (
        threshold_dir
        / f"v20_16_delay_distribution_{int(threshold * 100):03d}.csv"
    )

    actual_counts.to_csv(
        actual_output,
        index=False,
    )

    random_counts.to_csv(
        random_output,
        index=False,
    )

    summary.to_csv(
        summary_output,
        index=False,
    )

    print_summary(
        summary,
        threshold,
    )

    print("\nThreshold completed:", threshold)

    print("Actual observations:", len(actual))
    print("Random repeats:", EXPECTED_REPEATS)

    print("Summary:", summary_output)

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 90)
    print("ATLAS V20.16 - INDIVIDUAL ENTRY-DELAY DISTRIBUTION")
    print("=" * 90)

    print("\nMethodology:")
    print("- Original V20.11 entry definition")
    print("- Future candles only")
    print("- Incomplete horizons excluded")
    print("- Individual entry-delay categories")
    print("- Randomized distributions calculated per repeat")
    print("- 999 randomized repeats")

    market = load_market()

    summaries = []

    for threshold in THRESHOLDS:

        summary = process_threshold(
            threshold,
            market,
        )

        summaries.append(summary)

    combined = pd.concat(
        summaries,
        ignore_index=True,
    )

    combined_output = (
        OUTPUT_DIR
        / "v20_16_combined_entry_delay_distribution.csv"
    )

    combined.to_csv(
        combined_output,
        index=False,
    )

    print("\n" + "=" * 90)
    print("V20.16 COMPLETED")
    print("=" * 90)

    print("Combined output:")
    print(combined_output)

    print("\nAll thresholds processed successfully.")


if __name__ == "__main__":
    main()