from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data/processed/v19")

ACTUAL_FILE = (
    BASE_DIR / "validation_actual_interactions_v19.csv"
)

CONTROL_FILE = (
    BASE_DIR / "validation_random_interactions_v19.csv"
)

OUTPUT_SUMMARY = (
    BASE_DIR / "validation_statistical_summary_v19.csv"
)

OUTPUT_BLOCKS = (
    BASE_DIR / "validation_statistical_blocks_v19.csv"
)

OUTPUT_MANIFEST = (
    BASE_DIR / "validation_statistical_manifest_v19.json"
)

EXPECTED_REPEATS = 999

EXPECTED_ACTUAL_OBSERVATIONS = 17338

# Expected evaluated observations for each horizon and approach.
# These counts reflect the incomplete-horizon exclusion rule
# in analyze_v19_validation_interactions.py.

EXPECTED_EVALUATED_POPULATIONS = {
    3: {
        "From Above": 7240,
        "From Below": 10095,
    },
    6: {
        "From Above": 7240,
        "From Below": 10092,
    },
    12: {
        "From Above": 7240,
        "From Below": 10089,
    },
}

EXPECTED_TIME_BLOCKS = 29

HORIZONS = [3, 6, 12]

APPROACHES = [
    "From Above",
    "From Below",
]

PRIMARY_METRIC = "entry"

METRICS = {
    "entry": "entered_count",
    "traversal": "fully_traversed_count",
    "closed_beyond_far": "closed_beyond_far_count",
    "reversal": "reversed_025_atr_count",
}

BLOCK_LENGTHS = [5, 10, 15]

BOOTSTRAP_REPEATS = 10000

RANDOM_SEED = 19019

TIME_BLOCK_SIZE = 1440


# ============================================================
# REQUIRED COLUMNS
# ============================================================

ACTUAL_REQUIRED = [
    "horizon",
    "approach",
    "time_block",
    "volatility_bin",
    "observations",
    "entered_count",
    "fully_traversed_count",
    "closed_beyond_far_count",
    "reversed_025_atr_count",
]

CONTROL_REQUIRED = [
    "repeat",
    *ACTUAL_REQUIRED,
]


# ============================================================
# LOAD INPUT FILES
# ============================================================

def load_inputs():

    print("Loading actual interaction results...")

    actual = pd.read_csv(ACTUAL_FILE)

    print("Loading randomized interaction results...")

    controls = pd.read_csv(CONTROL_FILE)

    missing_actual = [
        col for col in ACTUAL_REQUIRED
        if col not in actual.columns
    ]

    missing_controls = [
        col for col in CONTROL_REQUIRED
        if col not in controls.columns
    ]

    if missing_actual:
        raise ValueError(
            f"Missing actual columns: {missing_actual}"
        )

    if missing_controls:
        raise ValueError(
            f"Missing control columns: {missing_controls}"
        )

    print("Actual summary rows:", len(actual))
    print("Control summary rows:", len(controls))

    return actual, controls


# ============================================================
# VALIDATE INPUT DATA
# ============================================================

def validate_inputs(actual, controls):

    print("\nVALIDATING INPUT DATA")
    print("=" * 75)

    actual = actual.copy()
    controls = controls.copy()

    integer_columns = [
        "horizon",
        "time_block",
        "volatility_bin",
        "observations",
        "entered_count",
        "fully_traversed_count",
        "closed_beyond_far_count",
        "reversed_025_atr_count",
    ]

    for column in integer_columns:

        actual[column] = pd.to_numeric(
            actual[column],
            errors="raise",
        )

        controls[column] = pd.to_numeric(
            controls[column],
            errors="raise",
        )

        if not np.isfinite(
            actual[column].to_numpy(dtype=float)
        ).all():

            raise ValueError(
                f"Non-finite values in actual {column}."
            )

        if not np.isfinite(
            controls[column].to_numpy(dtype=float)
        ).all():

            raise ValueError(
                f"Non-finite values in controls {column}."
            )

        if not np.all(
            actual[column]
            == actual[column].astype(int)
        ):

            raise ValueError(
                f"Non-integer values in actual {column}."
            )

        if not np.all(
            controls[column]
            == controls[column].astype(int)
        ):

            raise ValueError(
                f"Non-integer values in controls {column}."
            )

        actual[column] = actual[column].astype(int)

        controls[column] = controls[column].astype(int)

    controls["repeat"] = pd.to_numeric(
        controls["repeat"],
        errors="raise",
    )

    if controls["repeat"].isna().any():
        raise ValueError("Missing repeat identifiers.")

    if not np.all(
        controls["repeat"] == controls["repeat"].astype(int)
    ):
        raise ValueError("Non-integer repeat identifiers.")

    controls["repeat"] = controls["repeat"].astype(int)

    # --------------------------------------------------------
    # VERIFY HORIZONS AND APPROACHES
    # --------------------------------------------------------

    if not set(actual["horizon"].unique()).issubset(
        set(HORIZONS)
    ):
        raise ValueError(
            "Unexpected horizon in actual results."
        )

    if not set(controls["horizon"].unique()).issubset(
        set(HORIZONS)
    ):
        raise ValueError(
            "Unexpected horizon in randomized results."
        )

    if set(actual["horizon"].unique()) != set(HORIZONS):
        raise ValueError(
            "Actual results do not contain all expected horizons."
        )

    if set(controls["horizon"].unique()) != set(HORIZONS):
        raise ValueError(
            "Control results do not contain all expected horizons."
        )

    if not set(actual["approach"].unique()).issubset(
        set(APPROACHES)
    ):
        raise ValueError(
            "Unexpected approach in actual results."
        )

    if not set(controls["approach"].unique()).issubset(
        set(APPROACHES)
    ):
        raise ValueError(
            "Unexpected approach in randomized results."
        )

    # --------------------------------------------------------
    # VERIFY AGGREGATION GROUP UNIQUENESS
    # --------------------------------------------------------

    if actual.duplicated(
        [
            "horizon",
            "approach",
            "time_block",
            "volatility_bin",
        ]
    ).any():

        raise ValueError(
            "Duplicate actual aggregation groups."
        )

    if controls.duplicated(
        [
            "repeat",
            "horizon",
            "approach",
            "time_block",
            "volatility_bin",
        ]
    ).any():

        raise ValueError(
            "Duplicate randomized aggregation groups."
        )

    # --------------------------------------------------------
    # VERIFY RANDOMIZED REPEAT IDENTIFIERS
    # --------------------------------------------------------

    expected_repeats = np.arange(
        1,
        EXPECTED_REPEATS + 1,
    )

    observed_repeats = np.sort(
        controls["repeat"].unique()
    )

    if not np.array_equal(
        observed_repeats,
        expected_repeats,
    ):

        raise ValueError(
            "Randomized repeat identifiers do not match "
            "the expected 1-999 range."
        )

    print(
        "Randomized repeats:",
        len(observed_repeats),
    )

    print(
        "Repeat identifier range:",
        observed_repeats.min(),
        "to",
        observed_repeats.max(),
    )

    if len(actual) != 498:
        raise ValueError(
            f"Expected 498 actual groups, found {len(actual)}."
        )

    expected_control_rows = (
        len(actual) * EXPECTED_REPEATS
    )

    if len(controls) != expected_control_rows:
        raise ValueError(
            f"Expected {expected_control_rows} control groups, "
            f"found {len(controls)}."
        )

    print("Actual aggregation groups: PASSED")
    print("Control aggregation groups: PASSED")

    # --------------------------------------------------------
    # COUNT INTEGRITY
    # --------------------------------------------------------

    count_columns = [
        "observations",
        "entered_count",
        "fully_traversed_count",
        "closed_beyond_far_count",
        "reversed_025_atr_count",
    ]

    for column in count_columns:

        if (actual[column] < 0).any():
            raise ValueError(
                f"Negative values in actual {column}."
            )

        if (controls[column] < 0).any():
            raise ValueError(
                f"Negative values in controls {column}."
            )

    if (actual["observations"] <= 0).any():
        raise ValueError(
            "Non-positive actual observation count."
        )

    if (controls["observations"] <= 0).any():
        raise ValueError(
            "Non-positive control observation count."
        )

    for column in count_columns[1:]:

        if (actual[column] > actual["observations"]).any():
            raise ValueError(
                f"Actual {column} exceeds observations."
            )

        if (controls[column] > controls["observations"]).any():
            raise ValueError(
                f"Control {column} exceeds observations."
            )

    print("Count integrity: PASSED")

    # --------------------------------------------------------
    # VERIFY CONTROL POPULATION MATCHES ACTUAL POPULATION
    # --------------------------------------------------------

    print("\nChecking actual/control population matching...")

    matching_columns = [
        "horizon",
        "approach",
        "time_block",
        "volatility_bin",
    ]

    actual_population = (
        actual[matching_columns + ["observations"]]
        .sort_values(matching_columns)
        .reset_index(drop=True)
    )

    for repeat in observed_repeats:

        current = controls[
            controls["repeat"] == repeat
        ][matching_columns + ["observations"]]

        current = (
            current
            .sort_values(matching_columns)
            .reset_index(drop=True)
        )

        if not current.equals(actual_population):

            raise ValueError(
                f"Population mismatch in randomized repeat {repeat}."
            )

    print("All 999 repeat populations match actual: PASSED")

    # --------------------------------------------------------
    # VERIFY EXPECTED OBSERVATION COUNTS
    # --------------------------------------------------------

    print("\nChecking horizon-specific evaluated populations...")

    for horizon in HORIZONS:

        horizon_total = 0

        for approach in APPROACHES:

            subset = actual[
                (actual["horizon"] == horizon)
                & (actual["approach"] == approach)
            ]

            evaluated = int(
                subset["observations"].sum()
            )

            expected = EXPECTED_EVALUATED_POPULATIONS[
                horizon
            ][approach]

            if evaluated != expected:

                raise ValueError(
                    f"Unexpected evaluated population: "
                    f"horizon={horizon}, "
                    f"approach={approach}, "
                    f"expected={expected}, "
                    f"found={evaluated}."
                )

            horizon_total += evaluated

            print(
                f"  Horizon {horizon:2} | "
                f"{approach:10} | "
                f"{evaluated:,} observations: PASSED"
            )

        expected_total = sum(
            EXPECTED_EVALUATED_POPULATIONS[horizon].values()
        )

        if horizon_total != expected_total:
            raise ValueError(
                f"Horizon {horizon} total population mismatch."
            )

        print(
            f"  Horizon {horizon:2} | "
            f"Total: {horizon_total:,}: PASSED"
        )

    print("Evaluated population counts: PASSED")

    print("\nINPUT VALIDATION PASSED")

    return actual, controls


# ============================================================
# AGGREGATE ACTUAL AND RANDOMIZED RESULTS
# ============================================================

def aggregate_populations(actual, controls):

    print("\nAGGREGATING POPULATIONS")

    actual_total = (
        actual.groupby(
            ["horizon", "approach"],
            observed=True,
        )
        .sum(numeric_only=True)
        .reset_index()
    )

    control_total = (
        controls.groupby(
            ["repeat", "horizon", "approach"],
            observed=True,
        )
        .sum(numeric_only=True)
        .reset_index()
    )

    return actual_total, control_total


# ============================================================
# MONTE CARLO RANDOMIZATION TEST
# ============================================================

def randomization_test(
    actual_successes,
    actual_observations,
    randomized_successes,
    randomized_observations,
):

    actual_rate = (
        actual_successes
        / actual_observations
    )

    random_rates = (
        randomized_successes
        / randomized_observations
    )

    random_mean = float(
        random_rates.mean()
    )

    random_sd = float(
        random_rates.std(ddof=1)
    )

    difference = (
        actual_rate - random_mean
    )

    observed_distance = abs(
        actual_rate - random_mean
    )

    simulated_distances = np.abs(
        random_rates - random_mean
    )

    extreme = int(
        (
            simulated_distances
            >= observed_distance
        ).sum()
    )

    p_two_sided = (
        1 + extreme
    ) / (
        len(random_rates) + 1
    )

    lower_extreme = int(
        (random_rates <= actual_rate).sum()
    )

    p_lower = (
        1 + lower_extreme
    ) / (
        len(random_rates) + 1
    )

    upper_extreme = int(
        (random_rates >= actual_rate).sum()
    )

    p_upper = (
        1 + upper_extreme
    ) / (
        len(random_rates) + 1
    )

    return {
        "actual_rate_pct": actual_rate * 100,
        "random_mean_rate_pct": random_mean * 100,
        "random_sd_rate_pp": random_sd * 100,
        "difference_pp": difference * 100,
        "random_q025_pct": np.quantile(
            random_rates,
            0.025,
        ) * 100,
        "random_median_pct": np.median(
            random_rates
        ) * 100,
        "random_q975_pct": np.quantile(
            random_rates,
            0.975,
        ) * 100,
        "p_two_sided": p_two_sided,
        "p_lower": p_lower,
        "p_upper": p_upper,
        "random_repeats": len(random_rates),
    }


# ============================================================
# HOLM MULTIPLE-TEST CORRECTION
# ============================================================

def holm_adjust(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    count = len(p_values)

    order = np.argsort(p_values)

    adjusted = np.empty(count)

    running_max = 0.0

    for rank, original_index in enumerate(order):

        multiplier = count - rank

        value = (
            multiplier
            * p_values[original_index]
        )

        running_max = max(
            running_max,
            value,
        )

        adjusted[original_index] = min(
            running_max,
            1.0,
        )

    return adjusted


# ============================================================
# PREPARE BLOCK-LEVEL DATA
# ============================================================

def prepare_block_data(
    actual,
    controls,
    horizon,
    approach,
    metric_column,
):

    actual_subset = actual[
        (actual["horizon"] == horizon)
        & (actual["approach"] == approach)
    ]

    control_subset = controls[
        (controls["horizon"] == horizon)
        & (controls["approach"] == approach)
    ]

    max_block = max(
        int(actual_subset["time_block"].max()),
        int(control_subset["time_block"].max()),
    )

    block_ids = np.arange(
        max_block + 1
    )

    # --------------------------------------------------------
    # ACTUAL BLOCK COUNTS
    # --------------------------------------------------------

    actual_block = (
        actual_subset.groupby("time_block")
        .agg(
            observations=("observations", "sum"),
            successes=(metric_column, "sum"),
        )
        .reindex(
            block_ids,
            fill_value=0,
        )
    )

    actual_observations = (
        actual_block["observations"].to_numpy(
            dtype=float
        )
    )

    actual_successes = (
        actual_block["successes"].to_numpy(
            dtype=float
        )
    )

    # --------------------------------------------------------
    # RANDOMIZED BLOCK COUNTS
    # --------------------------------------------------------

    control_block = (
        control_subset.groupby(
            ["repeat", "time_block"]
        )
        .agg(
            observations=("observations", "sum"),
            successes=(metric_column, "sum"),
        )
        .reset_index()
    )

    control_observations = (
        control_block.pivot(
            index="repeat",
            columns="time_block",
            values="observations",
        )
        .reindex(
            columns=block_ids,
            fill_value=0,
        )
        .sort_index()
        .to_numpy(dtype=float)
    )

    control_successes = (
        control_block.pivot(
            index="repeat",
            columns="time_block",
            values="successes",
        )
        .reindex(
            columns=block_ids,
            fill_value=0,
        )
        .sort_index()
        .to_numpy(dtype=float)
    )

    # Every randomized repeat must preserve the same
    # observation count in each time block.

    expected_observations = np.broadcast_to(
        actual_observations,
        control_observations.shape,
    )

    if not np.array_equal(
        control_observations,
        expected_observations,
    ):

        raise ValueError(
            "Block-level actual/control observation counts differ."
        )

    mean_control_successes = (
        control_successes.mean(axis=0)
    )

    mean_control_observations = actual_observations.copy()

    return {
        "block_ids": block_ids,
        "actual_observations": actual_observations,
        "actual_successes": actual_successes,
        "control_observations": mean_control_observations,
        "control_successes": mean_control_successes,
        "control_success_matrix": control_successes,
    }


# ============================================================
# MOVING-BLOCK BOOTSTRAP
# ============================================================

def moving_block_bootstrap(
    block_data,
    block_length,
    rng,
):

    actual_obs = block_data[
        "actual_observations"
    ]

    actual_success = block_data[
        "actual_successes"
    ]

    control_obs = block_data[
        "control_observations"
    ]

    control_success = block_data[
        "control_successes"
    ]

    number_of_blocks = len(actual_obs)

    if block_length > number_of_blocks:
        raise ValueError(
            "Bootstrap block length exceeds available blocks."
        )

    number_of_segments = int(
        np.ceil(
            number_of_blocks / block_length
        )
    )

    results = np.empty(
        BOOTSTRAP_REPEATS,
        dtype=float,
    )

    for start in range(
        0,
        BOOTSTRAP_REPEATS,
        500,
    ):

        batch_size = min(
            500,
            BOOTSTRAP_REPEATS - start,
        )

        starts = rng.integers(
            0,
            number_of_blocks - block_length + 1,
            size=(
                batch_size,
                number_of_segments,
            ),
        )

        offsets = np.arange(
            block_length
        )

        sampled = (
            starts[:, :, None]
            + offsets[None, None, :]
        )

        sampled = sampled.reshape(
            batch_size,
            -1,
        )[:, :number_of_blocks]

        actual_denominator = (
            actual_obs[sampled].sum(axis=1)
        )

        actual_numerator = (
            actual_success[sampled].sum(axis=1)
        )

        control_denominator = (
            control_obs[sampled].sum(axis=1)
        )

        control_numerator = (
            control_success[sampled].sum(axis=1)
        )

        valid = (
            (actual_denominator > 0)
            & (control_denominator > 0)
        )

        differences = np.full(
            batch_size,
            np.nan,
        )

        actual_rate = (
            actual_numerator[valid]
            / actual_denominator[valid]
        )

        control_rate = (
            control_numerator[valid]
            / control_denominator[valid]
        )

        differences[valid] = (
            actual_rate - control_rate
        ) * 100

        results[
            start:start + batch_size
        ] = differences

    results = results[
        np.isfinite(results)
    ]

    if len(results) < BOOTSTRAP_REPEATS * 0.95:
        raise ValueError(
            "Too many invalid bootstrap replicates."
        )

    return {
        "ci_lower": float(
            np.quantile(results, 0.025)
        ),
        "ci_upper": float(
            np.quantile(results, 0.975)
        ),
        "bootstrap_replicates": len(results),
    }


# ============================================================
# BUILD STATISTICAL RESULTS
# ============================================================

def build_statistical_results(
    actual,
    controls,
):

    print("\nRUNNING RANDOMIZATION TESTS")
    print("=" * 75)

    actual_total, control_total = aggregate_populations(
        actual,
        controls,
    )

    results = []

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    for metric_name, metric_column in METRICS.items():

        print(f"\nMetric: {metric_name}")

        for horizon in HORIZONS:

            for approach in APPROACHES:

                actual_row = actual_total[
                    (actual_total["horizon"] == horizon)
                    & (actual_total["approach"] == approach)
                ]

                control_rows = control_total[
                    (control_total["horizon"] == horizon)
                    & (control_total["approach"] == approach)
                ]

                if len(actual_row) != 1:
                    raise ValueError(
                        f"Unexpected actual group: "
                        f"{horizon}, {approach}"
                    )

                actual_row = actual_row.iloc[0]

                control_rows = (
                    control_rows.sort_values("repeat")
                )

                if len(control_rows) != EXPECTED_REPEATS:
                    raise ValueError(
                        "Unexpected number of randomized results."
                    )

                test = randomization_test(
                    actual_successes=float(
                        actual_row[metric_column]
                    ),
                    actual_observations=float(
                        actual_row["observations"]
                    ),
                    randomized_successes=(
                        control_rows[metric_column].to_numpy(
                            dtype=float
                        )
                    ),
                    randomized_observations=(
                        control_rows["observations"].to_numpy(
                            dtype=float
                        )
                    ),
                )

                row = {
                    "metric": metric_name,
                    "horizon": horizon,
                    "approach": approach,
                    **test,
                }

                # ------------------------------------------------
                # PRIMARY ENTRY BOOTSTRAP
                # ------------------------------------------------

                if metric_name == PRIMARY_METRIC:

                    block_data = prepare_block_data(
                        actual,
                        controls,
                        horizon,
                        approach,
                        metric_column,
                    )

                    for block_length in BLOCK_LENGTHS:

                        bootstrap = moving_block_bootstrap(
                            block_data,
                            block_length,
                            rng,
                        )

                        prefix = (
                            f"bootstrap_{block_length}_block"
                        )

                        row[f"{prefix}_ci_lower_pp"] = (
                            bootstrap["ci_lower"]
                        )

                        row[f"{prefix}_ci_upper_pp"] = (
                            bootstrap["ci_upper"]
                        )

                    results.append(row)

                else:

                    results.append(row)

                print(
                    f"  Horizon {horizon:2} | "
                    f"{approach:10} | "
                    f"Difference {test['difference_pp']:+.3f} pp | "
                    f"p={test['p_two_sided']:.4f}"
                )

    summary = pd.DataFrame(results)

    # --------------------------------------------------------
    # HOLM CORRECTION: SIX PRIMARY ENTRY TESTS
    # --------------------------------------------------------

    primary = summary[
        summary["metric"] == PRIMARY_METRIC
    ].copy()

    if len(primary) != 6:
        raise ValueError(
            "Expected exactly six primary entry comparisons."
        )

    adjusted = holm_adjust(
        primary["p_two_sided"].to_numpy()
    )

    summary["holm_adjusted_p"] = np.nan

    summary.loc[
        primary.index,
        "holm_adjusted_p",
    ] = adjusted

    summary["primary_test"] = (
        summary["metric"] == PRIMARY_METRIC
    )

    return summary


# ============================================================
# SAVE BLOCK-LEVEL DIAGNOSTICS
# ============================================================

def build_block_diagnostics(
    actual,
    controls,
):

    rows = []

    for horizon in HORIZONS:

        for approach in APPROACHES:

            actual_subset = actual[
                (actual["horizon"] == horizon)
                & (actual["approach"] == approach)
            ]

            control_subset = controls[
                (controls["horizon"] == horizon)
                & (controls["approach"] == approach)
            ]

            actual_block = (
                actual_subset.groupby("time_block")
                .sum(numeric_only=True)
            )

            control_block = (
                control_subset.groupby(
                    ["repeat", "time_block"]
                )
                .sum(numeric_only=True)
                .reset_index()
            )

            all_blocks = range(
                EXPECTED_TIME_BLOCKS
            )

            for block in all_blocks:

                if block in actual_block.index:

                    actual_row = actual_block.loc[block]

                    actual_obs = float(
                        actual_row["observations"]
                    )

                    actual_entries = float(
                        actual_row["entered_count"]
                    )

                else:

                    actual_obs = 0
                    actual_entries = 0

                current_control = control_block[
                    control_block["time_block"] == block
                ]

                if current_control.empty:

                    random_mean = np.nan
                    random_sd = np.nan

                else:

                    rates = (
                        current_control["entered_count"]
                        / current_control["observations"]
                        * 100
                    )

                    random_mean = float(
                        rates.mean()
                    )

                    random_sd = float(
                        rates.std(ddof=1)
                    )

                actual_rate = (
                    actual_entries / actual_obs * 100
                    if actual_obs > 0
                    else np.nan
                )

                rows.append({
                    "horizon": horizon,
                    "approach": approach,
                    "time_block": block,
                    "actual_observations": actual_obs,
                    "actual_entry_rate_pct": actual_rate,
                    "random_entry_rate_mean_pct": random_mean,
                    "random_entry_rate_sd_pp": random_sd,
                    "difference_pp": (
                        actual_rate - random_mean
                        if np.isfinite(actual_rate)
                        and np.isfinite(random_mean)
                        else np.nan
                    ),
                })

    return pd.DataFrame(rows)


# ============================================================
# DISPLAY REPORT
# ============================================================

def display_report(summary):

    print("\n")
    print("=" * 90)
    print("ATLAS V19 - STATISTICAL VALIDATION")
    print("=" * 90)

    primary = summary[
        summary["metric"] == PRIMARY_METRIC
    ].copy()

    print("\nPRIMARY ENTRY RESULTS")
    print("-" * 90)

    display_columns = [
        "horizon",
        "approach",
        "actual_rate_pct",
        "random_mean_rate_pct",
        "difference_pp",
        "p_two_sided",
        "holm_adjusted_p",
        "bootstrap_5_block_ci_lower_pp",
        "bootstrap_5_block_ci_upper_pp",
        "bootstrap_10_block_ci_lower_pp",
        "bootstrap_10_block_ci_upper_pp",
        "bootstrap_15_block_ci_lower_pp",
        "bootstrap_15_block_ci_upper_pp",
    ]

    print(
        primary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nSECONDARY OUTCOMES")
    print("-" * 90)

    secondary = summary[
        summary["metric"] != PRIMARY_METRIC
    ]

    print(
        secondary[
            [
                "metric",
                "horizon",
                "approach",
                "actual_rate_pct",
                "random_mean_rate_pct",
                "difference_pp",
                "p_two_sided",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\nINTERPRETATION GUIDE")
    print("-" * 90)

    print(
        "Primary tests: entry rates across six horizon/approach groups."
    )

    print(
        "Holm-adjusted p-values control family-wise error "
        "across these six comparisons."
    )

    print(
        "Bootstrap intervals measure uncertainty using "
        "contiguous time-block resampling."
    )

    print(
        "Secondary outcomes are exploratory and are not "
        "included in the six-test Holm correction."
    )

    print(
        "A statistically detectable difference does not "
        "establish trading profitability."
    )


# ============================================================
# SAVE MANIFEST
# ============================================================

def save_manifest(summary):

    manifest = {
        "project": "ATLAS V19",
        "stage": "Statistical validation",
        "randomization_repeats": EXPECTED_REPEATS,
        "randomization_repeat_ids": {
            "minimum": 1,
            "maximum": EXPECTED_REPEATS,
        },
        "actual_eligible_observations": (
            EXPECTED_ACTUAL_OBSERVATIONS
        ),
        "evaluated_populations": {
            str(horizon): EXPECTED_EVALUATED_POPULATIONS[horizon]
            for horizon in HORIZONS
        },
        "evaluated_total_per_horizon": {
            str(horizon): sum(
                EXPECTED_EVALUATED_POPULATIONS[horizon].values()
            )
            for horizon in HORIZONS
        },
        "time_block_size_candles": TIME_BLOCK_SIZE,
        "expected_time_blocks": EXPECTED_TIME_BLOCKS,
        "primary_metric": PRIMARY_METRIC,
        "primary_comparisons": 6,
        "secondary_metrics": [
            "traversal",
            "closed_beyond_far",
            "reversal",
        ],
        "randomization_test": {
            "method": (
                "Two-sided Monte Carlo test centred on "
                "the randomized distribution mean."
            ),
            "plus_one_correction": True,
            "p_value_resolution": (
                1 / (EXPECTED_REPEATS + 1)
            ),
        },
        "multiple_testing": {
            "method": "Holm",
            "number_of_primary_tests": 6,
        },
        "bootstrap": {
            "method": "Non-circular moving-block bootstrap",
            "block_lengths": BLOCK_LENGTHS,
            "repeats": BOOTSTRAP_REPEATS,
            "confidence_level": 0.95,
            "missing_time_blocks_preserved": True,
            "seed": RANDOM_SEED,
        },
        "statistical_testing_performed": True,
        "profitability_established": False,
    }

    with open(
        OUTPUT_MANIFEST,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 90)
    print("ATLAS V19 - STATISTICAL VALIDATION")
    print("=" * 90)

    actual, controls = load_inputs()

    actual, controls = validate_inputs(
        actual,
        controls,
    )

    summary = build_statistical_results(
        actual,
        controls,
    )

    block_diagnostics = build_block_diagnostics(
        actual,
        controls,
    )

    summary.to_csv(
        OUTPUT_SUMMARY,
        index=False,
    )

    block_diagnostics.to_csv(
        OUTPUT_BLOCKS,
        index=False,
    )

    save_manifest(summary)

    display_report(summary)

    print("\nOUTPUT FILES")
    print("=" * 75)

    print(OUTPUT_SUMMARY)
    print(OUTPUT_BLOCKS)
    print(OUTPUT_MANIFEST)

    print("\nV19 STATISTICAL VALIDATION COMPLETED.")


if __name__ == "__main__":
    main()