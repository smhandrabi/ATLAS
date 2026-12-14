from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data/processed/v19")

V20_11_DIR = BASE_DIR / "v20_11"

V20_12_DIR = BASE_DIR / "v20_12"

INTERACTION_DIR = V20_11_DIR / "interactions"

OUTPUT_DIR = V20_12_DIR / "joint_entry_reversal"

OUTPUT_FILE = (
    OUTPUT_DIR
    / "v20_12_joint_entry_reversal_inference.csv"
)

EXPECTED_REPEATS = 999

EXPECTED_THRESHOLDS = [
    0.15,
    0.25,
    0.35,
]

EXPECTED_HORIZONS = [
    3,
    6,
    12,
]

EXPECTED_APPROACHES = [
    "From Above",
    "From Below",
]

EXPECTED_ACTUAL_GROUPS = {
    0.15: 465,
    0.25: 498,
    0.35: 507,
}

EXPECTED_COMPARISONS = (
    len(EXPECTED_THRESHOLDS)
    * len(EXPECTED_HORIZONS)
    * len(EXPECTED_APPROACHES)
)

GROUP_COLUMNS = [
    "horizon",
    "approach",
    "time_block",
    "volatility_bin",
]

REVERSAL_THRESHOLD_ATR = 0.25


# ============================================================
# ASSERTION HELPER
# ============================================================

def check(condition, message):

    if not condition:
        raise AssertionError(message)


# ============================================================
# HOLM MULTIPLE-COMPARISON CORRECTION
# ============================================================

def holm_adjust(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    number = len(p_values)

    order = np.argsort(p_values)

    adjusted = np.empty(number)

    running_max = 0.0

    for rank, index in enumerate(order):

        multiplier = number - rank

        candidate = (
            multiplier
            * p_values[index]
        )

        running_max = max(
            running_max,
            candidate,
        )

        adjusted[index] = min(
            running_max,
            1.0,
        )

    return adjusted


# ============================================================
# INPUT PATHS
# ============================================================

def get_input_paths(threshold):

    threshold_code = int(
        threshold * 100
    )

    threshold_dir = (
        INTERACTION_DIR
        / f"threshold_{threshold_code:03d}"
    )

    actual_file = (
        threshold_dir
        / f"actual_interactions_{threshold_code:03d}.csv"
    )

    random_file = (
        threshold_dir
        / f"random_interactions_{threshold_code:03d}.csv"
    )

    return actual_file, random_file


# ============================================================
# LOAD INPUT FILES
# ============================================================

def load_inputs():

    actual_parts = []

    random_parts = []

    for threshold in EXPECTED_THRESHOLDS:

        actual_file, random_file = (
            get_input_paths(threshold)
        )

        if not actual_file.exists():
            raise FileNotFoundError(actual_file)

        if not random_file.exists():
            raise FileNotFoundError(random_file)

        print(
            f"\nLoading threshold {threshold:.2f} ATR..."
        )

        actual = pd.read_csv(actual_file)

        randomized = pd.read_csv(random_file)

        actual["threshold_atr"] = threshold

        randomized["threshold_atr"] = threshold

        actual_parts.append(actual)

        random_parts.append(randomized)

        print(
            "Actual groups:",
            len(actual),
        )

        print(
            "Randomized groups:",
            len(randomized),
        )

    actual = pd.concat(
        actual_parts,
        ignore_index=True,
    )

    randomized = pd.concat(
        random_parts,
        ignore_index=True,
    )

    return actual, randomized


# ============================================================
# VALIDATE INPUT STRUCTURE
# ============================================================

def validate_input_structure(actual, randomized):

    required_actual = [
        "threshold_atr",
        *GROUP_COLUMNS,
        "observations",
        "entered_count",
        "reversed_025_atr_count",
    ]

    required_random = [
        "threshold_atr",
        "repeat",
        *GROUP_COLUMNS,
        "observations",
        "entered_count",
        "reversed_025_atr_count",
    ]

    missing_actual = [
        column
        for column in required_actual
        if column not in actual.columns
    ]

    missing_random = [
        column
        for column in required_random
        if column not in randomized.columns
    ]

    check(
        not missing_actual,
        f"Actual file missing columns: {missing_actual}",
    )

    check(
        not missing_random,
        f"Randomized file missing columns: {missing_random}",
    )

    # --------------------------------------------------------
    # ACTUAL GROUP STRUCTURE
    # --------------------------------------------------------

    actual_keys = [
        "threshold_atr",
        *GROUP_COLUMNS,
    ]

    check(
        not actual.duplicated(actual_keys).any(),
        "Duplicate actual interaction groups detected.",
    )

    for threshold in EXPECTED_THRESHOLDS:

        subset = actual[
            actual["threshold_atr"] == threshold
        ]

        expected_count = EXPECTED_ACTUAL_GROUPS[
            threshold
        ]

        check(
            len(subset) == expected_count,
            (
                f"Unexpected actual group count for "
                f"{threshold}: expected {expected_count}, "
                f"found {len(subset)}."
            ),
        )

    # --------------------------------------------------------
    # HORIZON AND APPROACH VALIDATION
    # --------------------------------------------------------

    check(
        set(actual["horizon"].unique())
        == set(EXPECTED_HORIZONS),
        "Actual horizon values are incomplete or incorrect.",
    )

    check(
        set(actual["approach"].unique())
        == set(EXPECTED_APPROACHES),
        "Actual approach values are incomplete or incorrect.",
    )

    check(
        set(randomized["horizon"].unique())
        == set(EXPECTED_HORIZONS),
        "Randomized horizon values are incomplete or incorrect.",
    )

    check(
        set(randomized["approach"].unique())
        == set(EXPECTED_APPROACHES),
        "Randomized approach values are incomplete or incorrect.",
    )

    # --------------------------------------------------------
    # RANDOMIZED GROUP STRUCTURE
    # --------------------------------------------------------

    random_keys = [
        "threshold_atr",
        "repeat",
        *GROUP_COLUMNS,
    ]

    check(
        not randomized.duplicated(random_keys).any(),
        "Duplicate randomized interaction groups detected.",
    )

    for threshold in EXPECTED_THRESHOLDS:

        subset = randomized[
            randomized["threshold_atr"] == threshold
        ]

        expected_count = (
            EXPECTED_ACTUAL_GROUPS[threshold]
            * EXPECTED_REPEATS
        )

        check(
            len(subset) == expected_count,
            (
                f"Unexpected randomized group count for "
                f"{threshold}: expected {expected_count}, "
                f"found {len(subset)}."
            ),
        )

        found_repeats = set(
            subset["repeat"].unique()
        )

        expected_repeats = set(
            range(
                1,
                EXPECTED_REPEATS + 1,
            )
        )

        check(
            found_repeats == expected_repeats,
            (
                f"Incomplete repeat numbering "
                f"for threshold {threshold}."
            ),
        )

    # --------------------------------------------------------
    # COUNT VALIDATION
    # --------------------------------------------------------

    count_columns = [
        "observations",
        "entered_count",
        "reversed_025_atr_count",
    ]

    for name, dataframe in [
        ("Actual", actual),
        ("Randomized", randomized),
    ]:

        for column in count_columns:

            values = dataframe[column]

            check(
                values.notna().all(),
                f"{name}: missing values in {column}.",
            )

            check(
                np.isfinite(values).all(),
                f"{name}: non-finite values in {column}.",
            )

            check(
                (values >= 0).all(),
                f"{name}: negative values in {column}.",
            )

            check(
                np.equal(
                    values,
                    np.floor(values),
                ).all(),
                f"{name}: non-integer counts in {column}.",
            )

        check(
            (dataframe["observations"] > 0).all(),
            f"{name}: zero observations detected.",
        )

        check(
            (
                dataframe["entered_count"]
                <= dataframe["observations"]
            ).all(),
            f"{name}: entered count exceeds observations.",
        )

        check(
            (
                dataframe["reversed_025_atr_count"]
                <= dataframe["entered_count"]
            ).all(),
            f"{name}: reversal count exceeds entry count.",
        )

    print("\nINPUT STRUCTURE VALIDATION")
    print("=" * 75)

    print("Actual group structure: PASSED")
    print("Randomized group structure: PASSED")
    print("Horizon validation: PASSED")
    print("Approach validation: PASSED")
    print("Repeat numbering: PASSED")
    print("Count validation: PASSED")


# ============================================================
# AGGREGATE ACTUAL COUNTS
# ============================================================

def aggregate_actual(actual):

    result = (
        actual.groupby(
            [
                "threshold_atr",
                "horizon",
                "approach",
            ],
            observed=True,
        )[
            [
                "observations",
                "entered_count",
                "reversed_025_atr_count",
            ]
        ]
        .sum()
        .reset_index()
    )

    check(
        len(result) == EXPECTED_COMPARISONS,
        "Actual aggregation did not produce 18 comparisons.",
    )

    return result


# ============================================================
# AGGREGATE RANDOMIZED COUNTS
# ============================================================

def aggregate_randomized(randomized):

    result = (
        randomized.groupby(
            [
                "threshold_atr",
                "repeat",
                "horizon",
                "approach",
            ],
            observed=True,
        )[
            [
                "observations",
                "entered_count",
                "reversed_025_atr_count",
            ]
        ]
        .sum()
        .reset_index()
    )

    expected_rows = (
        EXPECTED_COMPARISONS
        * EXPECTED_REPEATS
    )

    check(
        len(result) == expected_rows,
        (
            f"Expected {expected_rows} aggregated randomized "
            f"comparisons, found {len(result)}."
        ),
    )

    return result


# ============================================================
# VALIDATE AGGREGATED COMPARISONS
# ============================================================

def validate_aggregated_comparisons(
    actual_summary,
    random_summary,
):

    expected_keys = {
        (threshold, horizon, approach)

        for threshold in EXPECTED_THRESHOLDS
        for horizon in EXPECTED_HORIZONS
        for approach in EXPECTED_APPROACHES
    }

    actual_keys = set(
        zip(
            actual_summary["threshold_atr"],
            actual_summary["horizon"],
            actual_summary["approach"],
        )
    )

    check(
        actual_keys == expected_keys,
        "Aggregated actual comparisons are incomplete.",
    )

    random_keys = set(
        zip(
            random_summary["threshold_atr"],
            random_summary["horizon"],
            random_summary["approach"],
        )
    )

    check(
        random_keys == expected_keys,
        "Aggregated randomized comparisons are incomplete.",
    )

    for threshold in EXPECTED_THRESHOLDS:

        subset = random_summary[
            random_summary["threshold_atr"] == threshold
        ]

        for horizon in EXPECTED_HORIZONS:

            for approach in EXPECTED_APPROACHES:

                matching = subset[
                    (subset["horizon"] == horizon)
                    & (subset["approach"] == approach)
                ]

                check(
                    len(matching) == EXPECTED_REPEATS,
                    (
                        "Incorrect repeat count after aggregation: "
                        f"{threshold}, {horizon}, {approach}."
                    ),
                )

    print("Aggregated comparison structure: PASSED")


# ============================================================
# VALIDATE DENOMINATOR IDENTITY
# ============================================================

def validate_denominators(
    actual_summary,
    random_summary,
):

    print("\nChecking actual/randomized denominator identity...")

    actual_lookup = actual_summary.set_index(
        [
            "threshold_atr",
            "horizon",
            "approach",
        ]
    )["observations"]

    for _, row in random_summary.iterrows():

        key = (
            row["threshold_atr"],
            row["horizon"],
            row["approach"],
        )

        actual_observations = actual_lookup.loc[key]

        random_observations = row["observations"]

        check(
            actual_observations == random_observations,
            (
                "Denominator mismatch detected: "
                f"{key}, actual={actual_observations}, "
                f"random={random_observations}."
            ),
        )

    print("Actual/randomized denominator identity: PASSED")


# ============================================================
# CALCULATE JOINT REVERSAL RATE
# ============================================================

def calculate_joint_rate(dataframe):

    return (
        dataframe["reversed_025_atr_count"]
        / dataframe["observations"]
        * 100
    )


# ============================================================
# RANDOMIZATION INFERENCE
# ============================================================

def calculate_inference(
    actual_summary,
    random_summary,
):

    results = []

    for _, row in actual_summary.iterrows():

        threshold = row["threshold_atr"]

        horizon = row["horizon"]

        approach = row["approach"]

        matching = random_summary[
            (random_summary["threshold_atr"] == threshold)
            & (random_summary["horizon"] == horizon)
            & (random_summary["approach"] == approach)
        ].copy()

        check(
            len(matching) == EXPECTED_REPEATS,
            (
                "Incorrect randomized repeat count for "
                f"{threshold}, {horizon}, {approach}."
            ),
        )

        # ----------------------------------------------------
        # ACTUAL JOINT RATE
        # ----------------------------------------------------

        actual_observations = int(
            row["observations"]
        )

        actual_entered = int(
            row["entered_count"]
        )

        actual_reversed = int(
            row["reversed_025_atr_count"]
        )

        actual_rate = (
            actual_reversed
            / actual_observations
            * 100
        )

        # ----------------------------------------------------
        # RANDOMIZED JOINT RATES
        # ----------------------------------------------------

        random_rates = calculate_joint_rate(
            matching
        ).to_numpy(dtype=float)

        check(
            np.isfinite(random_rates).all(),
            "Non-finite randomized joint rate detected.",
        )

        random_mean = float(
            np.mean(random_rates)
        )

        random_median = float(
            np.median(random_rates)
        )

        random_std = float(
            np.std(
                random_rates,
                ddof=1,
            )
        )

        random_p05 = float(
            np.quantile(
                random_rates,
                0.05,
            )
        )

        random_p95 = float(
            np.quantile(
                random_rates,
                0.95,
            )
        )

        difference = (
            actual_rate - random_mean
        )

        # ----------------------------------------------------
        # UPPER-TAIL RANDOMIZATION TEST
        # ----------------------------------------------------

        upper_extreme = np.sum(
            random_rates >= actual_rate
        )

        p_greater = (
            1 + upper_extreme
        ) / (
            EXPECTED_REPEATS + 1
        )

        # ----------------------------------------------------
        # LOWER-TAIL RANDOMIZATION TEST
        # ----------------------------------------------------

        lower_extreme = np.sum(
            random_rates <= actual_rate
        )

        p_lower = (
            1 + lower_extreme
        ) / (
            EXPECTED_REPEATS + 1
        )

        # ----------------------------------------------------
        # TWO-SIDED RANDOMIZATION TEST
        #
        # Doubled minimum inclusive tail probability.
        # ----------------------------------------------------

        p_two_sided = min(
            1.0,
            2.0 * min(
                p_greater,
                p_lower,
            ),
        )

        # ----------------------------------------------------
        # DISTRIBUTION POSITION
        # ----------------------------------------------------

        percentile = (
            np.sum(
                random_rates < actual_rate
            )
            / EXPECTED_REPEATS
            * 100
        )

        # ----------------------------------------------------
        # STANDARDIZED DIFFERENCE
        # ----------------------------------------------------

        if random_std > 0:

            standardized_difference = (
                difference / random_std
            )

        else:

            standardized_difference = np.nan

        results.append({

            "threshold_atr": threshold,

            "horizon": horizon,

            "approach": approach,

            "actual_observations": (
                actual_observations
            ),

            "actual_entered_count": (
                actual_entered
            ),

            "actual_reversed_count": (
                actual_reversed
            ),

            "actual_joint_reversal_rate": (
                actual_rate
            ),

            "random_mean_joint_rate": (
                random_mean
            ),

            "random_median_joint_rate": (
                random_median
            ),

            "random_std_joint_rate": (
                random_std
            ),

            "random_p05_joint_rate": (
                random_p05
            ),

            "random_p95_joint_rate": (
                random_p95
            ),

            "actual_minus_random_mean_pp": (
                difference
            ),

            "random_distribution_percentile": (
                percentile
            ),

            "standardized_difference": (
                standardized_difference
            ),

            "p_greater": (
                p_greater
            ),

            "p_lower": (
                p_lower
            ),

            "p_two_sided": (
                p_two_sided
            ),

            "random_repeats": (
                len(random_rates)
            ),

        })

    return pd.DataFrame(results)


# ============================================================
# MULTIPLE-COMPARISON CORRECTION
# ============================================================

def apply_multiple_comparison_correction(results):

    results = results.copy()

    check(
        len(results) == EXPECTED_COMPARISONS,
        "Unexpected number of inference comparisons.",
    )

    results["p_greater_holm"] = holm_adjust(
        results["p_greater"]
    )

    results["p_lower_holm"] = holm_adjust(
        results["p_lower"]
    )

    results["p_two_sided_holm"] = holm_adjust(
        results["p_two_sided"]
    )

    results["difference_direction"] = np.where(
        results["actual_minus_random_mean_pp"] > 0,
        "Positive",
        np.where(
            results["actual_minus_random_mean_pp"] < 0,
            "Negative",
            "Equal",
        ),
    )

    results["greater_holm_below_005"] = (
        results["p_greater_holm"] < 0.05
    )

    results["lower_holm_below_005"] = (
        results["p_lower_holm"] < 0.05
    )

    results["two_sided_holm_below_005"] = (
        results["p_two_sided_holm"] < 0.05
    )

    return results


# ============================================================
# PRINT RESULTS
# ============================================================

def print_results(results):

    print("\n")
    print("=" * 100)
    print("V20.12 JOINT ENTRY-AND-REVERSAL INFERENCE")
    print("=" * 100)

    display_columns = [
        "threshold_atr",
        "horizon",
        "approach",
        "actual_joint_reversal_rate",
        "random_mean_joint_rate",
        "actual_minus_random_mean_pp",
        "random_distribution_percentile",
        "p_greater",
        "p_greater_holm",
        "p_two_sided",
        "p_two_sided_holm",
    ]

    print(
        results[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n")
    print("=" * 85)
    print("DIRECTIONAL SUMMARY")
    print("=" * 85)

    print(
        "Positive differences:",
        int(
            (
                results["actual_minus_random_mean_pp"] > 0
            ).sum()
        ),
        "of",
        len(results),
    )

    print(
        "Negative differences:",
        int(
            (
                results["actual_minus_random_mean_pp"] < 0
            ).sum()
        ),
        "of",
        len(results),
    )

    print(
        "Upper-tail Holm-adjusted p < 0.05:",
        int(
            results["greater_holm_below_005"].sum()
        ),
    )

    print(
        "Lower-tail Holm-adjusted p < 0.05:",
        int(
            results["lower_holm_below_005"].sum()
        ),
    )

    print(
        "Two-sided Holm-adjusted p < 0.05:",
        int(
            results["two_sided_holm_below_005"].sum()
        ),
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 90)
    print("ATLAS V20.12 - JOINT ENTRY-AND-REVERSAL INFERENCE")
    print("=" * 90)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # LOAD
    # --------------------------------------------------------

    actual, randomized = load_inputs()

    # --------------------------------------------------------
    # VALIDATE ORIGINAL GROUPS
    # --------------------------------------------------------

    validate_input_structure(
        actual,
        randomized,
    )

    # --------------------------------------------------------
    # AGGREGATE
    # --------------------------------------------------------

    print("\nAggregating actual counts...")

    actual_summary = aggregate_actual(
        actual
    )

    print("Aggregating randomized counts...")

    random_summary = aggregate_randomized(
        randomized
    )

    # --------------------------------------------------------
    # VALIDATE AGGREGATED COMPARISONS
    # --------------------------------------------------------

    validate_aggregated_comparisons(
        actual_summary,
        random_summary,
    )

    # --------------------------------------------------------
    # VALIDATE DENOMINATORS
    # --------------------------------------------------------

    validate_denominators(
        actual_summary,
        random_summary,
    )

    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------

    print("\nCalculating joint reversal inference...")

    results = calculate_inference(
        actual_summary,
        random_summary,
    )

    results = apply_multiple_comparison_correction(
        results
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    results.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    print_results(results)

    print("\nOutput saved:")
    print(OUTPUT_FILE)

    print("\nV20.12 JOINT ENTRY-AND-REVERSAL INFERENCE COMPLETED.")


if __name__ == "__main__":
    main()