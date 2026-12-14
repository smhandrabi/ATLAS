from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

V20_DIR = Path("data/processed/v19/v20_11")

INPUT_DIR = V20_DIR / "conditional_reversals"

SUMMARY_FILE = (
    INPUT_DIR
    / "v20_11_conditional_reversal_summary.csv"
)

REPEAT_FILE = (
    INPUT_DIR
    / "v20_11_conditional_reversal_by_repeat.csv"
)

OUTPUT_FILE = (
    INPUT_DIR
    / "v20_11_conditional_reversal_inference.csv"
)

EXPECTED_REPEATS = 999

EXPECTED_THRESHOLDS = [0.15, 0.25, 0.35]

EXPECTED_HORIZONS = [3, 6, 12]

EXPECTED_APPROACHES = [
    "From Above",
    "From Below",
]

EXPECTED_COMPARISONS = (
    len(EXPECTED_THRESHOLDS)
    * len(EXPECTED_HORIZONS)
    * len(EXPECTED_APPROACHES)
)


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
# LOAD INPUT FILES
# ============================================================

def load_inputs():

    if not SUMMARY_FILE.exists():
        raise FileNotFoundError(SUMMARY_FILE)

    if not REPEAT_FILE.exists():
        raise FileNotFoundError(REPEAT_FILE)

    print("\nLoading conditional reversal summary...")

    summary = pd.read_csv(SUMMARY_FILE)

    print("Loading conditional reversal repeat results...")

    repeats = pd.read_csv(REPEAT_FILE)

    return summary, repeats


# ============================================================
# VALIDATE INPUT STRUCTURE
# ============================================================

def validate_inputs(summary, repeats):

    required_summary = [
        "threshold_atr",
        "horizon",
        "approach",
        "actual_entered_count",
        "actual_conditional_reversal_rate",
        "random_mean_conditional_reversal_rate",
        "random_std_conditional_reversal_rate",
        "random_p05_conditional_reversal_rate",
        "random_p95_conditional_reversal_rate",
        "random_valid_repeats",
    ]

    required_repeats = [
        "threshold_atr",
        "repeat",
        "horizon",
        "approach",
        "entered_count",
        "reversed_count",
        "conditional_reversal_rate",
    ]

    missing_summary = [
        column for column in required_summary
        if column not in summary.columns
    ]

    missing_repeats = [
        column for column in required_repeats
        if column not in repeats.columns
    ]

    check(
        not missing_summary,
        f"Summary missing columns: {missing_summary}",
    )

    check(
        not missing_repeats,
        f"Repeat file missing columns: {missing_repeats}",
    )

    # --------------------------------------------------------
    # EXPECTED SUMMARY COMPARISONS
    # --------------------------------------------------------

    check(
        len(summary) == EXPECTED_COMPARISONS,
        (
            f"Expected {EXPECTED_COMPARISONS} comparisons, "
            f"found {len(summary)}."
        ),
    )

    expected_keys = {
        (threshold, horizon, approach)

        for threshold in EXPECTED_THRESHOLDS
        for horizon in EXPECTED_HORIZONS
        for approach in EXPECTED_APPROACHES
    }

    summary_keys = set(
        zip(
            summary["threshold_atr"],
            summary["horizon"],
            summary["approach"],
        )
    )

    check(
        summary_keys == expected_keys,
        "Summary comparison combinations are incomplete or incorrect.",
    )

    check(
        not summary.duplicated(
            [
                "threshold_atr",
                "horizon",
                "approach",
            ]
        ).any(),
        "Duplicate summary comparisons detected.",
    )

    # --------------------------------------------------------
    # EXPECTED RANDOMIZED REPEAT STRUCTURE
    # --------------------------------------------------------

    repeat_keys = [
        "threshold_atr",
        "repeat",
        "horizon",
        "approach",
    ]

    check(
        not repeats.duplicated(repeat_keys).any(),
        "Duplicate randomized repeat combinations detected.",
    )

    expected_repeat_rows = (
        EXPECTED_COMPARISONS
        * EXPECTED_REPEATS
    )

    check(
        len(repeats) == expected_repeat_rows,
        (
            f"Expected {expected_repeat_rows} repeat rows, "
            f"found {len(repeats)}."
        ),
    )

    # --------------------------------------------------------
    # REPEAT NUMBER VALIDATION
    # --------------------------------------------------------

    for threshold in EXPECTED_THRESHOLDS:

        subset = repeats[
            repeats["threshold_atr"] == threshold
        ]

        found_repeats = set(
            subset["repeat"].unique()
        )

        check(
            found_repeats
            == set(range(1, EXPECTED_REPEATS + 1)),
            f"Incomplete repeat numbering for {threshold}.",
        )

    # --------------------------------------------------------
    # COUNT VALIDATION
    # --------------------------------------------------------

    for column in [
        "entered_count",
        "reversed_count",
    ]:

        values = repeats[column]

        check(
            values.notna().all(),
            f"Missing values in {column}.",
        )

        check(
            np.isfinite(values).all(),
            f"Non-finite values in {column}.",
        )

        check(
            (values >= 0).all(),
            f"Negative values in {column}.",
        )

        check(
            np.equal(
                values,
                np.floor(values),
            ).all(),
            f"Non-integer counts in {column}.",
        )

    check(
        (
            repeats["reversed_count"]
            <= repeats["entered_count"]
        ).all(),
        "Reversal counts exceed entry counts.",
    )

    check(
        (repeats["entered_count"] > 0).all(),
        "Zero-entry randomized group detected.",
    )

    # --------------------------------------------------------
    # RECOMPUTE RANDOMIZED RATES
    # --------------------------------------------------------

    calculated_rates = (
        repeats["reversed_count"]
        / repeats["entered_count"]
        * 100
    )

    check(
        np.allclose(
            calculated_rates,
            repeats["conditional_reversal_rate"],
            rtol=1e-9,
            atol=1e-9,
        ),
        "Saved randomized conditional rates do not match counts.",
    )

    check(
        (summary["actual_entered_count"] > 0).all(),
        "Actual comparison contains zero entries.",
    )

    check(
        (summary["random_valid_repeats"] == EXPECTED_REPEATS).all(),
        "Summary does not contain 999 valid randomized repeats.",
    )

    print("Summary structure: PASSED")
    print("Comparison combinations: PASSED")
    print("Random repeat structure: PASSED")
    print("Count validation: PASSED")
    print("Random rate reconstruction: PASSED")


# ============================================================
# CALCULATE RANDOMIZATION-BASED P-VALUES
# ============================================================

def calculate_inference(summary, repeats):

    results = []

    for _, row in summary.iterrows():

        threshold = row["threshold_atr"]
        horizon = row["horizon"]
        approach = row["approach"]

        matching = repeats[
            (repeats["threshold_atr"] == threshold)
            & (repeats["horizon"] == horizon)
            & (repeats["approach"] == approach)
        ].copy()

        check(
            len(matching) == EXPECTED_REPEATS,
            (
                f"Incorrect repeat count for "
                f"{threshold}, {horizon}, {approach}."
            ),
        )

        random_rates = (
            matching["conditional_reversal_rate"]
            .to_numpy(dtype=float)
        )

        actual_rate = float(
            row["actual_conditional_reversal_rate"]
        )

        random_mean = float(
            np.mean(random_rates)
        )

        random_std = float(
            np.std(random_rates, ddof=1)
        )

        random_median = float(
            np.median(random_rates)
        )

        difference = actual_rate - random_mean

        # ----------------------------------------------------
        # ONE-SIDED TEST
        #
        # H1: Actual conditional reversal rate is greater
        #     than the randomized distribution.
        # ----------------------------------------------------

        greater_or_equal = np.sum(
            random_rates >= actual_rate
        )

        p_greater = (
            1 + greater_or_equal
        ) / (
            EXPECTED_REPEATS + 1
        )

        # ----------------------------------------------------
        # LOWER-TAIL TEST
        #
        # H1: Actual conditional reversal rate is lower
        #     than the randomized distribution.
        # ----------------------------------------------------

        less_or_equal = np.sum(
            random_rates <= actual_rate
        )

        p_lower = (
            1 + less_or_equal
        ) / (
            EXPECTED_REPEATS + 1
        )

        # ----------------------------------------------------
        # TWO-SIDED CENTERED RANDOMIZATION TEST
        #
        # Compare absolute deviation from random mean.
        # ----------------------------------------------------

        observed_deviation = abs(
            actual_rate - random_mean
        )

        random_deviations = np.abs(
            random_rates - random_mean
        )

        extreme_deviations = np.sum(
            random_deviations >= observed_deviation
        )

        p_two_sided = (
            1 + extreme_deviations
        ) / (
            EXPECTED_REPEATS + 1
        )

        # ----------------------------------------------------
        # RANDOMIZED DISTRIBUTION POSITION
        # ----------------------------------------------------

        percentile = (
            np.sum(random_rates < actual_rate)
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

            "actual_entered_count": int(
                row["actual_entered_count"]
            ),

            "actual_conditional_reversal_rate": (
                actual_rate
            ),

            "random_mean_rate": random_mean,

            "random_median_rate": random_median,

            "random_std_rate": random_std,

            "random_p05_rate": float(
                np.quantile(random_rates, 0.05)
            ),

            "random_p95_rate": float(
                np.quantile(random_rates, 0.95)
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

            "p_greater": p_greater,

            "p_lower": p_lower,

            "p_two_sided": p_two_sided,

            "random_repeats": len(random_rates),

        })

    return pd.DataFrame(results)


# ============================================================
# MULTIPLE-COMPARISON CORRECTION
# ============================================================

def apply_multiple_comparison_correction(results):

    results = results.copy()

    # --------------------------------------------------------
    # HOLM ADJUSTMENT
    # --------------------------------------------------------

    results["p_greater_holm"] = holm_adjust(
        results["p_greater"]
    )

    results["p_two_sided_holm"] = holm_adjust(
        results["p_two_sided"]
    )

    # --------------------------------------------------------
    # DESCRIPTIVE FLAGS
    # --------------------------------------------------------

    results["greater_direction"] = np.where(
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

    results["two_sided_holm_below_005"] = (
        results["p_two_sided_holm"] < 0.05
    )

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 85)
    print("ATLAS V20.11 - CONDITIONAL REVERSAL INFERENCE")
    print("=" * 85)

    summary, repeats = load_inputs()

    validate_inputs(
        summary,
        repeats,
    )

    print("\nCalculating randomization-based inference...")

    results = calculate_inference(
        summary,
        repeats,
    )

    results = apply_multiple_comparison_correction(
        results
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    results.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n")
    print("=" * 85)
    print("CONDITIONAL REVERSAL INFERENCE RESULTS")
    print("=" * 85)

    display_columns = [
        "threshold_atr",
        "horizon",
        "approach",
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

    # --------------------------------------------------------
    # DIRECTIONAL SUMMARY
    # --------------------------------------------------------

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
        "One-sided Holm-adjusted p < 0.05:",
        int(
            results["greater_holm_below_005"].sum()
        ),
    )

    print(
        "Two-sided Holm-adjusted p < 0.05:",
        int(
            results["two_sided_holm_below_005"].sum()
        ),
    )

    print("\nInference report saved:")
    print(OUTPUT_FILE)

    print(
        "\nV20.11 CONDITIONAL REVERSAL INFERENCE COMPLETED."
    )


if __name__ == "__main__":
    main()