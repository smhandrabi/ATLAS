from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data/processed/v19")

INPUT_FILE = (
    BASE_DIR
    / "v20_13"
    / "joint_outcome_decomposition"
    / "v20_13_joint_outcome_decomposition_audit.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "v20_14"
    / "entry_reversal_contributions"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "v20_14_entry_reversal_contributions.csv"
)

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

EXPECTED_REPEATS = 999

EXPECTED_COMPARISONS = 18

TOLERANCE = 1e-9


# ============================================================
# ASSERTION HELPER
# ============================================================

def check(condition, message):

    if not condition:
        raise AssertionError(message)


# ============================================================
# LOAD INPUT
# ============================================================

def load_input():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    dataframe = pd.read_csv(INPUT_FILE)

    print("Loaded V20.13 decomposition output.")

    print("Rows:", len(dataframe))

    return dataframe


# ============================================================
# VALIDATE INPUT
# ============================================================

def validate_input(dataframe):

    required_columns = [

        "threshold_atr",
        "horizon",
        "approach",

        "random_repeats",

        "actual_entry_rate_pct",
        "random_mean_entry_rate_pct",

        "actual_conditional_reversal_rate_pct",
        "random_mean_conditional_reversal_rate_pct",

        "actual_joint_reversal_rate_pct",
        "random_mean_joint_reversal_rate_pct",

        "random_product_of_mean_rates_pct",
        "random_covariance_effect_pp",

        "actual_minus_random_entry_pp",
        "actual_minus_random_conditional_reversal_pp",
        "actual_minus_random_joint_reversal_pp",

    ]

    missing = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    check(
        not missing,
        f"Missing input columns: {missing}",
    )

    check(
        len(dataframe) == EXPECTED_COMPARISONS,
        "Expected exactly 18 comparisons.",
    )

    check(
        not dataframe.duplicated(
            [
                "threshold_atr",
                "horizon",
                "approach",
            ]
        ).any(),
        "Duplicate comparison combinations detected.",
    )

    expected_keys = {

        (threshold, horizon, approach)

        for threshold in EXPECTED_THRESHOLDS

        for horizon in EXPECTED_HORIZONS

        for approach in EXPECTED_APPROACHES

    }

    actual_keys = set(

        zip(
            dataframe["threshold_atr"],
            dataframe["horizon"],
            dataframe["approach"],
        )

    )

    check(
        actual_keys == expected_keys,
        "Comparison combinations are incomplete or incorrect.",
    )

    check(
        (
            dataframe["random_repeats"]
            == EXPECTED_REPEATS
        ).all(),
        "Incorrect randomized repeat count.",
    )

    numeric_columns = [

        "actual_entry_rate_pct",
        "random_mean_entry_rate_pct",

        "actual_conditional_reversal_rate_pct",
        "random_mean_conditional_reversal_rate_pct",

        "actual_joint_reversal_rate_pct",
        "random_mean_joint_reversal_rate_pct",

        "random_product_of_mean_rates_pct",
        "random_covariance_effect_pp",

        "actual_minus_random_entry_pp",
        "actual_minus_random_conditional_reversal_pp",
        "actual_minus_random_joint_reversal_pp",

    ]

    for column in numeric_columns:

        values = dataframe[column].to_numpy(
            dtype=float
        )

        check(
            np.isfinite(values).all(),
            f"Non-finite values detected in {column}.",
        )

    print("\nINPUT VALIDATION")
    print("=" * 75)

    print("Required columns: PASSED")
    print("18 comparison combinations: PASSED")
    print("Duplicate check: PASSED")
    print("Randomized repeat count: PASSED")
    print("Numeric values: PASSED")


# ============================================================
# CALCULATE SYMMETRIC CONTRIBUTIONS
# ============================================================

def calculate_contributions(dataframe):

    results = dataframe.copy()

    # --------------------------------------------------------
    # EXTRACT RATES
    # --------------------------------------------------------

    actual_entry = results[
        "actual_entry_rate_pct"
    ]

    random_entry = results[
        "random_mean_entry_rate_pct"
    ]

    actual_conditional = results[
        "actual_conditional_reversal_rate_pct"
    ]

    random_conditional = results[
        "random_mean_conditional_reversal_rate_pct"
    ]

    # --------------------------------------------------------
    # ENTRY CONTRIBUTION
    # --------------------------------------------------------

    results["entry_contribution_pp"] = (

        (actual_entry - random_entry)

        * (actual_conditional + random_conditional)

        / 200

    )

    # --------------------------------------------------------
    # CONDITIONAL REVERSAL CONTRIBUTION
    # --------------------------------------------------------

    results["conditional_reversal_contribution_pp"] = (

        (actual_conditional - random_conditional)

        * (actual_entry + random_entry)

        / 200

    )

    # --------------------------------------------------------
    # RANDOMIZATION COVARIANCE ADJUSTMENT
    # --------------------------------------------------------

    results["covariance_adjustment_pp"] = (

        -results["random_covariance_effect_pp"]

    )

    # --------------------------------------------------------
    # RECONSTRUCT JOINT DIFFERENCE
    # --------------------------------------------------------

    results["reconstructed_joint_difference_pp"] = (

        results["entry_contribution_pp"]

        + results["conditional_reversal_contribution_pp"]

        + results["covariance_adjustment_pp"]

    )

    # --------------------------------------------------------
    # ORIGINAL JOINT DIFFERENCE
    # --------------------------------------------------------

    results["original_joint_difference_pp"] = (

        results["actual_joint_reversal_rate_pct"]

        - results["random_mean_joint_reversal_rate_pct"]

    )

    # --------------------------------------------------------
    # RECONCILIATION ERROR
    # --------------------------------------------------------

    results["contribution_reconciliation_error_pp"] = (

        results["original_joint_difference_pp"]

        - results["reconstructed_joint_difference_pp"]

    )

    return results


# ============================================================
# VERIFY COMPONENTS
# ============================================================

def verify_contributions(results):

    # --------------------------------------------------------
    # ENTRY DIFFERENCE RECONCILIATION
    # --------------------------------------------------------

    entry_error = np.abs(

        results["actual_minus_random_entry_pp"]

        - (

            results["actual_entry_rate_pct"]

            - results["random_mean_entry_rate_pct"]

        )

    )

    check(
        (entry_error <= TOLERANCE).all(),
        "Entry difference reconciliation failed.",
    )

    # --------------------------------------------------------
    # CONDITIONAL DIFFERENCE RECONCILIATION
    # --------------------------------------------------------

    conditional_error = np.abs(

        results[
            "actual_minus_random_conditional_reversal_pp"
        ]

        - (

            results[
                "actual_conditional_reversal_rate_pct"
            ]

            - results[
                "random_mean_conditional_reversal_rate_pct"
            ]

        )

    )

    check(
        (conditional_error <= TOLERANCE).all(),
        "Conditional reversal difference reconciliation failed.",
    )

    # --------------------------------------------------------
    # RANDOMIZED COVARIANCE RECONCILIATION
    # --------------------------------------------------------

    covariance_error = np.abs(

        results["random_covariance_effect_pp"]

        - (

            results["random_mean_joint_reversal_rate_pct"]

            - results["random_product_of_mean_rates_pct"]

        )

    )

    check(
        (covariance_error <= TOLERANCE).all(),
        "Randomization covariance reconciliation failed.",
    )

    # --------------------------------------------------------
    # JOINT DIFFERENCE RECONCILIATION
    # --------------------------------------------------------

    joint_error = np.abs(

        results["contribution_reconciliation_error_pp"]

    )

    maximum_error = float(
        joint_error.max()
    )

    check(
        maximum_error <= TOLERANCE,
        (
            "Joint contribution decomposition failed. "
            f"Maximum error: {maximum_error}"
        ),
    )

    print("\nCONTRIBUTION VALIDATION")
    print("=" * 75)

    print("Entry difference reconciliation: PASSED")
    print("Conditional reversal reconciliation: PASSED")
    print("Randomization covariance reconciliation: PASSED")

    print(
        "Joint difference reconstruction: PASSED"
    )

    print(
        "Maximum reconciliation error:",
        f"{maximum_error:.12g} pp",
    )


# ============================================================
# CLASSIFY CONTRIBUTIONS
# ============================================================

def classify_contributions(results):

    results = results.copy()

    results["entry_contribution_direction"] = np.where(

        results["entry_contribution_pp"] > 0,

        "Positive",

        np.where(
            results["entry_contribution_pp"] < 0,
            "Negative",
            "Neutral",
        ),

    )

    results["conditional_contribution_direction"] = np.where(

        results["conditional_reversal_contribution_pp"] > 0,

        "Positive",

        np.where(
            results["conditional_reversal_contribution_pp"] < 0,
            "Negative",
            "Neutral",
        ),

    )

    results["covariance_adjustment_direction"] = np.where(

        results["covariance_adjustment_pp"] > 0,

        "Positive",

        np.where(
            results["covariance_adjustment_pp"] < 0,
            "Negative",
            "Neutral",
        ),

    )

    return results


# ============================================================
# PRINT RESULTS
# ============================================================

def print_results(results):

    display_columns = [

        "threshold_atr",
        "horizon",
        "approach",

        "entry_contribution_pp",

        "conditional_reversal_contribution_pp",

        "covariance_adjustment_pp",

        "original_joint_difference_pp",

        "reconstructed_joint_difference_pp",

    ]

    print("\n")
    print("=" * 145)

    print(
        "V20.14 ENTRY-VERSUS-REVERSAL CONTRIBUTION DECOMPOSITION"
    )

    print("=" * 145)

    print(

        results[display_columns]

        .round(4)

        .to_string(index=False)

    )

    print("\n")
    print("=" * 85)

    print("CONTRIBUTION SUMMARY")

    print("=" * 85)

    for column, label in [

        (
            "entry_contribution_pp",
            "Entry contribution",
        ),

        (
            "conditional_reversal_contribution_pp",
            "Conditional reversal contribution",
        ),

        (
            "covariance_adjustment_pp",
            "Covariance adjustment",
        ),

    ]:

        values = results[column]

        print(
            f"\n{label}:"
        )

        print(
            "Positive:",
            int((values > 0).sum()),
        )

        print(
            "Negative:",
            int((values < 0).sum()),
        )

        print(
            "Mean:",
            f"{values.mean():+.4f} pp",
        )

        print(
            "Median:",
            f"{values.median():+.4f} pp",
        )

    print("\n")
    print("=" * 85)

    print("JOINT OUTCOME SUMMARY")

    print("=" * 85)

    joint = results[
        "original_joint_difference_pp"
    ]

    print(
        "Positive joint differences:",
        int((joint > 0).sum()),
        "of",
        len(joint),
    )

    print(
        "Negative joint differences:",
        int((joint < 0).sum()),
        "of",
        len(joint),
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 90)

    print(
        "ATLAS V20.14 - ENTRY-VERSUS-REVERSAL CONTRIBUTION DECOMPOSITION"
    )

    print("=" * 90)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # LOAD
    # --------------------------------------------------------

    dataframe = load_input()

    # --------------------------------------------------------
    # VALIDATE
    # --------------------------------------------------------

    validate_input(dataframe)

    # --------------------------------------------------------
    # DECOMPOSE
    # --------------------------------------------------------

    print("\nCalculating symmetric contributions...")

    results = calculate_contributions(
        dataframe
    )

    # --------------------------------------------------------
    # VERIFY
    # --------------------------------------------------------

    verify_contributions(
        results
    )

    # --------------------------------------------------------
    # CLASSIFY
    # --------------------------------------------------------

    results = classify_contributions(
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

    print_results(
        results
    )

    print("\nOutput saved:")
    print(OUTPUT_FILE)

    print("\n" + "=" * 85)

    print(
        "V20.14 ENTRY-VERSUS-REVERSAL DECOMPOSITION COMPLETED."
    )

    print("=" * 85)


if __name__ == "__main__":
    main()