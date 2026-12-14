from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data/processed/v19")

V20_11_DIR = BASE_DIR / "v20_11"
V20_12_DIR = BASE_DIR / "v20_12"
V20_13_DIR = BASE_DIR / "v20_13"

INTERACTION_DIR = V20_11_DIR / "interactions"

V20_12_FILE = (
    V20_12_DIR
    / "joint_entry_reversal"
    / "v20_12_joint_entry_reversal_inference.csv"
)

OUTPUT_DIR = V20_13_DIR / "joint_outcome_decomposition"

OUTPUT_FILE = (
    OUTPUT_DIR
    / "v20_13_joint_outcome_decomposition_audit.csv"
)

EXPECTED_REPEATS = 999

THRESHOLDS = [
    0.15,
    0.25,
    0.35,
]

HORIZONS = [
    3,
    6,
    12,
]

APPROACHES = [
    "From Above",
    "From Below",
]

EXPECTED_ACTUAL_GROUPS = {
    0.15: 465,
    0.25: 498,
    0.35: 507,
}

EXPECTED_COMPARISONS = (
    len(THRESHOLDS)
    * len(HORIZONS)
    * len(APPROACHES)
)

GROUP_COLUMNS = [
    "horizon",
    "approach",
    "time_block",
    "volatility_bin",
]

COUNT_COLUMNS = [
    "observations",
    "entered_count",
    "reversed_025_atr_count",
]

RATE_TOLERANCE = 1e-10


# ============================================================
# ASSERTION HELPER
# ============================================================

def check(condition, message):

    if not condition:
        raise AssertionError(message)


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

    for threshold in THRESHOLDS:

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
        *COUNT_COLUMNS,
    ]

    required_random = [
        "threshold_atr",
        "repeat",
        *GROUP_COLUMNS,
        *COUNT_COLUMNS,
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
        f"Actual input missing columns: {missing_actual}",
    )

    check(
        not missing_random,
        f"Randomized input missing columns: {missing_random}",
    )

    actual_keys = [
        "threshold_atr",
        *GROUP_COLUMNS,
    ]

    random_keys = [
        "threshold_atr",
        "repeat",
        *GROUP_COLUMNS,
    ]

    check(
        not actual.duplicated(actual_keys).any(),
        "Duplicate actual groups detected.",
    )

    check(
        not randomized.duplicated(random_keys).any(),
        "Duplicate randomized groups detected.",
    )

    for threshold in THRESHOLDS:

        actual_subset = actual[
            actual["threshold_atr"] == threshold
        ]

        random_subset = randomized[
            randomized["threshold_atr"] == threshold
        ]

        expected_actual = EXPECTED_ACTUAL_GROUPS[
            threshold
        ]

        expected_random = (
            expected_actual
            * EXPECTED_REPEATS
        )

        check(
            len(actual_subset) == expected_actual,
            (
                f"Incorrect actual group count for "
                f"{threshold} ATR."
            ),
        )

        check(
            len(random_subset) == expected_random,
            (
                f"Incorrect randomized group count for "
                f"{threshold} ATR."
            ),
        )

        check(
            set(random_subset["repeat"].unique())
            == set(range(1, EXPECTED_REPEATS + 1)),
            (
                f"Incomplete repeat numbering for "
                f"{threshold} ATR."
            ),
        )

    for name, dataframe in [
        ("Actual", actual),
        ("Randomized", randomized),
    ]:

        for column in COUNT_COLUMNS:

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
                f"{name}: non-integer values in {column}.",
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
            f"{name}: reversal count exceeds entered count.",
        )

    print("\nINPUT STRUCTURE VALIDATION")
    print("=" * 75)

    print("Required columns: PASSED")
    print("Actual group uniqueness: PASSED")
    print("Randomized group uniqueness: PASSED")
    print("Actual group counts: PASSED")
    print("Randomized group counts: PASSED")
    print("Random repeat numbering: PASSED")
    print("Count validity: PASSED")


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
        )[COUNT_COLUMNS]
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
        )[COUNT_COLUMNS]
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
            f"Expected {expected_rows} randomized "
            f"comparisons, found {len(result)}."
        ),
    )

    return result


# ============================================================
# CALCULATE THREE OUTCOME RATES
# ============================================================

def calculate_rates(dataframe):

    result = dataframe.copy()

    observations = result["observations"].to_numpy(
        dtype=float
    )

    entered = result["entered_count"].to_numpy(
        dtype=float
    )

    reversed_count = (
        result["reversed_025_atr_count"].to_numpy(
            dtype=float
        )
    )

    # --------------------------------------------------------
    # ENTRY RATE
    # --------------------------------------------------------

    result["entry_rate_pct"] = (
        entered / observations * 100
    )

    # --------------------------------------------------------
    # CONDITIONAL REVERSAL RATE
    # --------------------------------------------------------

    conditional_rate = np.full(
        len(result),
        np.nan,
        dtype=float,
    )

    entered_mask = entered > 0

    conditional_rate[entered_mask] = (
        reversed_count[entered_mask]
        / entered[entered_mask]
        * 100
    )

    result["conditional_reversal_rate_pct"] = (
        conditional_rate
    )

    # --------------------------------------------------------
    # JOINT REVERSAL RATE
    # --------------------------------------------------------

    result["joint_reversal_rate_pct"] = (
        reversed_count / observations * 100
    )

    # --------------------------------------------------------
    # RECONSTRUCT JOINT RATE
    # --------------------------------------------------------

    reconstructed = np.zeros(
        len(result),
        dtype=float,
    )

    reconstructed[entered_mask] = (
        result.loc[
            entered_mask,
            "entry_rate_pct",
        ].to_numpy()
        *
        result.loc[
            entered_mask,
            "conditional_reversal_rate_pct",
        ].to_numpy()
        / 100
    )

    result["reconstructed_joint_rate_pct"] = (
        reconstructed
    )

    result["decomposition_error_pp"] = (
        result["joint_reversal_rate_pct"]
        - result["reconstructed_joint_rate_pct"]
    )

    return result


# ============================================================
# VERIFY DECOMPOSITION IDENTITY
# ============================================================

def verify_decomposition(dataframe, label):

    errors = dataframe[
        "decomposition_error_pp"
    ].to_numpy(dtype=float)

    check(
        np.isfinite(errors).all(),
        f"{label}: non-finite decomposition error.",
    )

    maximum_error = float(
        np.max(np.abs(errors))
    )

    check(
        maximum_error <= RATE_TOLERANCE,
        (
            f"{label}: decomposition identity failed. "
            f"Maximum error: {maximum_error}"
        ),
    )

    print(
        f"{label} decomposition identity: PASSED "
        f"(maximum error: {maximum_error:.12g} pp)"
    )

    return maximum_error


# ============================================================
# LOAD V20.12 REFERENCE OUTPUT
# ============================================================

def load_v20_12_reference():

    if not V20_12_FILE.exists():
        raise FileNotFoundError(V20_12_FILE)

    reference = pd.read_csv(
        V20_12_FILE
    )

    required = [
        "threshold_atr",
        "horizon",
        "approach",
        "actual_joint_reversal_rate",
        "random_mean_joint_rate",
    ]

    missing = [
        column
        for column in required
        if column not in reference.columns
    ]

    check(
        not missing,
        f"V20.12 reference missing columns: {missing}",
    )

    check(
        len(reference) == EXPECTED_COMPARISONS,
        "V20.12 reference does not contain 18 comparisons.",
    )

    keys = [
        "threshold_atr",
        "horizon",
        "approach",
    ]

    check(
        not reference.duplicated(keys).any(),
        "Duplicate comparisons in V20.12 reference.",
    )

    return reference


# ============================================================
# RECONCILE V20.12 JOINT RATES
# ============================================================

def reconcile_v20_12(
    actual_rates,
    random_rates,
    reference,
):

    actual_check = actual_rates[
        [
            "threshold_atr",
            "horizon",
            "approach",
            "joint_reversal_rate_pct",
        ]
    ].merge(
        reference[
            [
                "threshold_atr",
                "horizon",
                "approach",
                "actual_joint_reversal_rate",
            ]
        ],
        on=[
            "threshold_atr",
            "horizon",
            "approach",
        ],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    check(
        (actual_check["_merge"] == "both").all(),
        "Actual V20.12 comparison reconciliation failed.",
    )

    actual_error = np.abs(
        actual_check["joint_reversal_rate_pct"]
        - actual_check["actual_joint_reversal_rate"]
    )

    check(
        (actual_error <= 1e-4).all(),
        (
            "Actual joint rates do not reconcile "
            "with V20.12 output."
        ),
    )

    random_mean = (
        random_rates.groupby(
            [
                "threshold_atr",
                "horizon",
                "approach",
            ],
            observed=True,
        )["joint_reversal_rate_pct"]
        .mean()
        .reset_index(name="recomputed_random_mean")
    )

    random_check = random_mean.merge(
        reference[
            [
                "threshold_atr",
                "horizon",
                "approach",
                "random_mean_joint_rate",
            ]
        ],
        on=[
            "threshold_atr",
            "horizon",
            "approach",
        ],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    check(
        (random_check["_merge"] == "both").all(),
        "Randomized V20.12 comparison reconciliation failed.",
    )

    random_error = np.abs(
        random_check["recomputed_random_mean"]
        - random_check["random_mean_joint_rate"]
    )

    check(
        (random_error <= 1e-4).all(),
        (
            "Randomized joint rates do not reconcile "
            "with V20.12 output."
        ),
    )

    print("\nV20.12 RECONCILIATION")
    print("=" * 75)

    print("Actual joint rates: PASSED")
    print("Randomized mean joint rates: PASSED")

    return (
        float(actual_error.max()),
        float(random_error.max()),
    )


# ============================================================
# BUILD FINAL DECOMPOSITION SUMMARY
# ============================================================

def build_summary(
    actual_rates,
    random_rates,
):

    results = []

    for _, actual_row in actual_rates.iterrows():

        threshold = actual_row["threshold_atr"]

        horizon = actual_row["horizon"]

        approach = actual_row["approach"]

        matching = random_rates[
            (random_rates["threshold_atr"] == threshold)
            & (random_rates["horizon"] == horizon)
            & (random_rates["approach"] == approach)
        ]

        check(
            len(matching) == EXPECTED_REPEATS,
            (
                "Incorrect repeat count for "
                f"{threshold}, {horizon}, {approach}."
            ),
        )

        # ----------------------------------------------------
        # ACTUAL RATES
        # ----------------------------------------------------

        actual_entry = float(
            actual_row["entry_rate_pct"]
        )

        actual_conditional = float(
            actual_row["conditional_reversal_rate_pct"]
        )

        actual_joint = float(
            actual_row["joint_reversal_rate_pct"]
        )

        # ----------------------------------------------------
        # RANDOMIZED RATES
        # ----------------------------------------------------

        random_entry = matching[
            "entry_rate_pct"
        ].to_numpy(dtype=float)

        random_conditional = matching[
            "conditional_reversal_rate_pct"
        ].to_numpy(dtype=float)

        random_joint = matching[
            "joint_reversal_rate_pct"
        ].to_numpy(dtype=float)

        check(
            np.isfinite(random_entry).all(),
            "Non-finite randomized entry rate.",
        )

        check(
            np.isfinite(random_joint).all(),
            "Non-finite randomized joint rate.",
        )

        # Conditional rates may be undefined when a repeat
        # contains zero entered observations.
        valid_conditional = np.isfinite(
            random_conditional
        )

        # ----------------------------------------------------
        # RANDOMIZED MEANS
        # ----------------------------------------------------

        random_entry_mean = float(
            np.mean(random_entry)
        )

        random_conditional_mean = (
            float(
                np.mean(
                    random_conditional[
                        valid_conditional
                    ]
                )
            )
            if valid_conditional.any()
            else np.nan
        )

        random_joint_mean = float(
            np.mean(random_joint)
        )

        # ----------------------------------------------------
        # PRODUCT OF RANDOMIZED MEANS
        #
        # This is NOT generally equal to the mean joint rate.
        # ----------------------------------------------------

        product_of_random_means = (
            random_entry_mean
            * random_conditional_mean
            / 100
            if np.isfinite(random_conditional_mean)
            else np.nan
        )

        random_covariance_effect = (
            random_joint_mean
            - product_of_random_means
            if np.isfinite(product_of_random_means)
            else np.nan
        )

        # ----------------------------------------------------
        # DIFFERENCES
        # ----------------------------------------------------

        entry_difference = (
            actual_entry - random_entry_mean
        )

        conditional_difference = (
            actual_conditional
            - random_conditional_mean
        )

        joint_difference = (
            actual_joint - random_joint_mean
        )

        # ----------------------------------------------------
        # ACTUAL RECONSTRUCTION
        # ----------------------------------------------------

        reconstructed_actual_joint = (
            actual_entry
            * actual_conditional
            / 100
        )

        results.append({

            "threshold_atr": threshold,

            "horizon": horizon,

            "approach": approach,

            "actual_observations": int(
                actual_row["observations"]
            ),

            "actual_entered_count": int(
                actual_row["entered_count"]
            ),

            "actual_reversed_count": int(
                actual_row["reversed_025_atr_count"]
            ),

            "actual_entry_rate_pct": actual_entry,

            "actual_conditional_reversal_rate_pct": (
                actual_conditional
            ),

            "actual_joint_reversal_rate_pct": (
                actual_joint
            ),

            "actual_reconstructed_joint_rate_pct": (
                reconstructed_actual_joint
            ),

            "actual_decomposition_error_pp": (
                actual_joint
                - reconstructed_actual_joint
            ),

            "random_repeats": len(matching),

            "random_mean_entry_rate_pct": (
                random_entry_mean
            ),

            "random_mean_conditional_reversal_rate_pct": (
                random_conditional_mean
            ),

            "random_mean_joint_reversal_rate_pct": (
                random_joint_mean
            ),

            "random_product_of_mean_rates_pct": (
                product_of_random_means
            ),

            "random_covariance_effect_pp": (
                random_covariance_effect
            ),

            "actual_minus_random_entry_pp": (
                entry_difference
            ),

            "actual_minus_random_conditional_reversal_pp": (
                conditional_difference
            ),

            "actual_minus_random_joint_reversal_pp": (
                joint_difference
            ),

            "valid_random_conditional_repeats": int(
                valid_conditional.sum()
            ),

        })

    results = pd.DataFrame(results)

    check(
        len(results) == EXPECTED_COMPARISONS,
        "Final decomposition summary does not contain 18 rows.",
    )

    return results


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_summary(results):

    display_columns = [
        "threshold_atr",
        "horizon",
        "approach",
        "actual_entry_rate_pct",
        "random_mean_entry_rate_pct",
        "actual_conditional_reversal_rate_pct",
        "random_mean_conditional_reversal_rate_pct",
        "actual_joint_reversal_rate_pct",
        "random_mean_joint_reversal_rate_pct",
        "actual_minus_random_joint_reversal_pp",
    ]

    print("\n")
    print("=" * 150)
    print("V20.13 JOINT OUTCOME DECOMPOSITION")
    print("=" * 150)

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
        "Positive entry differences:",
        int(
            (
                results["actual_minus_random_entry_pp"] > 0
            ).sum()
        ),
        "of",
        len(results),
    )

    print(
        "Positive conditional reversal differences:",
        int(
            (
                results[
                    "actual_minus_random_conditional_reversal_pp"
                ] > 0
            ).sum()
        ),
        "of",
        len(results),
    )

    print(
        "Positive joint reversal differences:",
        int(
            (
                results[
                    "actual_minus_random_joint_reversal_pp"
                ] > 0
            ).sum()
        ),
        "of",
        len(results),
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 90)
    print("ATLAS V20.13 - JOINT OUTCOME DECOMPOSITION AUDIT")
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
    # VALIDATE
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
    # CALCULATE RATES
    # --------------------------------------------------------

    print("\nCalculating actual rates...")

    actual_rates = calculate_rates(
        actual_summary
    )

    print("Calculating randomized rates...")

    random_rates = calculate_rates(
        random_summary
    )

    # --------------------------------------------------------
    # VERIFY DECOMPOSITION
    # --------------------------------------------------------

    print("\nDECOMPOSITION IDENTITY AUDIT")
    print("=" * 75)

    actual_max_error = verify_decomposition(
        actual_rates,
        "Actual",
    )

    random_max_error = verify_decomposition(
        random_rates,
        "Randomized",
    )

    # --------------------------------------------------------
    # RECONCILE V20.12
    # --------------------------------------------------------

    reference = load_v20_12_reference()

    (
        v20_12_actual_error,
        v20_12_random_error,
    ) = reconcile_v20_12(
        actual_rates,
        random_rates,
        reference,
    )

    # --------------------------------------------------------
    # BUILD SUMMARY
    # --------------------------------------------------------

    print("\nBuilding final decomposition summary...")

    results = build_summary(
        actual_rates,
        random_rates,
    )

    # --------------------------------------------------------
    # ADD AUDIT METADATA
    # --------------------------------------------------------

    results["actual_max_decomposition_error_pp"] = (
        actual_max_error
    )

    results["random_max_decomposition_error_pp"] = (
        random_max_error
    )

    results["v20_12_actual_reconciliation_error_pp"] = (
        v20_12_actual_error
    )

    results["v20_12_random_reconciliation_error_pp"] = (
        v20_12_random_error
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

    print_summary(results)

    print("\nOutput saved:")
    print(OUTPUT_FILE)

    print("\n" + "=" * 85)
    print("V20.13 JOINT OUTCOME DECOMPOSITION AUDIT COMPLETED.")
    print("=" * 85)


if __name__ == "__main__":
    main()