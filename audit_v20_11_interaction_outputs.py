from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

V20_DIR = Path("data/processed/v19/v20_11")

INTERACTION_DIR = V20_DIR / "interactions"

OUTPUT_FILE = (
    V20_DIR
    / "v20_11_output_integrity_audit.csv"
)

THRESHOLDS = {
    0.15: {
        "actual": (
            INTERACTION_DIR
            / "threshold_015"
            / "actual_interactions_015.csv"
        ),
        "random": (
            INTERACTION_DIR
            / "threshold_015"
            / "random_interactions_015.csv"
        ),
        "comparison": (
            INTERACTION_DIR
            / "threshold_015"
            / "comparison_summary_015.csv"
        ),
        "expected_actual_groups": 465,
    },

    0.25: {
        "actual": (
            INTERACTION_DIR
            / "threshold_025"
            / "actual_interactions_025.csv"
        ),
        "random": (
            INTERACTION_DIR
            / "threshold_025"
            / "random_interactions_025.csv"
        ),
        "comparison": (
            INTERACTION_DIR
            / "threshold_025"
            / "comparison_summary_025.csv"
        ),
        "expected_actual_groups": 498,
    },

    0.35: {
        "actual": (
            INTERACTION_DIR
            / "threshold_035"
            / "actual_interactions_035.csv"
        ),
        "random": (
            INTERACTION_DIR
            / "threshold_035"
            / "random_interactions_035.csv"
        ),
        "comparison": (
            INTERACTION_DIR
            / "threshold_035"
            / "comparison_summary_035.csv"
        ),
        "expected_actual_groups": 507,
    },
}

EXPECTED_REPEATS = 999

GROUP_COLUMNS = [
    "horizon",
    "approach",
    "time_block",
    "volatility_bin",
]

COUNT_COLUMNS = [
    "observations",
    "entered_count",
    "entry_delay_count",
    "fully_traversed_count",
    "closed_beyond_far_count",
    "reversed_025_atr_count",
]

NUMERIC_COLUMNS = [
    "entry_delay_sum",
    "max_reversal_atr_sum",
    "max_penetration_atr_sum",
]

OUTCOME_COLUMNS = [
    "entered_count",
    "fully_traversed_count",
    "closed_beyond_far_count",
    "reversed_025_atr_count",
]


# ============================================================
# ASSERTION HELPER
# ============================================================

def check(condition, message):

    if not condition:
        raise AssertionError(message)


# ============================================================
# LOAD OUTPUT FILES
# ============================================================

def load_outputs(config):

    for path in [
        config["actual"],
        config["random"],
        config["comparison"],
    ]:

        if not path.exists():
            raise FileNotFoundError(path)

    print("\nLoading actual output...")
    actual = pd.read_csv(config["actual"])

    print("Loading randomized output...")
    random = pd.read_csv(config["random"])

    print("Loading comparison summary...")
    comparison = pd.read_csv(config["comparison"])

    return actual, random, comparison


# ============================================================
# REQUIRED COLUMN VALIDATION
# ============================================================

def validate_columns(actual, random, comparison):

    required_aggregate = (
        GROUP_COLUMNS
        + COUNT_COLUMNS
        + NUMERIC_COLUMNS
        + ["source"]
    )

    required_random = [
        "repeat",
        *required_aggregate,
    ]

    required_comparison = [
        "threshold_atr",
        "horizon",
        "approach",
        "actual_observations",
    ]

    for metric in [
        "entry_rate",
        "full_traversal_rate",
        "closed_beyond_far_rate",
        "reversal_rate",
    ]:

        required_comparison.extend([
            f"actual_{metric}",
            f"random_mean_{metric}",
            f"actual_minus_random_mean_{metric}",
        ])

    missing_actual = [
        col for col in required_aggregate
        if col not in actual.columns
    ]

    missing_random = [
        col for col in required_random
        if col not in random.columns
    ]

    missing_comparison = [
        col for col in required_comparison
        if col not in comparison.columns
    ]

    check(
        not missing_actual,
        f"Actual output missing columns: {missing_actual}",
    )

    check(
        not missing_random,
        f"Random output missing columns: {missing_random}",
    )

    check(
        not missing_comparison,
        f"Comparison output missing columns: {missing_comparison}",
    )


# ============================================================
# DUPLICATE GROUP VALIDATION
# ============================================================

def validate_group_uniqueness(actual, random):

    check(
        not actual.duplicated(GROUP_COLUMNS).any(),
        "Duplicate actual aggregation groups detected.",
    )

    random_keys = [
        "repeat",
        *GROUP_COLUMNS,
    ]

    check(
        not random.duplicated(random_keys).any(),
        "Duplicate randomized aggregation groups detected.",
    )


# ============================================================
# NUMERIC AND OUTCOME VALIDATION
# ============================================================

def validate_counts(data, label):

    # --------------------------------------------------------
    # COUNT COLUMNS MUST BE NONNEGATIVE
    # --------------------------------------------------------

    for column in COUNT_COLUMNS:

        values = pd.to_numeric(
            data[column],
            errors="coerce",
        )

        check(
            values.notna().all(),
            f"{label}: missing or invalid values in {column}.",
        )

        check(
            np.isfinite(values).all(),
            f"{label}: infinite values in {column}.",
        )

        check(
            (values >= 0).all(),
            f"{label}: negative values in {column}.",
        )

        check(
            np.equal(values, np.floor(values)).all(),
            f"{label}: non-integer count values in {column}.",
        )

    # --------------------------------------------------------
    # OBSERVATION DENOMINATORS
    # --------------------------------------------------------

    check(
        (data["observations"] > 0).all(),
        f"{label}: zero or negative observation groups.",
    )

    # --------------------------------------------------------
    # SIGNED METRICS
    # --------------------------------------------------------

    for column in NUMERIC_COLUMNS:

        values = pd.to_numeric(
            data[column],
            errors="coerce",
        )

        check(
            values.notna().all(),
            f"{label}: missing or invalid values in {column}.",
        )

        check(
            np.isfinite(values).all(),
            f"{label}: infinite values in {column}.",
        )

    # IMPORTANT:
    # max_reversal_atr_sum and max_penetration_atr_sum
    # are signed measurements.
    #
    # Negative values are legitimate when price enters
    # the region but does not reach the corresponding
    # reference boundary.
    #
    # Therefore, we do NOT require these two sums
    # to be nonnegative.

    check(
        (data["entry_delay_sum"] >= 0).all(),
        f"{label}: negative entry delay sum.",
    )

    # --------------------------------------------------------
    # OUTCOME COUNTS CANNOT EXCEED OBSERVATIONS
    # --------------------------------------------------------

    for column in OUTCOME_COLUMNS:

        check(
            (
                data[column]
                <= data["observations"]
            ).all(),
            f"{label}: {column} exceeds observations.",
        )

    # --------------------------------------------------------
    # POST-ENTRY OUTCOMES CANNOT EXCEED ENTRY COUNT
    # --------------------------------------------------------

    for column in [
        "fully_traversed_count",
        "closed_beyond_far_count",
        "reversed_025_atr_count",
    ]:

        check(
            (
                data[column]
                <= data["entered_count"]
            ).all(),
            f"{label}: {column} exceeds entry count.",
        )

    # --------------------------------------------------------
    # ENTRY DELAY COUNT MUST MATCH ENTRY COUNT
    # --------------------------------------------------------

    check(
        (
            data["entry_delay_count"]
            == data["entered_count"]
        ).all(),
        f"{label}: entry-delay count differs from entry count.",
    )

    # --------------------------------------------------------
    # ENTRY DELAY SUM BOUNDS
    # --------------------------------------------------------

    for horizon in [3, 6, 12]:

        subset = data[
            data["horizon"] == horizon
        ]

        check(
            (
                subset["entry_delay_sum"]
                >= subset["entry_delay_count"]
            ).all(),
            f"{label}: entry delay sum below minimum possible value.",
        )

        check(
            (
                subset["entry_delay_sum"]
                <= (
                    subset["entry_delay_count"]
                    * horizon
                )
            ).all(),
            f"{label}: entry delay sum exceeds horizon bounds.",
        )


# ============================================================
# ACTUAL DENOMINATORS
# ============================================================

def actual_denominators(actual):

    return (
        actual.groupby(
            ["horizon", "approach"],
            observed=True,
        )["observations"]
        .sum()
        .sort_index()
    )


# ============================================================
# RANDOMIZED DENOMINATORS
# ============================================================

def random_denominators(random):

    return (
        random.groupby(
            ["repeat", "horizon", "approach"],
            observed=True,
        )["observations"]
        .sum()
        .sort_index()
    )


# ============================================================
# GROUP STRUCTURE VALIDATION
# ============================================================

def validate_group_structure(actual, random):

    actual_groups = set(
        map(
            tuple,
            actual[GROUP_COLUMNS].itertuples(
                index=False,
                name=None,
            ),
        )
    )

    random_groups = set(
        map(
            tuple,
            random[GROUP_COLUMNS].itertuples(
                index=False,
                name=None,
            ),
        )
    )

    check(
        actual_groups == random_groups,
        "Randomized group structure differs from actual group structure.",
    )

    repeat_counts = (
        random.groupby("repeat")
        .size()
    )

    check(
        len(repeat_counts) == EXPECTED_REPEATS,
        f"Expected {EXPECTED_REPEATS} repeats, found {len(repeat_counts)}.",
    )

    check(
        set(repeat_counts.index)
        == set(range(1, EXPECTED_REPEATS + 1)),
        "Random repeat numbering is incomplete or incorrect.",
    )

    expected_groups = len(actual_groups)

    check(
        (repeat_counts == expected_groups).all(),
        "One or more repeats have an incorrect group count.",
    )

    return actual_groups, repeat_counts


# ============================================================
# DENOMINATOR IDENTITY VALIDATION
# ============================================================

def validate_denominators(actual, random):

    print("\nChecking observation denominators...")

    actual_totals = actual_denominators(actual)

    random_totals = random_denominators(random)

    actual_keys = set(actual_totals.index)

    for repeat in range(1, EXPECTED_REPEATS + 1):

        repeat_data = random_totals.loc[repeat]

        repeat_keys = set(repeat_data.index)

        check(
            repeat_keys == actual_keys,
            f"Repeat {repeat}: horizon/approach groups differ from actual.",
        )

        aligned = repeat_data.reindex(
            actual_totals.index
        )

        check(
            np.array_equal(
                aligned.to_numpy(),
                actual_totals.to_numpy(),
            ),
            f"Repeat {repeat}: observation denominators differ from actual.",
        )

    print(
        "Actual horizon/approach groups:",
        len(actual_totals),
    )

    print(
        "Random repeats checked:",
        EXPECTED_REPEATS,
    )

    print(
        "Denominator identity across all repeats: PASSED"
    )

    return actual_totals


# ============================================================
# EVALUATED TOTAL VALIDATION
# ============================================================

def validate_evaluated_totals(
    actual,
    random,
    actual_totals,
):

    actual_total = int(
        actual["observations"].sum()
    )

    random_totals = (
        random.groupby("repeat")["observations"]
        .sum()
    )

    check(
        (random_totals == actual_total).all(),
        "Randomized evaluated totals differ from actual totals.",
    )

    check(
        int(actual_totals.sum()) == actual_total,
        "Actual denominator reconciliation failed.",
    )

    print("\nEvaluated observation totals:")
    print("Actual:", f"{actual_total:,}")
    print("Expected per random repeat:", f"{actual_total:,}")

    print(
        "All randomized evaluated totals: PASSED"
    )


# ============================================================
# COMPARISON SUMMARY RECONCILIATION
# ============================================================

def recompute_comparison(
    actual,
    random,
    comparison,
    threshold,
):

    print("\nChecking comparison summary...")

    metrics = {
        "entry_rate": "entered_count",
        "full_traversal_rate": "fully_traversed_count",
        "closed_beyond_far_rate": "closed_beyond_far_count",
        "reversal_rate": "reversed_025_atr_count",
    }

    actual_summary = (
        actual.groupby(
            ["horizon", "approach"],
            observed=True,
        )
        .sum(numeric_only=True)
        .reset_index()
    )

    random_summary = (
        random.groupby(
            ["repeat", "horizon", "approach"],
            observed=True,
        )
        .sum(numeric_only=True)
        .reset_index()
    )

    for metric, numerator in metrics.items():

        actual_summary[f"actual_{metric}"] = (
            actual_summary[numerator]
            / actual_summary["observations"]
            * 100
        )

        random_summary[f"random_{metric}"] = (
            random_summary[numerator]
            / random_summary["observations"]
            * 100
        )

    for _, actual_row in actual_summary.iterrows():

        horizon = actual_row["horizon"]
        approach = actual_row["approach"]

        matching = random_summary[
            (random_summary["horizon"] == horizon)
            & (random_summary["approach"] == approach)
        ]

        check(
            len(matching) == EXPECTED_REPEATS,
            (
                f"Incorrect random repeat count for "
                f"{horizon}, {approach}."
            ),
        )

        saved = comparison[
            (comparison["horizon"] == horizon)
            & (comparison["approach"] == approach)
        ]

        check(
            len(saved) == 1,
            (
                f"Incorrect comparison rows for "
                f"{horizon}, {approach}."
            ),
        )

        saved = saved.iloc[0]

        check(
            np.isclose(
                saved["threshold_atr"],
                threshold,
                atol=1e-12,
            ),
            "Comparison threshold mismatch.",
        )

        check(
            int(saved["actual_observations"])
            == int(actual_row["observations"]),
            "Comparison actual observation count mismatch.",
        )

        for metric in metrics:

            actual_rate = actual_row[
                f"actual_{metric}"
            ]

            random_mean = matching[
                f"random_{metric}"
            ].mean()

            difference = (
                actual_rate - random_mean
            )

            checks = [
                (
                    f"actual_{metric}",
                    actual_rate,
                ),
                (
                    f"random_mean_{metric}",
                    random_mean,
                ),
                (
                    f"actual_minus_random_mean_{metric}",
                    difference,
                ),
            ]

            for column, expected in checks:

                observed = saved[column]

                check(
                    np.isclose(
                        observed,
                        expected,
                        rtol=1e-9,
                        atol=1e-8,
                    ),
                    (
                        f"Comparison mismatch: {column}, "
                        f"{horizon}, {approach}. "
                        f"Saved={observed}, expected={expected}"
                    ),
                )

    print("Actual rates: PASSED")
    print("Randomized mean rates: PASSED")
    print("Actual-minus-random differences: PASSED")


# ============================================================
# AUDIT ONE THRESHOLD
# ============================================================

def audit_threshold(threshold, config):

    print("\n")
    print("#" * 85)
    print(f"AUDITING THRESHOLD: {threshold:.2f} ATR")
    print("#" * 85)

    actual, random, comparison = load_outputs(config)

    validate_columns(
        actual,
        random,
        comparison,
    )

    validate_group_uniqueness(
        actual,
        random,
    )

    validate_counts(
        actual,
        "Actual",
    )

    validate_counts(
        random,
        "Randomized",
    )

    actual_rows = len(actual)
    random_rows = len(random)

    expected_actual_groups = config[
        "expected_actual_groups"
    ]

    check(
        actual_rows == expected_actual_groups,
        (
            f"Expected {expected_actual_groups} actual groups, "
            f"found {actual_rows}."
        ),
    )

    expected_random_groups = (
        expected_actual_groups
        * EXPECTED_REPEATS
    )

    check(
        random_rows == expected_random_groups,
        (
            f"Expected {expected_random_groups} randomized groups, "
            f"found {random_rows}."
        ),
    )

    print("\nGroup counts:")
    print("Actual groups:", f"{actual_rows:,}")
    print("Randomized groups:", f"{random_rows:,}")
    print("Expected randomized groups:", f"{expected_random_groups:,}")

    actual_groups, repeat_counts = validate_group_structure(
        actual,
        random,
    )

    print("Group structure: PASSED")
    print("Groups per repeat:", len(actual_groups))
    print("Repeat count:", len(repeat_counts))

    actual_totals = validate_denominators(
        actual,
        random,
    )

    validate_evaluated_totals(
        actual,
        random,
        actual_totals,
    )

    recompute_comparison(
        actual,
        random,
        comparison,
        threshold,
    )

    print("\nTHRESHOLD AUDIT: PASSED")

    return {
        "threshold_atr": threshold,
        "actual_groups": actual_rows,
        "random_groups": random_rows,
        "expected_random_groups": expected_random_groups,
        "random_repeats": len(repeat_counts),
        "actual_evaluated_rows": int(
            actual["observations"].sum()
        ),
        "random_evaluated_rows_per_repeat": int(
            actual["observations"].sum()
        ),
        "horizon_approach_groups": len(actual_totals),
        "denominator_identity": "PASS",
        "group_structure": "PASS",
        "outcome_counts": "PASS",
        "comparison_reconciliation": "PASS",
        "overall_status": "PASS",
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 85)
    print("ATLAS V20.11 - OUTPUT INTEGRITY AUDIT")
    print("=" * 85)

    audit_results = []

    for threshold, config in THRESHOLDS.items():

        result = audit_threshold(
            threshold,
            config,
        )

        audit_results.append(result)

    report = pd.DataFrame(
        audit_results
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\n")
    print("=" * 85)
    print("V20.11 OUTPUT INTEGRITY AUDIT REPORT")
    print("=" * 85)

    display_columns = [
        "threshold_atr",
        "actual_groups",
        "random_groups",
        "random_repeats",
        "actual_evaluated_rows",
        "denominator_identity",
        "group_structure",
        "outcome_counts",
        "comparison_reconciliation",
        "overall_status",
    ]

    print(
        report[display_columns]
        .to_string(index=False)
    )

    print("\nAudit report saved:")
    print(OUTPUT_FILE)

    print("\nALL V20.11 OUTPUT INTEGRITY CHECKS PASSED.")


if __name__ == "__main__":
    main()