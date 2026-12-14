from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

V20_DIR = Path("data/processed/v19/v20_11")

INTERACTION_DIR = V20_DIR / "interactions"

OUTPUT_DIR = V20_DIR / "conditional_reversals"

SUMMARY_FILE = (
    OUTPUT_DIR
    / "v20_11_conditional_reversal_summary.csv"
)

REPEAT_FILE = (
    OUTPUT_DIR
    / "v20_11_conditional_reversal_by_repeat.csv"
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
    },
}

EXPECTED_REPEATS = 999

EXPECTED_HORIZONS = [3, 6, 12]

EXPECTED_APPROACHES = [
    "From Above",
    "From Below",
]


# ============================================================
# VALIDATION HELPER
# ============================================================

def check(condition, message):

    if not condition:
        raise AssertionError(message)


# ============================================================
# LOAD INPUT FILES
# ============================================================

def load_inputs(config):

    actual_file = config["actual"]
    random_file = config["random"]

    if not actual_file.exists():
        raise FileNotFoundError(actual_file)

    if not random_file.exists():
        raise FileNotFoundError(random_file)

    print("\nLoading actual interactions...")
    actual = pd.read_csv(actual_file)

    print("Loading randomized interactions...")
    random = pd.read_csv(random_file)

    return actual, random


# ============================================================
# VALIDATE INPUT STRUCTURE
# ============================================================

def validate_inputs(actual, random):

    required_actual = [
        "horizon",
        "approach",
        "observations",
        "entered_count",
        "reversed_025_atr_count",
    ]

    required_random = [
        "repeat",
        "horizon",
        "approach",
        "observations",
        "entered_count",
        "reversed_025_atr_count",
    ]

    missing_actual = [
        column for column in required_actual
        if column not in actual.columns
    ]

    missing_random = [
        column for column in required_random
        if column not in random.columns
    ]

    check(
        not missing_actual,
        f"Actual file missing columns: {missing_actual}",
    )

    check(
        not missing_random,
        f"Random file missing columns: {missing_random}",
    )

    check(
        not actual.duplicated(
            [
                "horizon",
                "approach",
                "time_block",
                "volatility_bin",
            ]
        ).any(),
        "Duplicate actual aggregation groups.",
    )

    check(
        not random.duplicated(
            [
                "repeat",
                "horizon",
                "approach",
                "time_block",
                "volatility_bin",
            ]
        ).any(),
        "Duplicate randomized aggregation groups.",
    )

    # --------------------------------------------------------
    # VALIDATE COUNT VALUES
    # --------------------------------------------------------

    for data, label in [
        (actual, "Actual"),
        (random, "Randomized"),
    ]:

        for column in [
            "observations",
            "entered_count",
            "reversed_025_atr_count",
        ]:

            values = data[column]

            check(
                values.notna().all(),
                f"{label}: missing values in {column}.",
            )

            check(
                np.isfinite(values).all(),
                f"{label}: non-finite values in {column}.",
            )

            check(
                (values >= 0).all(),
                f"{label}: negative values in {column}.",
            )

            check(
                np.equal(
                    values,
                    np.floor(values),
                ).all(),
                f"{label}: non-integer counts in {column}.",
            )

        check(
            (data["entered_count"] <= data["observations"]).all(),
            f"{label}: entries exceed observations.",
        )

        check(
            (
                data["reversed_025_atr_count"]
                <= data["entered_count"]
            ).all(),
            f"{label}: reversals exceed entries.",
        )

    # --------------------------------------------------------
    # VALIDATE HORIZONS AND APPROACHES
    # --------------------------------------------------------

    check(
        set(actual["horizon"].unique())
        == set(EXPECTED_HORIZONS),
        "Unexpected actual horizons.",
    )

    check(
        set(random["horizon"].unique())
        == set(EXPECTED_HORIZONS),
        "Unexpected randomized horizons.",
    )

    check(
        set(actual["approach"].unique())
        == set(EXPECTED_APPROACHES),
        "Unexpected actual approaches.",
    )

    check(
        set(random["approach"].unique())
        == set(EXPECTED_APPROACHES),
        "Unexpected randomized approaches.",
    )

    # --------------------------------------------------------
    # VALIDATE RANDOM REPEATS
    # --------------------------------------------------------

    repeats = set(
        random["repeat"].unique()
    )

    check(
        repeats == set(range(1, EXPECTED_REPEATS + 1)),
        "Randomized repeat numbering is incomplete.",
    )

    print("Input structure: PASSED")
    print("Outcome count validation: PASSED")
    print("Horizon validation: PASSED")
    print("Approach validation: PASSED")
    print("Repeat validation: PASSED")


# ============================================================
# AGGREGATE ACTUAL RESULTS
# ============================================================

def aggregate_actual(actual):

    grouped = (
        actual.groupby(
            ["horizon", "approach"],
            observed=True,
        )
        .agg(
            observations=("observations", "sum"),
            entered_count=("entered_count", "sum"),
            reversed_count=(
                "reversed_025_atr_count",
                "sum",
            ),
        )
        .reset_index()
    )

    grouped["conditional_reversal_rate"] = np.where(
        grouped["entered_count"] > 0,

        (
            grouped["reversed_count"]
            / grouped["entered_count"]
            * 100
        ),

        np.nan,
    )

    return grouped


# ============================================================
# AGGREGATE RANDOMIZED RESULTS
# ============================================================

def aggregate_random(random):

    grouped = (
        random.groupby(
            ["repeat", "horizon", "approach"],
            observed=True,
        )
        .agg(
            observations=("observations", "sum"),
            entered_count=("entered_count", "sum"),
            reversed_count=(
                "reversed_025_atr_count",
                "sum",
            ),
        )
        .reset_index()
    )

    grouped["conditional_reversal_rate"] = np.where(
        grouped["entered_count"] > 0,

        (
            grouped["reversed_count"]
            / grouped["entered_count"]
            * 100
        ),

        np.nan,
    )

    return grouped


# ============================================================
# VALIDATE DENOMINATOR IDENTITY
# ============================================================

def validate_denominators(actual_summary, random_summary):

    print("\nChecking actual/random denominators...")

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
                f"Incorrect repeat count for "
                f"{horizon}, {approach}."
            ),
        )

        check(
            (
                matching["observations"]
                == actual_row["observations"]
            ).all(),
            (
                f"Observation denominator mismatch for "
                f"{horizon}, {approach}."
            ),
        )

    print("Observation denominator identity: PASSED")


# ============================================================
# BUILD CONDITIONAL REVERSAL SUMMARY
# ============================================================

def build_summary(
    actual_summary,
    random_summary,
    threshold,
):

    output_rows = []

    for _, actual_row in actual_summary.iterrows():

        horizon = actual_row["horizon"]
        approach = actual_row["approach"]

        matching = random_summary[
            (random_summary["horizon"] == horizon)
            & (random_summary["approach"] == approach)
        ].copy()

        actual_rate = actual_row[
            "conditional_reversal_rate"
        ]

        random_rates = matching[
            "conditional_reversal_rate"
        ].dropna()

        check(
            len(random_rates) == EXPECTED_REPEATS,
            (
                f"Zero-entry randomized repeats detected for "
                f"{horizon}, {approach}. "
                f"Valid repeats: {len(random_rates)}."
            ),
        )

        random_mean = random_rates.mean()

        random_median = random_rates.median()

        random_std = random_rates.std(ddof=1)

        random_p05 = random_rates.quantile(0.05)

        random_p95 = random_rates.quantile(0.95)

        row = {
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
                actual_row["reversed_count"]
            ),

            "actual_conditional_reversal_rate": (
                actual_rate
            ),

            "random_valid_repeats": len(random_rates),

            "random_mean_entered_count": (
                matching["entered_count"].mean()
            ),

            "random_mean_reversed_count": (
                matching["reversed_count"].mean()
            ),

            "random_mean_conditional_reversal_rate": (
                random_mean
            ),

            "random_median_conditional_reversal_rate": (
                random_median
            ),

            "random_std_conditional_reversal_rate": (
                random_std
            ),

            "random_p05_conditional_reversal_rate": (
                random_p05
            ),

            "random_p95_conditional_reversal_rate": (
                random_p95
            ),

            "actual_minus_random_mean_pp": (
                actual_rate - random_mean
            ),
        }

        output_rows.append(row)

    return pd.DataFrame(output_rows)


# ============================================================
# PROCESS ONE THRESHOLD
# ============================================================

def process_threshold(threshold, config):

    print("\n")
    print("#" * 85)
    print(
        f"CONDITIONAL REVERSAL ANALYSIS: {threshold:.2f} ATR"
    )
    print("#" * 85)

    actual, random = load_inputs(config)

    validate_inputs(
        actual,
        random,
    )

    actual_summary = aggregate_actual(actual)

    random_summary = aggregate_random(random)

    validate_denominators(
        actual_summary,
        random_summary,
    )

    summary = build_summary(
        actual_summary,
        random_summary,
        threshold,
    )

    summary["threshold_atr"] = threshold

    print("\nConditional reversal results:")
    print("-" * 85)

    display_columns = [
        "horizon",
        "approach",
        "actual_entered_count",
        "actual_conditional_reversal_rate",
        "random_mean_conditional_reversal_rate",
        "actual_minus_random_mean_pp",
    ]

    print(
        summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    random_summary.insert(
        0,
        "threshold_atr",
        threshold,
    )

    return summary, random_summary


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 85)
    print("ATLAS V20.11 - CONDITIONAL REVERSAL ANALYSIS")
    print("=" * 85)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_summaries = []
    all_repeats = []

    for threshold, config in THRESHOLDS.items():

        summary, repeat_results = process_threshold(
            threshold,
            config,
        )

        all_summaries.append(summary)

        all_repeats.append(repeat_results)

    combined_summary = pd.concat(
        all_summaries,
        ignore_index=True,
    )

    combined_repeats = pd.concat(
        all_repeats,
        ignore_index=True,
    )

    combined_summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    combined_repeats.to_csv(
        REPEAT_FILE,
        index=False,
    )

    print("\n")
    print("=" * 85)
    print("V20.11 CONDITIONAL REVERSAL SUMMARY")
    print("=" * 85)

    display_columns = [
        "threshold_atr",
        "horizon",
        "approach",
        "actual_entered_count",
        "actual_conditional_reversal_rate",
        "random_mean_conditional_reversal_rate",
        "actual_minus_random_mean_pp",
    ]

    print(
        combined_summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nSummary saved:")
    print(SUMMARY_FILE)

    print("\nPer-repeat results saved:")
    print(REPEAT_FILE)

    print("\nV20.11 CONDITIONAL REVERSAL ANALYSIS COMPLETED.")


if __name__ == "__main__":
    main()