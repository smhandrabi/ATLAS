from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data/processed/v19")

V20_DIR = BASE_DIR / "v20_11"

OUTPUT_DIR = (
    BASE_DIR
    / "v20_15"
    / "entry_timing"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "v20_15_entry_timing_analysis.csv"
)

THRESHOLDS = [0.15, 0.25, 0.35]

HORIZONS = [3, 6, 12]

APPROACHES = [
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
# INPUT FILE PATHS
# ============================================================

def get_input_paths(threshold):

    threshold_code = int(threshold * 100)

    threshold_dir = (
        V20_DIR
        / "interactions"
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

def load_threshold_data(threshold):

    actual_file, random_file = get_input_paths(
        threshold
    )

    if not actual_file.exists():
        raise FileNotFoundError(actual_file)

    if not random_file.exists():
        raise FileNotFoundError(random_file)

    print(f"\nLoading threshold {threshold:.2f} ATR")

    actual = pd.read_csv(actual_file)

    controls = pd.read_csv(random_file)

    print("Actual groups:", len(actual))

    print("Randomized groups:", len(controls))

    return actual, controls


# ============================================================
# VALIDATE INPUT STRUCTURE
# ============================================================

def validate_input(actual, controls, threshold):

    required_actual = [
        "horizon",
        "approach",
        "time_block",
        "volatility_bin",
        "observations",
        "entered_count",
        "entry_delay_sum",
        "entry_delay_count",
    ]

    required_random = [
        "repeat",
        "horizon",
        "approach",
        "time_block",
        "volatility_bin",
        "observations",
        "entered_count",
        "entry_delay_sum",
        "entry_delay_count",
    ]

    missing_actual = [
        column
        for column in required_actual
        if column not in actual.columns
    ]

    missing_random = [
        column
        for column in required_random
        if column not in controls.columns
    ]

    check(
        not missing_actual,
        f"Actual file missing columns: {missing_actual}",
    )

    check(
        not missing_random,
        f"Random file missing columns: {missing_random}",
    )

    # --------------------------------------------------------
    # ACTUAL GROUP STRUCTURE
    # --------------------------------------------------------

    actual_keys = [
        "horizon",
        "approach",
        "time_block",
        "volatility_bin",
    ]

    check(
        not actual.duplicated(actual_keys).any(),
        "Duplicate actual aggregation groups detected.",
    )

    # --------------------------------------------------------
    # RANDOM GROUP STRUCTURE
    # --------------------------------------------------------

    random_keys = [
        "repeat",
        *actual_keys,
    ]

    check(
        not controls.duplicated(random_keys).any(),
        "Duplicate randomized aggregation groups detected.",
    )

    # --------------------------------------------------------
    # REPEAT VALIDATION
    # --------------------------------------------------------

    repeats = sorted(
        controls["repeat"].unique()
    )

    check(
        len(repeats) == EXPECTED_REPEATS,
        f"Expected 999 repeats, found {len(repeats)}.",
    )

    check(
        repeats == list(
            range(1, EXPECTED_REPEATS + 1)
        ),
        "Random repeat numbering is incomplete.",
    )

    repeat_group_counts = (
        controls.groupby("repeat")
        .size()
    )

    check(
        repeat_group_counts.nunique() == 1,
        "Randomized repeat group counts differ.",
    )

    # --------------------------------------------------------
    # HORIZON AND APPROACH VALIDATION
    # --------------------------------------------------------

    expected_combinations = {
        (horizon, approach)
        for horizon in HORIZONS
        for approach in APPROACHES
    }

    actual_combinations = set(
        zip(
            actual["horizon"],
            actual["approach"],
        )
    )

    random_combinations = set(
        zip(
            controls["horizon"],
            controls["approach"],
        )
    )

    check(
        actual_combinations == expected_combinations,
        "Actual horizon/approach combinations are incorrect.",
    )

    check(
        random_combinations == expected_combinations,
        "Random horizon/approach combinations are incorrect.",
    )

    # --------------------------------------------------------
    # COUNT VALIDATION
    # --------------------------------------------------------

    for label, dataframe in [
        ("Actual", actual),
        ("Randomized", controls),
    ]:

        check(
            (
                dataframe["observations"] > 0
            ).all(),
            f"{label}: non-positive observation count.",
        )

        check(
            (
                dataframe["entered_count"] >= 0
            ).all(),
            f"{label}: negative entry count.",
        )

        check(
            (
                dataframe["entered_count"]
                <= dataframe["observations"]
            ).all(),
            f"{label}: entry count exceeds observations.",
        )

        check(
            (
                dataframe["entry_delay_count"]
                == dataframe["entered_count"]
            ).all(),
            f"{label}: entry delay count does not match entry count.",
        )

        check(
            (
                dataframe["entry_delay_sum"] >= 0
            ).all(),
            f"{label}: negative entry delay sum.",
        )

        check(
            (
                dataframe["entry_delay_sum"]
                <= dataframe["entry_delay_count"]
                * dataframe["horizon"]
            ).all(),
            f"{label}: entry delay sum exceeds possible maximum.",
        )

        check(
            np.isfinite(
                dataframe[
                    [
                        "observations",
                        "entered_count",
                        "entry_delay_sum",
                        "entry_delay_count",
                    ]
                ].to_numpy(dtype=float)
            ).all(),
            f"{label}: non-finite count values.",
        )

    # --------------------------------------------------------
    # POSITIVE ENTRY DELAY CHECK
    # --------------------------------------------------------

    actual_entered = actual[
        actual["entered_count"] > 0
    ]

    random_entered = controls[
        controls["entered_count"] > 0
    ]

    check(
        (
            actual_entered["entry_delay_sum"] > 0
        ).all(),
        "Actual entered groups contain invalid delay sums.",
    )

    check(
        (
            random_entered["entry_delay_sum"] > 0
        ).all(),
        "Randomized entered groups contain invalid delay sums.",
    )

    # --------------------------------------------------------
    # THRESHOLD VALIDATION
    # --------------------------------------------------------

    print("\nVALIDATION")
    print("=" * 75)

    print(f"Threshold: {threshold:.2f} ATR")

    print("Required columns: PASSED")
    print("Actual group uniqueness: PASSED")
    print("Randomized group uniqueness: PASSED")
    print("999 repeat numbering: PASSED")
    print("Horizon/approach combinations: PASSED")
    print("Observation counts: PASSED")
    print("Entry counts: PASSED")
    print("Entry delay counts: PASSED")
    print("Entry delay bounds: PASSED")


# ============================================================
# AGGREGATE ACTUAL ENTRY TIMING
# ============================================================

def aggregate_actual_timing(actual):

    grouped = (
        actual.groupby(
            [
                "horizon",
                "approach",
            ],
            observed=True,
        )
        .agg(
            actual_observations=(
                "observations",
                "sum",
            ),
            actual_entered_count=(
                "entered_count",
                "sum",
            ),
            actual_entry_delay_sum=(
                "entry_delay_sum",
                "sum",
            ),
            actual_entry_delay_count=(
                "entry_delay_count",
                "sum",
            ),
        )
        .reset_index()
    )

    grouped["actual_entry_rate_pct"] = (
        grouped["actual_entered_count"]
        / grouped["actual_observations"]
        * 100
    )

    grouped["actual_mean_entry_delay"] = np.where(
        grouped["actual_entry_delay_count"] > 0,

        grouped["actual_entry_delay_sum"]
        / grouped["actual_entry_delay_count"],

        np.nan,
    )

    return grouped


# ============================================================
# AGGREGATE RANDOMIZED ENTRY TIMING
# ============================================================

def aggregate_random_timing(controls):

    grouped = (
        controls.groupby(
            [
                "repeat",
                "horizon",
                "approach",
            ],
            observed=True,
        )
        .agg(
            random_observations=(
                "observations",
                "sum",
            ),
            random_entered_count=(
                "entered_count",
                "sum",
            ),
            random_entry_delay_sum=(
                "entry_delay_sum",
                "sum",
            ),
            random_entry_delay_count=(
                "entry_delay_count",
                "sum",
            ),
        )
        .reset_index()
    )

    grouped["random_entry_rate_pct"] = (
        grouped["random_entered_count"]
        / grouped["random_observations"]
        * 100
    )

    grouped["random_mean_entry_delay"] = np.where(
        grouped["random_entry_delay_count"] > 0,

        grouped["random_entry_delay_sum"]
        / grouped["random_entry_delay_count"],

        np.nan,
    )

    return grouped


# ============================================================
# BUILD RANDOMIZED DISTRIBUTION
# ============================================================

def summarize_random_distribution(random_summary):

    rows = []

    for (horizon, approach), group in random_summary.groupby(
        [
            "horizon",
            "approach",
        ],
        observed=True,
    ):

        check(
            len(group) == EXPECTED_REPEATS,
            (
                f"Expected 999 repeats for "
                f"{horizon}/{approach}."
            ),
        )

        # ----------------------------------------------------
        # ENTRY RATE
        # ----------------------------------------------------

        entry_rates = group[
            "random_entry_rate_pct"
        ]

        # ----------------------------------------------------
        # ENTRY DELAY
        # ----------------------------------------------------

        valid_delay = group[
            "random_mean_entry_delay"
        ].dropna()

        zero_entry_repeats = (
            group["random_entry_delay_count"] == 0
        ).sum()

        row = {
            "horizon": horizon,
            "approach": approach,

            "random_valid_entry_delay_repeats": len(
                valid_delay
            ),

            "random_zero_entry_repeats": int(
                zero_entry_repeats
            ),

            "random_mean_entry_rate_pct": (
                entry_rates.mean()
            ),

            "random_median_entry_rate_pct": (
                entry_rates.median()
            ),

            "random_entry_rate_std": (
                entry_rates.std(ddof=1)
            ),

            "random_entry_rate_p05": (
                entry_rates.quantile(0.05)
            ),

            "random_entry_rate_p95": (
                entry_rates.quantile(0.95)
            ),

            "random_mean_of_repeat_mean_delays": (
                valid_delay.mean()
                if len(valid_delay) > 0
                else np.nan
            ),

            "random_median_of_repeat_mean_delays": (
                valid_delay.median()
                if len(valid_delay) > 0
                else np.nan
            ),

            "random_repeat_mean_delay_std": (
                valid_delay.std(ddof=1)
                if len(valid_delay) > 1
                else np.nan
            ),

            "random_repeat_mean_delay_p05": (
                valid_delay.quantile(0.05)
                if len(valid_delay) > 0
                else np.nan
            ),

            "random_repeat_mean_delay_p95": (
                valid_delay.quantile(0.95)
                if len(valid_delay) > 0
                else np.nan
            ),
        }

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# BUILD COMPARISON
# ============================================================

def build_comparison(
    actual,
    random_summary,
    threshold,
):

    comparison = actual.merge(
        random_summary,
        on=[
            "horizon",
            "approach",
        ],
        how="inner",
        validate="one_to_one",
    )

    check(
        len(comparison) == 6,
        "Expected six horizon/approach comparisons per threshold.",
    )

    comparison.insert(
        0,
        "threshold_atr",
        threshold,
    )

    # --------------------------------------------------------
    # ENTRY RATE DIFFERENCE
    # --------------------------------------------------------

    comparison["entry_rate_difference_pp"] = (

        comparison["actual_entry_rate_pct"]

        - comparison["random_mean_entry_rate_pct"]

    )

    # --------------------------------------------------------
    # ENTRY DELAY DIFFERENCE
    # --------------------------------------------------------

    comparison["mean_entry_delay_difference_candles"] = (

        comparison["actual_mean_entry_delay"]

        - comparison[
            "random_mean_of_repeat_mean_delays"
        ]

    )

    # --------------------------------------------------------
    # INTERPRETATION
    # --------------------------------------------------------

    comparison["entry_timing_direction"] = np.select(

        [
            comparison[
                "mean_entry_delay_difference_candles"
            ] < -TOLERANCE,

            comparison[
                "mean_entry_delay_difference_candles"
            ] > TOLERANCE,
        ],

        [
            "Actual entered earlier",
            "Actual entered later",
        ],

        default="Approximately equal",

    )

    return comparison


# ============================================================
# VALIDATE COMPARISON
# ============================================================

def validate_comparison(comparison):

    check(
        len(comparison) == 6,
        "Incorrect comparison row count.",
    )

    check(
        comparison[
            "random_valid_entry_delay_repeats"
        ].between(
            1,
            EXPECTED_REPEATS,
        ).all(),
        "Invalid number of randomized entry-delay repeats.",
    )

    # --------------------------------------------------------
    # DELAY BOUNDS
    # --------------------------------------------------------

    for _, row in comparison.iterrows():

        horizon = row["horizon"]

        actual_delay = row[
            "actual_mean_entry_delay"
        ]

        random_delay = row[
            "random_mean_of_repeat_mean_delays"
        ]

        check(
            1 - TOLERANCE
            <= actual_delay
            <= horizon + TOLERANCE,

            "Actual mean entry delay outside horizon bounds.",
        )

        if np.isfinite(random_delay):

            check(
                1 - TOLERANCE
                <= random_delay
                <= horizon + TOLERANCE,

                "Random mean entry delay outside horizon bounds.",
            )

    # --------------------------------------------------------
    # ENTRY RATE BOUNDS
    # --------------------------------------------------------

    check(
        comparison["actual_entry_rate_pct"].between(
            0,
            100,
        ).all(),
        "Actual entry rate outside valid bounds.",
    )

    check(
        comparison["random_mean_entry_rate_pct"].between(
            0,
            100,
        ).all(),
        "Random entry rate outside valid bounds.",
    )

    print("\nCOMPARISON VALIDATION")
    print("=" * 75)

    print("Six comparisons: PASSED")
    print("Randomized delay repeat counts: PASSED")
    print("Actual entry-delay bounds: PASSED")
    print("Randomized entry-delay bounds: PASSED")
    print("Entry-rate bounds: PASSED")


# ============================================================
# PRINT RESULTS
# ============================================================

def print_results(results):

    display_columns = [

        "threshold_atr",
        "horizon",
        "approach",

        "actual_entry_rate_pct",
        "random_mean_entry_rate_pct",
        "entry_rate_difference_pp",

        "actual_mean_entry_delay",

        "random_mean_of_repeat_mean_delays",

        "mean_entry_delay_difference_candles",

        "random_zero_entry_repeats",

    ]

    print("\n")
    print("=" * 145)

    print(
        "V20.15 - ENTRY TIMING COMPARISON"
    )

    print("=" * 145)

    print(
        results[display_columns]
        .round(4)
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # DIRECTION SUMMARY
    # --------------------------------------------------------

    print("\n")
    print("=" * 85)

    print("ENTRY TIMING DIRECTION SUMMARY")

    print("=" * 85)

    directions = results[
        "entry_timing_direction"
    ].value_counts()

    for direction in [
        "Actual entered earlier",
        "Actual entered later",
        "Approximately equal",
    ]:

        print(
            f"{direction}:",
            int(directions.get(direction, 0)),
        )

    # --------------------------------------------------------
    # ENTRY RATE SUMMARY
    # --------------------------------------------------------

    print("\n")
    print("=" * 85)

    print("ENTRY RATE SUMMARY")

    print("=" * 85)

    differences = results[
        "entry_rate_difference_pp"
    ]

    print(
        "Negative comparisons:",
        int((differences < 0).sum()),
        "of",
        len(differences),
    )

    print(
        "Mean entry-rate difference:",
        f"{differences.mean():+.4f} pp",
    )

    # --------------------------------------------------------
    # ENTRY DELAY SUMMARY
    # --------------------------------------------------------

    print("\n")
    print("=" * 85)

    print("ENTRY DELAY SUMMARY")

    print("=" * 85)

    delay_differences = results[
        "mean_entry_delay_difference_candles"
    ]

    print(
        "Mean delay difference:",
        f"{delay_differences.mean():+.4f} candles",
    )

    print(
        "Median delay difference:",
        f"{delay_differences.median():+.4f} candles",
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 90)

    print(
        "ATLAS V20.15 - ENTRY TIMING AND ENTRY DELAY ANALYSIS"
    )

    print("=" * 90)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_comparisons = []

    for threshold in THRESHOLDS:

        print("\n" + "#" * 85)

        print(
            f"PROCESSING THRESHOLD {threshold:.2f} ATR"
        )

        print("#" * 85)

        # ----------------------------------------------------
        # LOAD
        # ----------------------------------------------------

        actual, controls = load_threshold_data(
            threshold
        )

        # ----------------------------------------------------
        # VALIDATE
        # ----------------------------------------------------

        validate_input(
            actual,
            controls,
            threshold,
        )

        # ----------------------------------------------------
        # ACTUAL TIMING
        # ----------------------------------------------------

        actual_summary = aggregate_actual_timing(
            actual
        )

        # ----------------------------------------------------
        # RANDOMIZED TIMING
        # ----------------------------------------------------

        random_summary = aggregate_random_timing(
            controls
        )

        # ----------------------------------------------------
        # RANDOM DISTRIBUTION
        # ----------------------------------------------------

        random_distribution = summarize_random_distribution(
            random_summary
        )

        # ----------------------------------------------------
        # COMPARISON
        # ----------------------------------------------------

        comparison = build_comparison(
            actual_summary,
            random_distribution,
            threshold,
        )

        validate_comparison(
            comparison
        )

        all_comparisons.append(
            comparison
        )

    # --------------------------------------------------------
    # COMBINE ALL THRESHOLDS
    # --------------------------------------------------------

    combined = pd.concat(
        all_comparisons,
        ignore_index=True,
    )

    check(
        len(combined) == EXPECTED_COMPARISONS,
        "Expected 18 final comparisons.",
    )

    check(
        not combined.duplicated(
            [
                "threshold_atr",
                "horizon",
                "approach",
            ]
        ).any(),
        "Duplicate final comparison combinations.",
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    combined.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    print_results(
        combined
    )

    print("\nOutput saved:")
    print(OUTPUT_FILE)

    print("\n" + "=" * 90)

    print(
        "V20.15 ENTRY TIMING ANALYSIS COMPLETED."
    )

    print("=" * 90)


if __name__ == "__main__":
    main()