from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data/processed/v19")

V20_16_DIR = (
    BASE_DIR
    / "v20_16"
    / "entry_delay_distribution"
)

OUTPUT_DIR = (
    BASE_DIR
    / "v20_17"
    / "cumulative_entry_probability"
)

EXPECTED_REPEATS = 999

TARGET_HORIZON = 12

THRESHOLDS = [0.15, 0.25, 0.35]

APPROACHES = [
    "From Above",
    "From Below",
]

CANDLES = list(
    range(1, TARGET_HORIZON + 1)
)


# ============================================================
# FILE PATHS
# ============================================================

def get_input_files(threshold):

    threshold_code = int(
        threshold * 100
    )

    threshold_dir = (
        V20_16_DIR
        / f"threshold_{threshold_code:03d}"
    )

    actual_file = (
        threshold_dir
        / f"v20_16_actual_delay_counts_{threshold_code:03d}.csv"
    )

    random_file = (
        threshold_dir
        / f"v20_16_random_delay_counts_{threshold_code:03d}.csv"
    )

    return actual_file, random_file


# ============================================================
# LOAD AND VALIDATE INPUT FILES
# ============================================================

def load_count_files(
    threshold,
):

    actual_file, random_file = (
        get_input_files(threshold)
    )

    print("\nLoading V20.16 count files...")

    print("Actual:", actual_file)
    print("Randomized:", random_file)

    if not actual_file.exists():
        raise FileNotFoundError(
            actual_file
        )

    if not random_file.exists():
        raise FileNotFoundError(
            random_file
        )

    actual = pd.read_csv(
        actual_file
    )

    randomized = pd.read_csv(
        random_file
    )

    actual_required = [
        "horizon",
        "approach",
        "entry_delay_category",
        "count",
    ]

    random_required = [
        "repeat",
        "horizon",
        "approach",
        "entry_delay_category",
        "count",
    ]

    missing_actual = [
        column
        for column in actual_required
        if column not in actual.columns
    ]

    missing_random = [
        column
        for column in random_required
        if column not in randomized.columns
    ]

    if missing_actual:
        raise ValueError(
            f"Missing actual columns: {missing_actual}"
        )

    if missing_random:
        raise ValueError(
            f"Missing randomized columns: {missing_random}"
        )

    # --------------------------------------------------------
    # NUMERIC VALIDATION
    # --------------------------------------------------------

    numeric_actual = [
        "horizon",
        "entry_delay_category",
        "count",
    ]

    numeric_random = [
        "repeat",
        "horizon",
        "entry_delay_category",
        "count",
    ]

    for column in numeric_actual:

        actual[column] = pd.to_numeric(
            actual[column],
            errors="raise",
        )

    for column in numeric_random:

        randomized[column] = pd.to_numeric(
            randomized[column],
            errors="raise",
        )

    # --------------------------------------------------------
    # INTEGER VALIDATION
    # --------------------------------------------------------

    for column in numeric_actual:

        values = actual[column].to_numpy(
            dtype=float
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite actual values: {column}"
            )

        if not np.equal(
            values,
            np.floor(values),
        ).all():
            raise ValueError(
                f"Non-integer actual values: {column}"
            )

        actual[column] = values.astype(
            np.int64
        )

    for column in numeric_random:

        values = randomized[column].to_numpy(
            dtype=float
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite randomized values: {column}"
            )

        if not np.equal(
            values,
            np.floor(values),
        ).all():
            raise ValueError(
                f"Non-integer randomized values: {column}"
            )

        randomized[column] = values.astype(
            np.int64
        )

    # --------------------------------------------------------
    # COUNT VALIDATION
    # --------------------------------------------------------

    if (
        actual["count"] < 0
    ).any():
        raise ValueError(
            "Negative actual counts detected."
        )

    if (
        randomized["count"] < 0
    ).any():
        raise ValueError(
            "Negative randomized counts detected."
        )

    # --------------------------------------------------------
    # TARGET HORIZON ONLY
    # --------------------------------------------------------

    actual = actual[
        actual["horizon"] == TARGET_HORIZON
    ].copy()

    randomized = randomized[
        randomized["horizon"] == TARGET_HORIZON
    ].copy()

    if actual.empty:
        raise ValueError(
            "No actual 12-candle counts found."
        )

    if randomized.empty:
        raise ValueError(
            "No randomized 12-candle counts found."
        )

    # --------------------------------------------------------
    # CATEGORY VALIDATION
    # --------------------------------------------------------

    allowed_categories = set(
        range(
            TARGET_HORIZON + 1
        )
    )

    if not set(
        actual["entry_delay_category"].unique()
    ).issubset(allowed_categories):

        raise ValueError(
            "Invalid actual entry-delay category."
        )

    if not set(
        randomized["entry_delay_category"].unique()
    ).issubset(allowed_categories):

        raise ValueError(
            "Invalid randomized entry-delay category."
        )

    # --------------------------------------------------------
    # APPROACH VALIDATION
    # --------------------------------------------------------

    if set(
        actual["approach"].unique()
    ) != set(APPROACHES):

        raise ValueError(
            "Unexpected actual approach groups."
        )

    if set(
        randomized["approach"].unique()
    ) != set(APPROACHES):

        raise ValueError(
            "Unexpected randomized approach groups."
        )

    # --------------------------------------------------------
    # DUPLICATE KEY VALIDATION
    # --------------------------------------------------------

    actual_keys = [
        "horizon",
        "approach",
        "entry_delay_category",
    ]

    random_keys = [
        "repeat",
        "horizon",
        "approach",
        "entry_delay_category",
    ]

    if actual.duplicated(
        actual_keys
    ).any():

        raise ValueError(
            "Duplicate actual count groups detected."
        )

    if randomized.duplicated(
        random_keys
    ).any():

        raise ValueError(
            "Duplicate randomized count groups detected."
        )

    print("Input columns: PASSED")
    print("Numeric and integer validation: PASSED")
    print("Count validation: PASSED")
    print("Category validation: PASSED")
    print("Approach validation: PASSED")
    print("Duplicate key validation: PASSED")

    return actual, randomized


# ============================================================
# VERIFY RANDOMIZED REPEATS
# ============================================================

def verify_repeats(
    randomized,
):

    print("\nVerifying randomized repeats...")

    repeats = sorted(
        randomized["repeat"].unique()
    )

    expected_repeats = list(
        range(
            1,
            EXPECTED_REPEATS + 1,
        )
    )

    if repeats != expected_repeats:
        raise ValueError(
            "Randomized repeat numbering is incomplete or incorrect."
        )

    print(
        "Randomized repeats:",
        len(repeats),
    )

    print("Repeat numbering: PASSED")


# ============================================================
# BUILD CATEGORY COUNT MATRICES
# ============================================================

def build_count_matrices(
    actual,
    randomized,
):

    print("\nBuilding entry-delay count matrices...")

    # --------------------------------------------------------
    # ACTUAL COUNTS
    # --------------------------------------------------------

    actual_matrices = {}

    for approach in APPROACHES:

        group = actual[
            actual["approach"] == approach
        ]

        counts = (
            group.set_index(
                "entry_delay_category"
            )["count"]
            .reindex(
                range(
                    TARGET_HORIZON + 1
                ),
                fill_value=0,
            )
            .to_numpy(dtype=np.int64)
        )

        actual_matrices[approach] = counts

    # --------------------------------------------------------
    # RANDOMIZED COUNTS
    # --------------------------------------------------------

    random_matrices = {}

    for approach in APPROACHES:

        group = randomized[
            randomized["approach"] == approach
        ]

        matrix = (
            group.pivot(
                index="repeat",
                columns="entry_delay_category",
                values="count",
            )
            .reindex(
                index=range(
                    1,
                    EXPECTED_REPEATS + 1,
                ),
                columns=range(
                    TARGET_HORIZON + 1
                ),
                fill_value=0,
            )
            .fillna(0)
            .astype(np.int64)
        )

        random_matrices[approach] = (
            matrix.to_numpy()
        )

    print("Actual count matrices: PASSED")
    print("Randomized count matrices: PASSED")

    return (
        actual_matrices,
        random_matrices,
    )


# ============================================================
# VERIFY DENOMINATORS
# ============================================================

def verify_denominators(
    actual_matrices,
    random_matrices,
):

    print("\nVerifying denominators...")

    denominators = {}

    for approach in APPROACHES:

        actual_counts = (
            actual_matrices[approach]
        )

        random_counts = (
            random_matrices[approach]
        )

        actual_denominator = int(
            actual_counts.sum()
        )

        random_denominators = (
            random_counts.sum(axis=1)
        )

        if actual_denominator <= 0:
            raise ValueError(
                f"Invalid actual denominator: {approach}"
            )

        if not np.all(
            random_denominators
            == actual_denominator
        ):

            raise ValueError(
                f"Actual/randomized denominator mismatch: {approach}"
            )

        denominators[approach] = (
            actual_denominator
        )

        print(
            f"{approach}: "
            f"{actual_denominator:,} observations "
            f"per repeat"
        )

    print("All denominators reconcile: PASSED")

    return denominators


# ============================================================
# CALCULATE CUMULATIVE ENTRY PROBABILITY
# ============================================================

def calculate_cumulative_probabilities(
    actual_matrices,
    random_matrices,
    denominators,
    threshold,
):

    print("\nCalculating cumulative entry probabilities...")

    output_rows = []

    actual_curves = {}

    random_curves = {}

    for approach in APPROACHES:

        denominator = denominators[
            approach
        ]

        actual_counts = (
            actual_matrices[approach]
        )

        random_counts = (
            random_matrices[approach]
        )

        # ----------------------------------------------------
        # CUMULATIVE COUNTS
        # ----------------------------------------------------

        # Category 0 = no entry.
        # Categories 1..12 = first entry candle.
        #
        # Cumulative entry by candle k:
        # Sum of categories 1 through k.

        actual_cumulative_counts = (
            np.cumsum(
                actual_counts[1:]
            )
        )

        random_cumulative_counts = (
            np.cumsum(
                random_counts[:, 1:],
                axis=1,
            )
        )

        # ----------------------------------------------------
        # CONVERT TO PERCENTAGES
        # ----------------------------------------------------

        actual_percentages = (
            actual_cumulative_counts
            / denominator
            * 100
        )

        random_percentages = (
            random_cumulative_counts
            / denominator
            * 100
        )

        actual_curves[approach] = (
            actual_percentages
        )

        random_curves[approach] = (
            random_percentages
        )

        # ----------------------------------------------------
        # MONOTONICITY VALIDATION
        # ----------------------------------------------------

        if (
            np.diff(actual_percentages) < -1e-12
        ).any():

            raise ValueError(
                f"Actual cumulative curve decreases: {approach}"
            )

        if (
            np.diff(random_percentages, axis=1) < -1e-12
        ).any():

            raise ValueError(
                f"Randomized cumulative curve decreases: {approach}"
            )

        if (
            actual_percentages < -1e-12
        ).any() or (
            actual_percentages > 100 + 1e-12
        ).any():

            raise ValueError(
                f"Actual cumulative probability outside 0-100: {approach}"
            )

        if (
            random_percentages < -1e-12
        ).any() or (
            random_percentages > 100 + 1e-12
        ).any():

            raise ValueError(
                f"Randomized cumulative probability outside 0-100: {approach}"
            )

        # ----------------------------------------------------
        # RANDOMIZED DISTRIBUTION SUMMARY
        # ----------------------------------------------------

        for candle in CANDLES:

            random_values = (
                random_percentages[:, candle - 1]
            )

            random_mean = float(
                np.mean(random_values)
            )

            random_median = float(
                np.median(random_values)
            )

            random_std = float(
                np.std(
                    random_values,
                    ddof=1,
                )
            )

            random_p05 = float(
                np.quantile(
                    random_values,
                    0.05,
                )
            )

            random_p95 = float(
                np.quantile(
                    random_values,
                    0.95,
                )
            )

            actual_percentage = float(
                actual_percentages[candle - 1]
            )

            output_rows.append(
                {
                    "threshold_atr": threshold,
                    "horizon": TARGET_HORIZON,
                    "approach": approach,
                    "candle": candle,
                    "actual_observations": denominator,
                    "actual_cumulative_count": int(
                        actual_cumulative_counts[candle - 1]
                    ),
                    "actual_cumulative_percentage": (
                        actual_percentage
                    ),
                    "random_mean_percentage": (
                        random_mean
                    ),
                    "random_median_percentage": (
                        random_median
                    ),
                    "random_std_percentage": (
                        random_std
                    ),
                    "random_p05_percentage": (
                        random_p05
                    ),
                    "random_p95_percentage": (
                        random_p95
                    ),
                    "actual_minus_random_mean_pp": (
                        actual_percentage
                        - random_mean
                    ),
                    "random_repeats": EXPECTED_REPEATS,
                }
            )

    summary = pd.DataFrame(
        output_rows
    )

    print("Cumulative probability calculations: PASSED")
    print("Actual monotonicity: PASSED")
    print("Randomized monotonicity: PASSED")
    print("Probability bounds: PASSED")

    return (
        summary,
        actual_curves,
        random_curves,
    )


# ============================================================
# VERIFY FINAL SUMMARY
# ============================================================

def verify_summary(
    summary,
    actual_curves,
    random_curves,
):

    print("\nRunning final validation...")

    expected_rows = (
        len(APPROACHES)
        * TARGET_HORIZON
    )

    if len(summary) != expected_rows:
        raise ValueError(
            "Unexpected summary row count."
        )

    for approach in APPROACHES:

        group = summary[
            summary["approach"] == approach
        ].sort_values(
            "candle"
        )

        if list(
            group["candle"]
        ) != CANDLES:

            raise ValueError(
                f"Incomplete candle sequence: {approach}"
            )

        # ----------------------------------------------------
        # VERIFY ACTUAL CURVE
        # ----------------------------------------------------

        actual_curve = (
            actual_curves[approach]
        )

        if not np.allclose(
            group[
                "actual_cumulative_percentage"
            ].to_numpy(),
            actual_curve,
            rtol=0,
            atol=1e-10,
        ):

            raise ValueError(
                f"Actual curve reconciliation failed: {approach}"
            )

        # ----------------------------------------------------
        # VERIFY RANDOMIZED MEAN
        # ----------------------------------------------------

        random_curve = (
            random_curves[approach]
        )

        expected_means = (
            random_curve.mean(axis=0)
        )

        if not np.allclose(
            group[
                "random_mean_percentage"
            ].to_numpy(),
            expected_means,
            rtol=0,
            atol=1e-10,
        ):

            raise ValueError(
                f"Randomized mean reconciliation failed: {approach}"
            )

    print("Summary row count: PASSED")
    print("Candle sequence completeness: PASSED")
    print("Actual curve reconciliation: PASSED")
    print("Randomized mean reconciliation: PASSED")


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_summary(
    summary,
    threshold,
):

    print("\n" + "=" * 110)

    print(
        f"V20.17 CUMULATIVE ENTRY PROBABILITY | "
        f"{threshold:.2f} ATR"
    )

    print("=" * 110)

    for approach in APPROACHES:

        print("\nApproach:", approach)

        group = summary[
            summary["approach"] == approach
        ].sort_values(
            "candle"
        )

        display_columns = [
            "candle",
            "actual_cumulative_percentage",
            "random_mean_percentage",
            "actual_minus_random_mean_pp",
            "random_p05_percentage",
            "random_p95_percentage",
        ]

        print(
            group[display_columns]
            .round(4)
            .to_string(index=False)
        )


# ============================================================
# PROCESS ONE THRESHOLD
# ============================================================

def process_threshold(
    threshold,
):

    print("\n" + "#" * 100)

    print(
        f"PROCESSING THRESHOLD: {threshold:.2f} ATR"
    )

    print("#" * 100)

    actual, randomized = (
        load_count_files(
            threshold
        )
    )

    verify_repeats(
        randomized
    )

    (
        actual_matrices,
        random_matrices,
    ) = build_count_matrices(
        actual,
        randomized,
    )

    denominators = verify_denominators(
        actual_matrices,
        random_matrices,
    )

    (
        summary,
        actual_curves,
        random_curves,
    ) = calculate_cumulative_probabilities(
        actual_matrices,
        random_matrices,
        denominators,
        threshold,
    )

    verify_summary(
        summary,
        actual_curves,
        random_curves,
    )

    # --------------------------------------------------------
    # SAVE OUTPUT
    # --------------------------------------------------------

    threshold_code = int(
        threshold * 100
    )

    threshold_dir = (
        OUTPUT_DIR
        / f"threshold_{threshold_code:03d}"
    )

    threshold_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        threshold_dir
        / f"v20_17_cumulative_entry_probability_{threshold_code:03d}.csv"
    )

    summary.to_csv(
        output_file,
        index=False,
    )

    print_summary(
        summary,
        threshold,
    )

    print("\nThreshold completed:", threshold)

    print("Output:", output_file)

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 100)

    print(
        "ATLAS V20.17 - CUMULATIVE ENTRY PROBABILITY"
    )

    print("=" * 100)

    print("\nMethodology:")
    print("- Reuses V20.16 saved delay-count files")
    print("- Uses the 12-candle horizon only")
    print("- Cumulative entry probability: candles 1 through 12")
    print("- Category 0 represents no entry")
    print("- Randomized curves calculated independently")
    print("- 999 randomized repeats")
    print("- Randomized mean, median, standard deviation")
    print("- Randomized 5th and 95th percentile bands")
    print("- Denominator and monotonicity validation")

    summaries = []

    for threshold in THRESHOLDS:

        summary = process_threshold(
            threshold
        )

        summaries.append(
            summary
        )

    # --------------------------------------------------------
    # COMBINE THRESHOLDS
    # --------------------------------------------------------

    combined = pd.concat(
        summaries,
        ignore_index=True,
    )

    combined_output = (
        OUTPUT_DIR
        / "v20_17_combined_cumulative_entry_probability.csv"
    )

    combined.to_csv(
        combined_output,
        index=False,
    )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 100)

    print("V20.17 COMPLETED")

    print("=" * 100)

    print("\nThresholds processed:", len(THRESHOLDS))

    print(
        "Total summary rows:",
        len(combined),
    )

    print("\nCombined output:")

    print(combined_output)

    print("\nAll validations passed.")


if __name__ == "__main__":
    main()