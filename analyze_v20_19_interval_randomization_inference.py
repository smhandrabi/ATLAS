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
    / "v20_19"
    / "interval_randomization_inference"
)

EXPECTED_REPEATS = 999
HORIZON = 12

THRESHOLDS = [0.15, 0.25, 0.35]

APPROACHES = [
    "From Above",
    "From Below",
]

INTERVALS = {
    "Candle 1": (1, 1),
    "Candles 2-3": (2, 3),
    "Candles 4-6": (4, 6),
    "Candles 7-12": (7, 12),
}

EXPECTED_COMPARISONS = (
    len(THRESHOLDS)
    * len(APPROACHES)
    * len(INTERVALS)
)


# ============================================================
# INPUT FILES
# ============================================================

def get_input_files(threshold):

    code = int(threshold * 100)

    folder = (
        V20_16_DIR
        / f"threshold_{code:03d}"
    )

    actual_file = (
        folder
        / f"v20_16_actual_delay_counts_{code:03d}.csv"
    )

    random_file = (
        folder
        / f"v20_16_random_delay_counts_{code:03d}.csv"
    )

    return actual_file, random_file


# ============================================================
# LOAD AND VALIDATE INPUTS
# ============================================================

def load_inputs(threshold):

    actual_file, random_file = (
        get_input_files(threshold)
    )

    print("\nLoading:", actual_file)
    print("Loading:", random_file)

    if not actual_file.exists():
        raise FileNotFoundError(actual_file)

    if not random_file.exists():
        raise FileNotFoundError(random_file)

    actual = pd.read_csv(actual_file)

    randomized = pd.read_csv(random_file)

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

    for column in actual_required:

        if column not in actual.columns:
            raise ValueError(
                f"Missing actual column: {column}"
            )

    for column in random_required:

        if column not in randomized.columns:
            raise ValueError(
                f"Missing randomized column: {column}"
            )

    # --------------------------------------------------------
    # NUMERIC CONVERSION
    # --------------------------------------------------------

    actual_numeric = [
        "horizon",
        "entry_delay_category",
        "count",
    ]

    random_numeric = [
        "repeat",
        "horizon",
        "entry_delay_category",
        "count",
    ]

    for column in actual_numeric:

        actual[column] = pd.to_numeric(
            actual[column],
            errors="raise",
        )

    for column in random_numeric:

        randomized[column] = pd.to_numeric(
            randomized[column],
            errors="raise",
        )

    # --------------------------------------------------------
    # FILTER 12-CANDLE HORIZON
    # --------------------------------------------------------

    actual = actual[
        actual["horizon"] == HORIZON
    ].copy()

    randomized = randomized[
        randomized["horizon"] == HORIZON
    ].copy()

    if actual.empty or randomized.empty:

        raise ValueError(
            "Missing 12-candle observations."
        )

    # --------------------------------------------------------
    # INTEGER AND FINITE VALUE VALIDATION
    # --------------------------------------------------------

    for frame, columns in [
        (actual, actual_numeric),
        (randomized, random_numeric),
    ]:

        for column in columns:

            values = frame[column].to_numpy(
                dtype=float
            )

            if not np.isfinite(values).all():

                raise ValueError(
                    f"Non-finite values in {column}"
                )

            if not np.equal(
                values,
                np.floor(values),
            ).all():

                raise ValueError(
                    f"Non-integer values in {column}"
                )

            frame[column] = values.astype(
                np.int64
            )

    if (actual["count"] < 0).any():

        raise ValueError(
            "Negative actual counts."
        )

    if (randomized["count"] < 0).any():

        raise ValueError(
            "Negative randomized counts."
        )

    # --------------------------------------------------------
    # CATEGORY VALIDATION
    # --------------------------------------------------------

    allowed_categories = set(
        range(HORIZON + 1)
    )

    if not set(
        actual["entry_delay_category"].unique()
    ).issubset(allowed_categories):

        raise ValueError(
            "Invalid actual delay categories."
        )

    if not set(
        randomized["entry_delay_category"].unique()
    ).issubset(allowed_categories):

        raise ValueError(
            "Invalid randomized delay categories."
        )

    # --------------------------------------------------------
    # APPROACH VALIDATION
    # --------------------------------------------------------

    if not set(
        actual["approach"].unique()
    ).issubset(set(APPROACHES)):

        raise ValueError(
            "Unexpected actual approach."
        )

    if not set(
        randomized["approach"].unique()
    ).issubset(set(APPROACHES)):

        raise ValueError(
            "Unexpected randomized approach."
        )

    # --------------------------------------------------------
    # DUPLICATE VALIDATION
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

    if actual.duplicated(actual_keys).any():

        raise ValueError(
            "Duplicate actual count groups."
        )

    if randomized.duplicated(random_keys).any():

        raise ValueError(
            "Duplicate randomized count groups."
        )

    print("Input validation: PASSED")

    return actual, randomized


# ============================================================
# VERIFY RANDOMIZED REPEATS
# ============================================================

def verify_repeats(randomized):

    repeats = sorted(
        randomized["repeat"].unique()
    )

    expected = list(
        range(
            1,
            EXPECTED_REPEATS + 1,
        )
    )

    if repeats != expected:

        raise ValueError(
            "Randomized repeat numbering is incomplete."
        )

    print(
        "Randomized repeats:",
        len(repeats),
    )

    print("Repeat numbering: PASSED")


# ============================================================
# BUILD COUNT MATRICES
# ============================================================

def build_matrices(
    actual,
    randomized,
):

    actual_matrices = {}

    random_matrices = {}

    for approach in APPROACHES:

        # ----------------------------------------------------
        # ACTUAL COUNTS
        # ----------------------------------------------------

        actual_group = actual[
            actual["approach"] == approach
        ]

        actual_counts = (
            actual_group.set_index(
                "entry_delay_category"
            )["count"]
            .reindex(
                range(HORIZON + 1),
                fill_value=0,
            )
            .to_numpy(dtype=np.int64)
        )

        if len(actual_counts) != HORIZON + 1:

            raise ValueError(
                f"Invalid actual category matrix: {approach}"
            )

        actual_matrices[approach] = (
            actual_counts
        )

        # ----------------------------------------------------
        # RANDOMIZED COUNTS
        # ----------------------------------------------------

        random_group = randomized[
            randomized["approach"] == approach
        ]

        random_counts = (
            random_group.pivot(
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
                    HORIZON + 1
                ),
                fill_value=0,
            )
            .fillna(0)
            .astype(np.int64)
        )

        if random_counts.shape != (
            EXPECTED_REPEATS,
            HORIZON + 1,
        ):

            raise ValueError(
                f"Invalid randomized matrix: {approach}"
            )

        random_matrices[approach] = (
            random_counts.to_numpy()
        )

    print("Count matrices: PASSED")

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

    denominators = {}

    for approach in APPROACHES:

        actual_denominator = int(
            actual_matrices[approach].sum()
        )

        random_denominators = (
            random_matrices[approach].sum(axis=1)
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
                f"Denominator mismatch: {approach}"
            )

        denominators[approach] = (
            actual_denominator
        )

        print(
            approach,
            "denominator:",
            f"{actual_denominator:,}",
        )

    print("Denominator reconciliation: PASSED")

    return denominators


# ============================================================
# EMPIRICAL TWO-SIDED RANDOMIZATION P-VALUE
# ============================================================

def calculate_empirical_p_value(
    actual_value,
    randomized_values,
):

    random_mean = float(
        np.mean(randomized_values)
    )

    actual_deviation = abs(
        actual_value - random_mean
    )

    random_deviations = np.abs(
        randomized_values - random_mean
    )

    extreme_count = int(
        np.sum(
            random_deviations
            >= actual_deviation - 1e-12
        )
    )

    p_value = (
        extreme_count + 1
    ) / (
        len(randomized_values) + 1
    )

    return (
        p_value,
        random_mean,
        actual_deviation,
        extreme_count,
    )


# ============================================================
# HOLM MULTIPLE-TEST CORRECTION
# ============================================================

def holm_adjust(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    number_tests = len(p_values)

    order = np.argsort(
        p_values
    )

    adjusted = np.empty(
        number_tests,
        dtype=float,
    )

    running_max = 0.0

    for rank, index in enumerate(order):

        multiplier = (
            number_tests - rank
        )

        candidate = (
            multiplier * p_values[index]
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
# CALCULATE INTERVAL-LEVEL INFERENCE
# ============================================================

def calculate_inference(
    actual_matrices,
    random_matrices,
    denominators,
    threshold,
):

    rows = []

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

        for interval_name, bounds in (
            INTERVALS.items()
        ):

            start, end = bounds

            # ------------------------------------------------
            # ACTUAL INTERVAL PROBABILITY
            # ------------------------------------------------

            actual_interval_count = int(
                actual_counts[
                    start:end + 1
                ].sum()
            )

            actual_percentage = (
                actual_interval_count
                / denominator
                * 100
            )

            # ------------------------------------------------
            # RANDOMIZED INTERVAL PROBABILITIES
            # ------------------------------------------------

            random_interval_counts = (
                random_counts[
                    :,
                    start:end + 1,
                ].sum(axis=1)
            )

            random_percentages = (
                random_interval_counts
                / denominator
                * 100
            )

            # ------------------------------------------------
            # RANDOMIZED DISTRIBUTION SUMMARY
            # ------------------------------------------------

            random_mean = float(
                np.mean(random_percentages)
            )

            random_median = float(
                np.median(random_percentages)
            )

            random_std = float(
                np.std(
                    random_percentages,
                    ddof=1,
                )
            )

            random_p05 = float(
                np.quantile(
                    random_percentages,
                    0.05,
                )
            )

            random_p95 = float(
                np.quantile(
                    random_percentages,
                    0.95,
                )
            )

            # ------------------------------------------------
            # DIFFERENCE
            # ------------------------------------------------

            difference = (
                actual_percentage
                - random_mean
            )

            # ------------------------------------------------
            # EMPIRICAL TWO-SIDED P-VALUE
            # ------------------------------------------------

            (
                p_value,
                verified_random_mean,
                actual_deviation,
                extreme_count,
            ) = calculate_empirical_p_value(
                actual_percentage,
                random_percentages,
            )

            if not np.isclose(
                random_mean,
                verified_random_mean,
                atol=1e-12,
                rtol=0,
            ):

                raise ValueError(
                    "Randomized mean reconciliation failed."
                )

            # ------------------------------------------------
            # RANDOMIZATION PERCENTILE
            # ------------------------------------------------

            percentile = (
                np.sum(
                    random_percentages
                    <= actual_percentage
                )
                / EXPECTED_REPEATS
                * 100
            )

            rows.append(
                {
                    "threshold_atr": threshold,
                    "horizon": HORIZON,
                    "approach": approach,
                    "interval": interval_name,
                    "start_candle": start,
                    "end_candle": end,
                    "actual_observations": denominator,
                    "actual_entry_count": actual_interval_count,
                    "actual_interval_percentage": actual_percentage,
                    "random_mean_percentage": random_mean,
                    "random_median_percentage": random_median,
                    "random_std_percentage": random_std,
                    "random_p05_percentage": random_p05,
                    "random_p95_percentage": random_p95,
                    "actual_minus_random_mean_pp": difference,
                    "randomization_percentile": percentile,
                    "actual_absolute_deviation_pp": actual_deviation,
                    "empirical_extreme_count": extreme_count,
                    "empirical_two_sided_p": p_value,
                    "random_repeats": EXPECTED_REPEATS,
                }
            )

    result = pd.DataFrame(rows)

    print(
        "Interval comparisons calculated:",
        len(result),
    )

    return result


# ============================================================
# APPLY HOLM CORRECTION
# ============================================================

def apply_holm_correction(results):

    results = results.copy()

    results["holm_adjusted_p"] = (
        holm_adjust(
            results[
                "empirical_two_sided_p"
            ].to_numpy()
        )
    )

    results["significant_holm_005"] = (
        results["holm_adjusted_p"] < 0.05
    )

    if len(results) != EXPECTED_COMPARISONS:

        raise ValueError(
            "Unexpected number of comparisons."
        )

    if results.duplicated(
        [
            "threshold_atr",
            "approach",
            "interval",
        ]
    ).any():

        raise ValueError(
            "Duplicate interval comparisons."
        )

    print(
        "Holm correction across",
        len(results),
        "comparisons: PASSED",
    )

    return results


# ============================================================
# PRINT RESULTS
# ============================================================

def print_results(results):

    print("\n" + "=" * 130)

    print(
        "V20.19 - INTERVAL-LEVEL RANDOMIZATION INFERENCE"
    )

    print("=" * 130)

    columns = [
        "threshold_atr",
        "approach",
        "interval",
        "actual_interval_percentage",
        "random_mean_percentage",
        "actual_minus_random_mean_pp",
        "randomization_percentile",
        "empirical_two_sided_p",
        "holm_adjusted_p",
        "significant_holm_005",
    ]

    print(
        results[columns]
        .round(4)
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    significant_count = int(
        results[
            "significant_holm_005"
        ].sum()
    )

    positive_count = int(
        (
            results[
                "actual_minus_random_mean_pp"
            ] > 0
        ).sum()
    )

    negative_count = int(
        (
            results[
                "actual_minus_random_mean_pp"
            ] < 0
        ).sum()
    )

    print("\nSUMMARY")

    print("-" * 80)

    print(
        "Total comparisons:",
        len(results),
    )

    print(
        "Positive actual-minus-random differences:",
        positive_count,
    )

    print(
        "Negative actual-minus-random differences:",
        negative_count,
    )

    print(
        "Holm-adjusted p < 0.05:",
        significant_count,
    )

    print(
        "Smallest raw p-value:",
        f"{results['empirical_two_sided_p'].min():.4f}",
    )

    print(
        "Smallest Holm-adjusted p-value:",
        f"{results['holm_adjusted_p'].min():.4f}",
    )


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
        "ATLAS V20.19 - INTERVAL RANDOMIZATION INFERENCE"
    )

    print("=" * 100)

    print("\nMethodology:")
    print("- Reuses V20.16 individual delay-count files")
    print("- Uses the 12-candle horizon")
    print("- Four predefined entry intervals")
    print("- Three thresholds")
    print("- Two approaches")
    print("- 999 randomized repeats")
    print("- Interval probabilities calculated per repeat")
    print("- Empirical two-sided randomization p-values")
    print("- Plus-one finite-sample correction")
    print("- Holm correction across 24 comparisons")
    print("- No pooling of randomized repeats")

    all_results = []

    # --------------------------------------------------------
    # PROCESS EACH THRESHOLD
    # --------------------------------------------------------

    for threshold in THRESHOLDS:

        print("\n" + "#" * 100)

        print(
            f"PROCESSING THRESHOLD: {threshold:.2f} ATR"
        )

        print("#" * 100)

        actual, randomized = load_inputs(
            threshold
        )

        verify_repeats(
            randomized
        )

        (
            actual_matrices,
            random_matrices,
        ) = build_matrices(
            actual,
            randomized,
        )

        denominators = verify_denominators(
            actual_matrices,
            random_matrices,
        )

        threshold_results = calculate_inference(
            actual_matrices,
            random_matrices,
            denominators,
            threshold,
        )

        all_results.append(
            threshold_results
        )

    # --------------------------------------------------------
    # COMBINE ALL 24 COMPARISONS
    # --------------------------------------------------------

    combined = pd.concat(
        all_results,
        ignore_index=True,
    )

    if len(combined) != EXPECTED_COMPARISONS:

        raise ValueError(
            "Combined comparison count is incorrect."
        )

    # --------------------------------------------------------
    # APPLY GLOBAL HOLM CORRECTION
    # --------------------------------------------------------

    combined = apply_holm_correction(
        combined
    )

    # --------------------------------------------------------
    # SORT OUTPUT
    # --------------------------------------------------------

    interval_order = {
        name: index
        for index, name in enumerate(
            INTERVALS.keys()
        )
    }

    combined["_interval_order"] = (
        combined["interval"].map(
            interval_order
        )
    )

    combined = combined.sort_values(
        [
            "threshold_atr",
            "approach",
            "_interval_order",
        ]
    ).drop(
        columns="_interval_order"
    ).reset_index(
        drop=True
    )

    # --------------------------------------------------------
    # SAVE OUTPUT
    # --------------------------------------------------------

    output_file = (
        OUTPUT_DIR
        / "v20_19_interval_randomization_inference.csv"
    )

    combined.to_csv(
        output_file,
        index=False,
    )

    print_results(
        combined
    )

    print("\n" + "=" * 100)

    print("V20.19 COMPLETED SUCCESSFULLY")

    print("=" * 100)

    print(
        "Output:",
        output_file,
    )


if __name__ == "__main__":
    main()