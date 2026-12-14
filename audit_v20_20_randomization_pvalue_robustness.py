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

V20_19_FILE = (
    BASE_DIR
    / "v20_19"
    / "interval_randomization_inference"
    / "v20_19_interval_randomization_inference.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "v20_20"
    / "randomization_pvalue_robustness"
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

ALPHA = 0.05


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
# LOAD V20.19 RESULTS
# ============================================================

def load_v20_19_results():

    if not V20_19_FILE.exists():

        raise FileNotFoundError(
            V20_19_FILE
        )

    previous = pd.read_csv(
        V20_19_FILE
    )

    required = [
        "threshold_atr",
        "approach",
        "interval",
        "actual_interval_percentage",
        "random_mean_percentage",
        "empirical_two_sided_p",
        "holm_adjusted_p",
    ]

    for column in required:

        if column not in previous.columns:

            raise ValueError(
                f"Missing V20.19 column: {column}"
            )

    if len(previous) != EXPECTED_COMPARISONS:

        raise ValueError(
            "V20.19 comparison count is incorrect."
        )

    keys = [
        "threshold_atr",
        "approach",
        "interval",
    ]

    if previous.duplicated(keys).any():

        raise ValueError(
            "Duplicate V20.19 comparisons."
        )

    print(
        "V20.19 comparisons loaded:",
        len(previous),
    )

    return previous


# ============================================================
# LOAD AND VALIDATE V20.16 INPUTS
# ============================================================

def load_inputs(threshold):

    actual_file, random_file = (
        get_input_files(threshold)
    )

    print("\nLoading:", actual_file)
    print("Loading:", random_file)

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
                f"Invalid actual matrix: {approach}"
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
                f"Invalid denominator: {approach}"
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
# CALCULATE EMPIRICAL TAIL PROBABILITIES
# ============================================================

def calculate_tail_probabilities(
    actual_value,
    randomized_values,
):

    number_repeats = len(
        randomized_values
    )

    # --------------------------------------------------------
    # LOWER TAIL
    # --------------------------------------------------------

    lower_count = int(
        np.sum(
            randomized_values
            <= actual_value + 1e-12
        )
    )

    lower_p = (
        lower_count + 1
    ) / (
        number_repeats + 1
    )

    # --------------------------------------------------------
    # UPPER TAIL
    # --------------------------------------------------------

    upper_count = int(
        np.sum(
            randomized_values
            >= actual_value - 1e-12
        )
    )

    upper_p = (
        upper_count + 1
    ) / (
        number_repeats + 1
    )

    # --------------------------------------------------------
    # EQUAL-TAIL TWO-SIDED P-VALUE
    # --------------------------------------------------------

    two_sided_p = min(
        1.0,
        2.0 * min(
            lower_p,
            upper_p,
        ),
    )

    return {
        "lower_count": lower_count,
        "upper_count": upper_count,
        "lower_p": lower_p,
        "upper_p": upper_p,
        "two_sided_p": two_sided_p,
    }


# ============================================================
# V20.19-STYLE ABSOLUTE-DEVIATION P-VALUE
# ============================================================

def calculate_absolute_deviation_p(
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
# HOLM ADJUSTMENT
# ============================================================

def holm_adjust(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    number_tests = len(
        p_values
    )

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
# CALCULATE ALL 24 COMPARISONS
# ============================================================

def calculate_results(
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
            # DISTRIBUTION SUMMARY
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

            difference = (
                actual_percentage
                - random_mean
            )

            # ------------------------------------------------
            # EMPIRICAL TAIL PROBABILITIES
            # ------------------------------------------------

            tails = calculate_tail_probabilities(
                actual_percentage,
                random_percentages,
            )

            # ------------------------------------------------
            # V20.19 ABSOLUTE-DEVIATION METHOD
            # ------------------------------------------------

            (
                old_p,
                verified_mean,
                actual_deviation,
                old_extreme_count,
            ) = calculate_absolute_deviation_p(
                actual_percentage,
                random_percentages,
            )

            if not np.isclose(
                random_mean,
                verified_mean,
                atol=1e-12,
                rtol=0,
            ):

                raise ValueError(
                    "Randomized mean mismatch."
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
                    "lower_tail_extreme_count": tails["lower_count"],
                    "upper_tail_extreme_count": tails["upper_count"],
                    "lower_tail_p": tails["lower_p"],
                    "upper_tail_p": tails["upper_p"],
                    "equal_tail_two_sided_p": tails["two_sided_p"],
                    "v20_19_absolute_deviation_p_recalculated": old_p,
                    "v20_19_absolute_deviation_extreme_count": old_extreme_count,
                    "actual_absolute_deviation_pp": actual_deviation,
                    "random_repeats": EXPECTED_REPEATS,
                }
            )

    results = pd.DataFrame(rows)

    if len(results) != (
        len(APPROACHES)
        * len(INTERVALS)
    ):

        raise ValueError(
            "Incorrect threshold comparison count."
        )

    print(
        "Threshold comparisons calculated:",
        len(results),
    )

    return results


# ============================================================
# APPLY TWO HOLM CORRECTIONS
# ============================================================

def apply_holm_corrections(results):

    results = results.copy()

    results["holm_equal_tail_p"] = (
        holm_adjust(
            results[
                "equal_tail_two_sided_p"
            ].to_numpy()
        )
    )

    results["holm_absolute_deviation_p"] = (
        holm_adjust(
            results[
                "v20_19_absolute_deviation_p_recalculated"
            ].to_numpy()
        )
    )

    results["equal_tail_significant_005"] = (
        results["holm_equal_tail_p"] < ALPHA
    )

    results["absolute_deviation_significant_005"] = (
        results["holm_absolute_deviation_p"] < ALPHA
    )

    return results


# ============================================================
# RECONCILE WITH SAVED V20.19 OUTPUT
# ============================================================

def reconcile_v20_19(
    results,
    previous,
):

    keys = [
        "threshold_atr",
        "approach",
        "interval",
    ]

    comparison = results.merge(
        previous[
            keys
            + [
                "empirical_two_sided_p",
                "holm_adjusted_p",
            ]
        ],
        on=keys,
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not (
        comparison["_merge"] == "both"
    ).all():

        raise ValueError(
            "Could not match every V20.19 comparison."
        )

    comparison = comparison.drop(
        columns="_merge"
    )

    comparison[
        "v20_19_raw_p_reconciliation_error"
    ] = (
        comparison[
            "v20_19_absolute_deviation_p_recalculated"
        ]
        - comparison[
            "empirical_two_sided_p"
        ]
    )

    comparison[
        "v20_19_holm_reconciliation_error"
    ] = (
        comparison[
            "holm_absolute_deviation_p"
        ]
        - comparison[
            "holm_adjusted_p"
        ]
    )

    raw_error = float(
        comparison[
            "v20_19_raw_p_reconciliation_error"
        ].abs().max()
    )

    holm_error = float(
        comparison[
            "v20_19_holm_reconciliation_error"
        ].abs().max()
    )

    if raw_error > 1e-12:

        raise ValueError(
            "V20.19 raw p-value reconciliation failed."
        )

    if holm_error > 1e-12:

        raise ValueError(
            "V20.19 Holm p-value reconciliation failed."
        )

    print(
        "V20.19 raw p-value maximum error:",
        f"{raw_error:.12g}",
    )

    print(
        "V20.19 Holm maximum error:",
        f"{holm_error:.12g}",
    )

    print(
        "V20.19 reconciliation: PASSED"
    )

    return comparison


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_results(results):

    print("\n" + "=" * 150)

    print(
        "V20.20 - TWO-SIDED RANDOMIZATION P-VALUE ROBUSTNESS"
    )

    print("=" * 150)

    columns = [
        "threshold_atr",
        "approach",
        "interval",
        "actual_minus_random_mean_pp",
        "lower_tail_p",
        "upper_tail_p",
        "v20_19_absolute_deviation_p_recalculated",
        "equal_tail_two_sided_p",
        "holm_absolute_deviation_p",
        "holm_equal_tail_p",
        "absolute_deviation_significant_005",
        "equal_tail_significant_005",
    ]

    print(
        results[columns]
        .round(4)
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # SIGNIFICANCE SUMMARY
    # --------------------------------------------------------

    old_significant = int(
        results[
            "absolute_deviation_significant_005"
        ].sum()
    )

    new_significant = int(
        results[
            "equal_tail_significant_005"
        ].sum()
    )

    overlap = int(
        (
            results[
                "absolute_deviation_significant_005"
            ]
            & results[
                "equal_tail_significant_005"
            ]
        ).sum()
    )

    print("\nSIGNIFICANCE COMPARISON")

    print("-" * 90)

    print(
        "V20.19 absolute-deviation significant:",
        old_significant,
    )

    print(
        "V20.20 equal-tail significant:",
        new_significant,
    )

    print(
        "Significant under both methods:",
        overlap,
    )

    # --------------------------------------------------------
    # FIND METHOD DISAGREEMENTS
    # --------------------------------------------------------

    disagreements = results[
        results[
            "absolute_deviation_significant_005"
        ]
        !=
        results[
            "equal_tail_significant_005"
        ]
    ]

    print(
        "Method disagreements:",
        len(disagreements),
    )

    if not disagreements.empty:

        print("\nDISAGREEMENTS")

        print(
            disagreements[
                [
                    "threshold_atr",
                    "approach",
                    "interval",
                    "holm_absolute_deviation_p",
                    "holm_equal_tail_p",
                ]
            ]
            .round(4)
            .to_string(index=False)
        )

    # --------------------------------------------------------
    # TARGET COMPARISON
    # --------------------------------------------------------

    target = results[
        (results["threshold_atr"] == 0.35)
        & (results["approach"] == "From Below")
        & (results["interval"] == "Candle 1")
    ]

    if len(target) != 1:

        raise ValueError(
            "Target comparison missing."
        )

    target_row = target.iloc[0]

    print("\nTARGET FINDING")

    print("-" * 90)

    print(
        "0.35 ATR | From Below | Candle 1"
    )

    print(
        "Actual difference:",
        f"{target_row['actual_minus_random_mean_pp']:.4f} pp",
    )

    print(
        "V20.19 absolute-deviation raw p:",
        f"{target_row['v20_19_absolute_deviation_p_recalculated']:.4f}",
    )

    print(
        "V20.19 absolute-deviation Holm p:",
        f"{target_row['holm_absolute_deviation_p']:.4f}",
    )

    print(
        "V20.20 lower-tail p:",
        f"{target_row['lower_tail_p']:.4f}",
    )

    print(
        "V20.20 upper-tail p:",
        f"{target_row['upper_tail_p']:.4f}",
    )

    print(
        "V20.20 equal-tail raw p:",
        f"{target_row['equal_tail_two_sided_p']:.4f}",
    )

    print(
        "V20.20 equal-tail Holm p:",
        f"{target_row['holm_equal_tail_p']:.4f}",
    )

    print(
        "Significant under V20.19:",
        bool(
            target_row[
                "absolute_deviation_significant_005"
            ]
        ),
    )

    print(
        "Significant under V20.20:",
        bool(
            target_row[
                "equal_tail_significant_005"
            ]
        ),
    )


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 110)

    print(
        "ATLAS V20.20 - RANDOMIZATION P-VALUE ROBUSTNESS AUDIT"
    )

    print("=" * 110)

    print("\nMethodology:")
    print("- Reuses V20.16 delay-count files")
    print("- Recalculates all 24 interval comparisons")
    print("- Calculates lower-tail empirical probabilities")
    print("- Calculates upper-tail empirical probabilities")
    print("- Calculates equal-tail two-sided p-values")
    print("- Recalculates V20.19 absolute-deviation p-values")
    print("- Applies separate Holm corrections")
    print("- Reconciles V20.19 saved results")
    print("- Plus-one finite-sample correction")
    print("- 999 randomized repeats")

    previous = load_v20_19_results()

    all_results = []

    # --------------------------------------------------------
    # PROCESS THRESHOLDS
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

        threshold_results = calculate_results(
            actual_matrices,
            random_matrices,
            denominators,
            threshold,
        )

        all_results.append(
            threshold_results
        )

    # --------------------------------------------------------
    # COMBINE ALL COMPARISONS
    # --------------------------------------------------------

    combined = pd.concat(
        all_results,
        ignore_index=True,
    )

    if len(combined) != EXPECTED_COMPARISONS:

        raise ValueError(
            "Combined comparison count is incorrect."
        )

    keys = [
        "threshold_atr",
        "approach",
        "interval",
    ]

    if combined.duplicated(keys).any():

        raise ValueError(
            "Duplicate combined comparisons."
        )

    # --------------------------------------------------------
    # APPLY HOLM CORRECTIONS
    # --------------------------------------------------------

    combined = apply_holm_corrections(
        combined
    )

    # --------------------------------------------------------
    # RECONCILE V20.19
    # --------------------------------------------------------

    combined = reconcile_v20_19(
        combined,
        previous,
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
    # SAVE DETAILED RESULTS
    # --------------------------------------------------------

    detailed_file = (
        OUTPUT_DIR
        / "v20_20_pvalue_robustness_detailed.csv"
    )

    combined.to_csv(
        detailed_file,
        index=False,
    )

    # --------------------------------------------------------
    # SAVE COMPACT COMPARISON
    # --------------------------------------------------------

    compact_columns = [
        "threshold_atr",
        "approach",
        "interval",
        "actual_minus_random_mean_pp",
        "lower_tail_p",
        "upper_tail_p",
        "v20_19_absolute_deviation_p_recalculated",
        "equal_tail_two_sided_p",
        "holm_absolute_deviation_p",
        "holm_equal_tail_p",
        "absolute_deviation_significant_005",
        "equal_tail_significant_005",
    ]

    compact = combined[
        compact_columns
    ].copy()

    compact_file = (
        OUTPUT_DIR
        / "v20_20_pvalue_robustness_comparison.csv"
    )

    compact.to_csv(
        compact_file,
        index=False,
    )

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print_results(
        combined
    )

    print("\n" + "=" * 110)

    print("V20.20 COMPLETED SUCCESSFULLY")

    print("=" * 110)

    print(
        "Total comparisons:",
        len(combined),
    )

    print("\nDetailed output:")
    print(detailed_file)

    print("\nCompact comparison:")
    print(compact_file)


if __name__ == "__main__":
    main()