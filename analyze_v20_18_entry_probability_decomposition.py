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
    / "v20_18"
    / "entry_probability_decomposition"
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
# LOAD INPUTS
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
    # NUMERIC VALIDATION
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
    # INTEGER AND NON-NEGATIVE VALIDATION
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

    allowed = set(
        range(HORIZON + 1)
    )

    if not set(
        actual["entry_delay_category"].unique()
    ).issubset(allowed):

        raise ValueError(
            "Invalid actual entry-delay categories."
        )

    if not set(
        randomized["entry_delay_category"].unique()
    ).issubset(allowed):

        raise ValueError(
            "Invalid randomized entry-delay categories."
        )

    # --------------------------------------------------------
    # DUPLICATE VALIDATION
    # --------------------------------------------------------

    if actual.duplicated(
        [
            "horizon",
            "approach",
            "entry_delay_category",
        ]
    ).any():

        raise ValueError(
            "Duplicate actual groups."
        )

    if randomized.duplicated(
        [
            "repeat",
            "horizon",
            "approach",
            "entry_delay_category",
        ]
    ).any():

        raise ValueError(
            "Duplicate randomized groups."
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
            "Incomplete randomized repeats."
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
# CALCULATE INTERVAL PROBABILITIES
# ============================================================

def calculate_decomposition(
    actual_matrices,
    random_matrices,
    denominators,
    threshold,
):

    output_rows = []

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
        # VERIFY COMPLETE 12-CANDLE CATEGORY COUNTS
        # ----------------------------------------------------

        actual_entry_total = int(
            actual_counts[1:].sum()
        )

        actual_no_entry = int(
            actual_counts[0]
        )

        if (
            actual_entry_total
            + actual_no_entry
            != denominator
        ):

            raise ValueError(
                f"Actual category reconciliation failed: {approach}"
            )

        random_totals = (
            random_counts.sum(axis=1)
        )

        if not np.all(
            random_totals == denominator
        ):

            raise ValueError(
                f"Randomized category reconciliation failed: {approach}"
            )

        # ----------------------------------------------------
        # PROCESS EACH INTERVAL
        # ----------------------------------------------------

        interval_actual_pp = []

        interval_random_pp = []

        for interval_name, bounds in (
            INTERVALS.items()
        ):

            start, end = bounds

            actual_interval_count = int(
                actual_counts[
                    start:end + 1
                ].sum()
            )

            random_interval_counts = (
                random_counts[
                    :,
                    start:end + 1
                ].sum(axis=1)
            )

            actual_percentage = (
                actual_interval_count
                / denominator
                * 100
            )

            random_percentages = (
                random_interval_counts
                / denominator
                * 100
            )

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

            interval_actual_pp.append(
                actual_percentage
            )

            interval_random_pp.append(
                random_percentages
            )

            output_rows.append(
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
                    "random_repeats": EXPECTED_REPEATS,
                }
            )

        # ----------------------------------------------------
        # VERIFY INTERVALS RECONCILE TO 12-CANDLE ENTRY
        # ----------------------------------------------------

        actual_interval_total = sum(
            interval_actual_pp
        )

        actual_cumulative_percentage = (
            actual_entry_total
            / denominator
            * 100
        )

        if not np.isclose(
            actual_interval_total,
            actual_cumulative_percentage,
            rtol=0,
            atol=1e-10,
        ):

            raise ValueError(
                f"Actual interval reconciliation failed: {approach}"
            )

        # Randomized interval percentages must sum to
        # randomized cumulative entry percentage per repeat.

        random_interval_total = np.sum(
            np.vstack(
                interval_random_pp
            ),
            axis=0,
        )

        random_cumulative_percentage = (
            random_counts[:, 1:].sum(axis=1)
            / denominator
            * 100
        )

        if not np.allclose(
            random_interval_total,
            random_cumulative_percentage,
            rtol=0,
            atol=1e-10,
        ):

            raise ValueError(
                f"Randomized interval reconciliation failed: {approach}"
            )

    summary = pd.DataFrame(
        output_rows
    )

    print("Actual interval reconciliation: PASSED")
    print("Randomized interval reconciliation: PASSED")

    return summary


# ============================================================
# BUILD CONTRIBUTION SUMMARY
# ============================================================

def build_contribution_summary(
    summary,
):

    rows = []

    for (
        threshold,
        approach,
    ), group in summary.groupby(
        [
            "threshold_atr",
            "approach",
        ],
        observed=True,
    ):

        actual_total = float(
            group[
                "actual_interval_percentage"
            ].sum()
        )

        random_total = float(
            group[
                "random_mean_percentage"
            ].sum()
        )

        difference_total = float(
            group[
                "actual_minus_random_mean_pp"
            ].sum()
        )

        expected_difference = (
            actual_total - random_total
        )

        if not np.isclose(
            difference_total,
            expected_difference,
            rtol=0,
            atol=1e-10,
        ):

            raise ValueError(
                "Contribution summary reconciliation failed."
            )

        rows.append(
            {
                "threshold_atr": threshold,
                "horizon": HORIZON,
                "approach": approach,
                "actual_entry_by_candle_12_percentage": actual_total,
                "random_entry_by_candle_12_percentage": random_total,
                "total_entry_difference_pp": difference_total,
                "intervals_reconciled": len(group),
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# PRINT RESULTS
# ============================================================

def print_results(
    summary,
    contribution_summary,
    threshold,
):

    print("\n" + "=" * 110)

    print(
        f"V20.18 ENTRY PROBABILITY DECOMPOSITION | "
        f"{threshold:.2f} ATR"
    )

    print("=" * 110)

    for approach in APPROACHES:

        print("\nApproach:", approach)

        group = summary[
            (summary["threshold_atr"] == threshold)
            & (summary["approach"] == approach)
        ]

        columns = [
            "interval",
            "actual_interval_percentage",
            "random_mean_percentage",
            "actual_minus_random_mean_pp",
            "random_p05_percentage",
            "random_p95_percentage",
        ]

        print(
            group[columns]
            .round(4)
            .to_string(index=False)
        )

    print("\n12-CANDLE RECONCILIATION")

    print(
        contribution_summary[
            contribution_summary["threshold_atr"] == threshold
        ]
        .round(4)
        .to_string(index=False)
    )


# ============================================================
# PROCESS ONE THRESHOLD
# ============================================================

def process_threshold(threshold):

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

    summary = calculate_decomposition(
        actual_matrices,
        random_matrices,
        denominators,
        threshold,
    )

    contribution_summary = (
        build_contribution_summary(
            summary
        )
    )

    print_results(
        summary,
        contribution_summary,
        threshold,
    )

    # --------------------------------------------------------
    # SAVE OUTPUTS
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

    summary_file = (
        threshold_dir
        / f"v20_18_interval_decomposition_{threshold_code:03d}.csv"
    )

    contribution_file = (
        threshold_dir
        / f"v20_18_total_contribution_{threshold_code:03d}.csv"
    )

    summary.to_csv(
        summary_file,
        index=False,
    )

    contribution_summary.to_csv(
        contribution_file,
        index=False,
    )

    print("\nSaved:")
    print(summary_file)
    print(contribution_file)

    return (
        summary,
        contribution_summary,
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
        "ATLAS V20.18 - ENTRY PROBABILITY GAP DECOMPOSITION"
    )

    print("=" * 100)

    print("\nMethodology:")
    print("- Reuses V20.16 individual delay-count files")
    print("- Uses the 12-candle horizon")
    print("- Separates entries into four time intervals")
    print("- Candle 1")
    print("- Candles 2-3")
    print("- Candles 4-6")
    print("- Candles 7-12")
    print("- Randomized interval rates calculated per repeat")
    print("- 999 randomized repeats")
    print("- Actual and randomized interval reconciliation")

    all_summaries = []

    all_contributions = []

    for threshold in THRESHOLDS:

        summary, contribution = (
            process_threshold(
                threshold
            )
        )

        all_summaries.append(
            summary
        )

        all_contributions.append(
            contribution
        )

    combined = pd.concat(
        all_summaries,
        ignore_index=True,
    )

    combined_contributions = pd.concat(
        all_contributions,
        ignore_index=True,
    )

    combined_file = (
        OUTPUT_DIR
        / "v20_18_combined_interval_decomposition.csv"
    )

    contribution_file = (
        OUTPUT_DIR
        / "v20_18_combined_total_contribution.csv"
    )

    combined.to_csv(
        combined_file,
        index=False,
    )

    combined_contributions.to_csv(
        contribution_file,
        index=False,
    )

    print("\n" + "=" * 100)

    print("V20.18 COMPLETED")

    print("=" * 100)

    print(
        "Interval summary rows:",
        len(combined),
    )

    print(
        "Contribution summary rows:",
        len(combined_contributions),
    )

    print("\nCombined interval output:")
    print(combined_file)

    print("\nCombined contribution output:")
    print(contribution_file)

    print("\nAll thresholds processed successfully.")


if __name__ == "__main__":
    main()