from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data/processed/v19")

INPUT_FILE = (
    BASE_DIR / "audit_chronological_blocks_v19.csv"
)

OUTPUT_SUMMARY = (
    BASE_DIR / "temporal_robustness_summary_v19.csv"
)

OUTPUT_PERIODS = (
    BASE_DIR / "temporal_robustness_periods_v19.csv"
)

OUTPUT_ROLLING = (
    BASE_DIR / "temporal_robustness_rolling_v19.csv"
)

OUTPUT_LEAVE_ONE_OUT = (
    BASE_DIR / "temporal_robustness_leave_one_out_v19.csv"
)

OUTPUT_MANIFEST = (
    BASE_DIR / "temporal_robustness_manifest_v19.json"
)


HORIZONS = [3, 6, 12]

APPROACHES = [
    "From Above",
    "From Below",
]

EXPECTED_BLOCKS = 29

ROLLING_WINDOW_LENGTHS = [5, 10]


# ============================================================
# LOAD INPUT
# ============================================================

def load_input():

    print("Loading chronological block audit...")

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Required input file not found: {INPUT_FILE}"
        )

    data = pd.read_csv(INPUT_FILE)

    required_columns = [
        "horizon",
        "approach",
        "time_block",
        "actual_observations",
        "actual_entry_rate_pct",
        "random_entry_rate_mean_pct",
        "difference_pp",
    ]

    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing:

        raise ValueError(
            f"Missing required columns: {missing}"
        )

    print("Input rows:", len(data))

    return data


# ============================================================
# VALIDATE INPUT
# ============================================================

def validate_input(data):

    print("\nVALIDATING TEMPORAL INPUT")
    print("=" * 75)

    data = data.copy()

    numeric_columns = [
        "horizon",
        "time_block",
        "actual_observations",
        "actual_entry_rate_pct",
        "random_entry_rate_mean_pct",
        "difference_pp",
    ]

    for column in numeric_columns:

        data[column] = pd.to_numeric(
            data[column],
            errors="raise",
        )

        values = data[column].to_numpy(
            dtype=float
        )

        if not np.isfinite(values).all():

            raise ValueError(
                f"Non-finite values in {column}."
            )

    for column in [
        "horizon",
        "time_block",
        "actual_observations",
    ]:

        if not np.all(
            data[column]
            == data[column].astype(int)
        ):

            raise ValueError(
                f"Non-integer values in {column}."
            )

        data[column] = data[column].astype(int)

    if set(data["horizon"].unique()) != set(HORIZONS):

        raise ValueError(
            "Unexpected horizons."
        )

    if set(data["approach"].unique()) != set(APPROACHES):

        raise ValueError(
            "Unexpected approaches."
        )

    if (data["actual_observations"] <= 0).any():

        raise ValueError(
            "Non-positive observation population."
        )

    expected_blocks = set(
        range(EXPECTED_BLOCKS)
    )

    if set(data["time_block"].unique()) != expected_blocks:

        raise ValueError(
            "Unexpected time-block identifiers."
        )

    if data.duplicated(
        [
            "horizon",
            "approach",
            "time_block",
        ]
    ).any():

        raise ValueError(
            "Duplicate horizon/approach/time-block rows."
        )

    expected_rows = (
        len(HORIZONS)
        * len(APPROACHES)
        * EXPECTED_BLOCKS
    )

    if len(data) != expected_rows:

        raise ValueError(
            f"Expected {expected_rows} rows, "
            f"found {len(data)}."
        )

    for horizon in HORIZONS:

        for approach in APPROACHES:

            subset = data[
                (data["horizon"] == horizon)
                & (data["approach"] == approach)
            ]

            observed_blocks = set(
                subset["time_block"].unique()
            )

            if observed_blocks != expected_blocks:

                raise ValueError(
                    f"Incomplete block coverage: "
                    f"horizon={horizon}, "
                    f"approach={approach}."
                )

            subset = subset.sort_values(
                "time_block"
            )

            calculated_difference = (
                subset["actual_entry_rate_pct"]
                - subset["random_entry_rate_mean_pct"]
            )

            if not np.allclose(
                calculated_difference,
                subset["difference_pp"],
                atol=1e-6,
            ):

                raise ValueError(
                    "Difference calculation mismatch."
                )

    print("Required columns: PASSED")
    print("Numeric integrity: PASSED")
    print("Horizon coverage: PASSED")
    print("Approach coverage: PASSED")
    print("Time-block coverage: PASSED")
    print("Aggregation uniqueness: PASSED")
    print("Difference consistency: PASSED")

    print("\nTEMPORAL INPUT VALIDATION PASSED")

    return data


# ============================================================
# WEIGHTED AGGREGATE DIFFERENCE
# ============================================================

def calculate_weighted_difference(subset):

    observations = subset[
        "actual_observations"
    ].to_numpy(dtype=float)

    actual_rates = subset[
        "actual_entry_rate_pct"
    ].to_numpy(dtype=float)

    random_rates = subset[
        "random_entry_rate_mean_pct"
    ].to_numpy(dtype=float)

    total_observations = observations.sum()

    if total_observations <= 0:

        raise ValueError(
            "Invalid total observation population."
        )

    actual_successes = np.sum(
        observations * actual_rates / 100
    )

    random_successes = np.sum(
        observations * random_rates / 100
    )

    actual_rate = (
        actual_successes
        / total_observations
        * 100
    )

    random_rate = (
        random_successes
        / total_observations
        * 100
    )

    return {
        "blocks": len(subset),
        "observations": int(total_observations),
        "actual_entry_rate_pct": actual_rate,
        "random_entry_rate_pct": random_rate,
        "difference_pp": actual_rate - random_rate,
    }


# ============================================================
# FULL PERIOD SUMMARY
# ============================================================

def build_full_summary(data):

    print("\nBUILDING FULL-PERIOD SUMMARY")
    print("=" * 75)

    rows = []

    for horizon in HORIZONS:

        for approach in APPROACHES:

            subset = data[
                (data["horizon"] == horizon)
                & (data["approach"] == approach)
            ].sort_values("time_block")

            result = calculate_weighted_difference(
                subset
            )

            differences = subset[
                "difference_pp"
            ].to_numpy(dtype=float)

            negative = int(
                np.sum(differences < 0)
            )

            positive = int(
                np.sum(differences > 0)
            )

            zero = int(
                np.sum(differences == 0)
            )

            rows.append({
                "horizon": horizon,
                "approach": approach,
                **result,
                "negative_blocks": negative,
                "positive_blocks": positive,
                "zero_blocks": zero,
                "negative_block_pct": (
                    negative / len(differences) * 100
                ),
                "mean_block_difference_pp": np.mean(
                    differences
                ),
                "median_block_difference_pp": np.median(
                    differences
                ),
                "minimum_block_difference_pp": np.min(
                    differences
                ),
                "maximum_block_difference_pp": np.max(
                    differences
                ),
            })

    summary = pd.DataFrame(rows)

    print(
        summary.round(4).to_string(
            index=False
        )
    )

    return summary


# ============================================================
# EARLY / MIDDLE / LATE PERIODS
# ============================================================

def build_period_analysis(data):

    print("\nANALYZING EARLY, MIDDLE AND LATE PERIODS")
    print("=" * 75)

    # 29 blocks divided into three consecutive periods.
    #
    # Early:  0-9
    # Middle: 10-18
    # Late:   19-28

    periods = {
        "Early": list(range(0, 10)),
        "Middle": list(range(10, 19)),
        "Late": list(range(19, 29)),
    }

    rows = []

    for horizon in HORIZONS:

        for approach in APPROACHES:

            subset = data[
                (data["horizon"] == horizon)
                & (data["approach"] == approach)
            ]

            for period_name, block_ids in periods.items():

                period_data = subset[
                    subset["time_block"].isin(
                        block_ids
                    )
                ].sort_values("time_block")

                result = calculate_weighted_difference(
                    period_data
                )

                differences = period_data[
                    "difference_pp"
                ].to_numpy(dtype=float)

                rows.append({
                    "horizon": horizon,
                    "approach": approach,
                    "period": period_name,
                    "first_block": min(block_ids),
                    "last_block": max(block_ids),
                    **result,
                    "negative_blocks": int(
                        np.sum(differences < 0)
                    ),
                    "positive_blocks": int(
                        np.sum(differences > 0)
                    ),
                    "negative_block_pct": (
                        np.mean(differences < 0) * 100
                    ),
                    "mean_block_difference_pp": np.mean(
                        differences
                    ),
                })

    result = pd.DataFrame(rows)

    print(
        result.round(4).to_string(
            index=False
        )
    )

    return result


# ============================================================
# FIRST HALF VS SECOND HALF
# ============================================================

def build_half_analysis(data):

    print("\nANALYZING FIRST HALF VS SECOND HALF")
    print("=" * 75)

    halves = {
        "First Half": list(range(0, 14)),
        "Second Half": list(range(14, 29)),
    }

    rows = []

    for horizon in HORIZONS:

        for approach in APPROACHES:

            subset = data[
                (data["horizon"] == horizon)
                & (data["approach"] == approach)
            ]

            for half_name, block_ids in halves.items():

                half_data = subset[
                    subset["time_block"].isin(
                        block_ids
                    )
                ].sort_values("time_block")

                result = calculate_weighted_difference(
                    half_data
                )

                rows.append({
                    "horizon": horizon,
                    "approach": approach,
                    "half": half_name,
                    "first_block": min(block_ids),
                    "last_block": max(block_ids),
                    **result,
                })

    return pd.DataFrame(rows)


# ============================================================
# ROLLING WINDOW ANALYSIS
# ============================================================

def build_rolling_analysis(data):

    print("\nANALYZING ROLLING WINDOWS")
    print("=" * 75)

    rows = []

    for horizon in HORIZONS:

        for approach in APPROACHES:

            subset = data[
                (data["horizon"] == horizon)
                & (data["approach"] == approach)
            ].sort_values("time_block")

            for window_length in ROLLING_WINDOW_LENGTHS:

                for start in range(
                    0,
                    EXPECTED_BLOCKS - window_length + 1,
                ):

                    end = (
                        start + window_length - 1
                    )

                    window_data = subset[
                        subset["time_block"].between(
                            start,
                            end,
                        )
                    ]

                    if len(window_data) != window_length:

                        raise ValueError(
                            "Incomplete rolling window."
                        )

                    result = calculate_weighted_difference(
                        window_data
                    )

                    differences = window_data[
                        "difference_pp"
                    ].to_numpy(dtype=float)

                    rows.append({
                        "horizon": horizon,
                        "approach": approach,
                        "window_length": window_length,
                        "first_block": start,
                        "last_block": end,
                        **result,
                        "negative_blocks": int(
                            np.sum(differences < 0)
                        ),
                        "positive_blocks": int(
                            np.sum(differences > 0)
                        ),
                        "all_blocks_negative": bool(
                            np.all(differences < 0)
                        ),
                        "window_difference_negative": bool(
                            result["difference_pp"] < 0
                        ),
                    })

    result = pd.DataFrame(rows)

    for horizon in HORIZONS:

        for approach in APPROACHES:

            subset = result[
                (result["horizon"] == horizon)
                & (result["approach"] == approach)
            ]

            for window_length in ROLLING_WINDOW_LENGTHS:

                current = subset[
                    subset["window_length"] == window_length
                ]

                negative_windows = int(
                    current[
                        "window_difference_negative"
                    ].sum()
                )

                total_windows = len(current)

                negative_pct = (
                    negative_windows
                    / total_windows
                    * 100
                )

                print(
                    f"Horizon {horizon:2} | "
                    f"{approach:10} | "
                    f"Window {window_length:2} | "
                    f"Negative windows: "
                    f"{negative_windows}/{total_windows} "
                    f"({negative_pct:.1f}%)"
                )

    return result


# ============================================================
# LEAVE-ONE-BLOCK-OUT ANALYSIS
# ============================================================

def build_leave_one_out_analysis(data):

    print("\nRUNNING LEAVE-ONE-BLOCK-OUT ANALYSIS")
    print("=" * 75)

    rows = []

    for horizon in HORIZONS:

        for approach in APPROACHES:

            subset = data[
                (data["horizon"] == horizon)
                & (data["approach"] == approach)
            ].sort_values("time_block")

            full_result = calculate_weighted_difference(
                subset
            )

            full_difference = full_result[
                "difference_pp"
            ]

            for block in range(EXPECTED_BLOCKS):

                reduced = subset[
                    subset["time_block"] != block
                ]

                reduced_result = calculate_weighted_difference(
                    reduced
                )

                reduced_difference = reduced_result[
                    "difference_pp"
                ]

                change = (
                    reduced_difference
                    - full_difference
                )

                rows.append({
                    "horizon": horizon,
                    "approach": approach,
                    "removed_block": block,
                    "full_period_difference_pp": (
                        full_difference
                    ),
                    "leave_one_out_difference_pp": (
                        reduced_difference
                    ),
                    "change_after_removal_pp": change,
                    "direction_changed": bool(
                        np.sign(full_difference)
                        != np.sign(reduced_difference)
                    ),
                })

    result = pd.DataFrame(rows)

    for horizon in HORIZONS:

        for approach in APPROACHES:

            subset = result[
                (result["horizon"] == horizon)
                & (result["approach"] == approach)
            ]

            direction_changes = int(
                subset["direction_changed"].sum()
            )

            maximum_change = float(
                subset[
                    "change_after_removal_pp"
                ].abs().max()
            )

            print(
                f"Horizon {horizon:2} | "
                f"{approach:10} | "
                f"Direction changes: "
                f"{direction_changes:2} | "
                f"Maximum absolute change: "
                f"{maximum_change:.4f} pp"
            )

    return result


# ============================================================
# SAVE MANIFEST
# ============================================================

def save_manifest(
    summary,
    periods,
    rolling,
    leave_one_out,
):

    manifest = {
        "project": "ATLAS V19",
        "stage": "Temporal robustness analysis",
        "input_file": str(INPUT_FILE),
        "time_blocks": EXPECTED_BLOCKS,
        "horizons": HORIZONS,
        "approaches": APPROACHES,

        "period_analysis": {
            "early": "Blocks 0-9",
            "middle": "Blocks 10-18",
            "late": "Blocks 19-28",
            "first_half": "Blocks 0-13",
            "second_half": "Blocks 14-28",
            "method": (
                "Observation-weighted pooled entry-rate differences."
            ),
        },

        "rolling_analysis": {
            "window_lengths": ROLLING_WINDOW_LENGTHS,
            "method": (
                "Consecutive non-circular chronological windows."
            ),
        },

        "leave_one_out_analysis": {
            "method": (
                "Recalculate the observation-weighted "
                "difference after removing each block individually."
            ),
        },

        "interpretation_limits": [
            "All temporal analyses are descriptive.",
            "No chronological independence assumption is made.",
            "Rolling windows overlap and are not independent tests.",
            "Leave-one-block-out analysis measures sensitivity, not significance.",
            "Early, middle and late periods are descriptive subdivisions of one validation period.",
            "This analysis does not establish profitability.",
        ],

        "output_rows": {
            "summary": len(summary),
            "periods": len(periods),
            "rolling": len(rolling),
            "leave_one_out": len(leave_one_out),
        },
    }

    with open(
        OUTPUT_MANIFEST,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 90)
    print("ATLAS V19 - TEMPORAL ROBUSTNESS ANALYSIS")
    print("=" * 90)

    data = load_input()

    data = validate_input(data)

    summary = build_full_summary(data)

    periods = build_period_analysis(data)

    halves = build_half_analysis(data)

    rolling = build_rolling_analysis(data)

    leave_one_out = build_leave_one_out_analysis(data)

    # Add first-half and second-half comparisons
    # to the period output.

    halves = halves.rename(
        columns={
            "half": "period",
        }
    )

    periods = pd.concat(
        [
            periods,
            halves,
        ],
        ignore_index=True,
    )

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    summary.to_csv(
        OUTPUT_SUMMARY,
        index=False,
    )

    periods.to_csv(
        OUTPUT_PERIODS,
        index=False,
    )

    rolling.to_csv(
        OUTPUT_ROLLING,
        index=False,
    )

    leave_one_out.to_csv(
        OUTPUT_LEAVE_ONE_OUT,
        index=False,
    )

    save_manifest(
        summary,
        periods,
        rolling,
        leave_one_out,
    )

    # --------------------------------------------------------
    # OUTPUT SUMMARY
    # --------------------------------------------------------

    print("\nOUTPUT FILES")
    print("=" * 75)

    print(OUTPUT_SUMMARY)
    print(OUTPUT_PERIODS)
    print(OUTPUT_ROLLING)
    print(OUTPUT_LEAVE_ONE_OUT)
    print(OUTPUT_MANIFEST)

    print(
        "\nV19 TEMPORAL ROBUSTNESS ANALYSIS COMPLETED."
    )


if __name__ == "__main__":
    main()