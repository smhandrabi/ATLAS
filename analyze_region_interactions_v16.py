from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "data/processed/region_random_controls_v15.csv"
)

OUTPUT_DIR = Path("data/processed")

BLOCK_OUTPUT = OUTPUT_DIR / "region_block_consistency_v16.csv"
VOLATILITY_OUTPUT = OUTPUT_DIR / "region_volatility_consistency_v16.csv"
SUMMARY_OUTPUT = OUTPUT_DIR / "region_consistency_summary_v16.csv"

HORIZONS = [3, 6, 12]

ACTUAL_LABEL = "Original Region"
CONTROL_LABEL = "Random Control"


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("Loading V15 randomization results...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "interval_type",
        "repeat",
        "time_block",
        "volatility_bin",
        "approach",
        "horizon",
        "entered"
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["horizon"] = pd.to_numeric(
        df["horizon"],
        errors="coerce"
    )

    df["time_block"] = pd.to_numeric(
        df["time_block"],
        errors="coerce"
    )

    df["volatility_bin"] = pd.to_numeric(
        df["volatility_bin"],
        errors="coerce"
    )

    df["entered"] = pd.to_numeric(
        df["entered"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "time_block",
            "volatility_bin",
            "horizon",
            "entered"
        ]
    ).copy()

    df["time_block"] = df["time_block"].astype(int)
    df["volatility_bin"] = df["volatility_bin"].astype(int)
    df["horizon"] = df["horizon"].astype(int)

    df["entered"] = df["entered"].astype(int)

    print(f"Total observations: {len(df):,}")

    print("\nInterval types:")
    print(df["interval_type"].value_counts())

    print("\nTime blocks:")
    print(df["time_block"].nunique())

    print("\nRandomization repeats:")
    print(
        df.loc[
            df["interval_type"] == CONTROL_LABEL,
            "repeat"
        ].nunique()
    )

    return df


# ============================================================
# CALCULATE ENTRY RATES
# ============================================================

def calculate_rates(df, grouping_columns):

    """
    Calculate entry rate separately for each group.

    For random controls, calculate the rate separately
    for every randomization repeat.
    """

    grouped = (
        df.groupby(
            grouping_columns,
            observed=True
        )
        .agg(
            observations=("entered", "size"),
            entries=("entered", "sum")
        )
        .reset_index()
    )

    grouped["entry_rate"] = (
        grouped["entries"]
        / grouped["observations"]
        * 100
    )

    return grouped


# ============================================================
# SUMMARIZE RANDOMIZATION DISTRIBUTION
# ============================================================

def summarize_random_controls(
    random_rates,
    grouping_columns
):

    """
    Summarize the distribution across randomization repeats.
    """

    summary = (
        random_rates.groupby(
            grouping_columns,
            observed=True
        )
        .agg(
            random_entry_mean=("entry_rate", "mean"),
            random_entry_std=("entry_rate", "std"),
            random_entry_q05=(
                "entry_rate",
                lambda x: x.quantile(0.05)
            ),
            random_entry_median=("entry_rate", "median"),
            random_entry_q95=(
                "entry_rate",
                lambda x: x.quantile(0.95)
            ),
            random_repeats=("entry_rate", "count")
        )
        .reset_index()
    )

    return summary


# ============================================================
# BUILD ACTUAL VS RANDOM COMPARISON
# ============================================================

def build_comparison(
    df,
    grouping_columns
):

    actual = df[
        df["interval_type"] == ACTUAL_LABEL
    ].copy()

    random = df[
        df["interval_type"] == CONTROL_LABEL
    ].copy()

    actual_rates = calculate_rates(
        actual,
        grouping_columns
    )

    random_rates = calculate_rates(
        random,
        ["repeat"] + grouping_columns
    )

    random_summary = summarize_random_controls(
        random_rates,
        grouping_columns
    )

    comparison = actual_rates.merge(
        random_summary,
        on=grouping_columns,
        how="inner"
    )

    comparison["entry_rate_difference"] = (
        comparison["entry_rate"]
        - comparison["random_entry_mean"]
    )

    comparison["actual_below_random"] = (
        comparison["entry_rate_difference"] < 0
    )

    comparison["actual_below_random_q05"] = (
        comparison["entry_rate"]
        < comparison["random_entry_q05"]
    )

    return comparison


# ============================================================
# TIME-BLOCK ANALYSIS
# ============================================================

def analyse_time_blocks(df):

    print("\nAnalysing individual time blocks...")

    grouping_columns = [
        "time_block",
        "horizon",
        "approach"
    ]

    comparison = build_comparison(
        df,
        grouping_columns
    )

    comparison = comparison.sort_values(
        ["horizon", "approach", "time_block"]
    )

    comparison.to_csv(
        BLOCK_OUTPUT,
        index=False
    )

    print(f"\nTime-block observations: {len(comparison):,}")

    return comparison


# ============================================================
# VOLATILITY ANALYSIS
# ============================================================

def analyse_volatility(df):

    print("\nAnalysing volatility groups...")

    grouping_columns = [
        "volatility_bin",
        "horizon",
        "approach"
    ]

    comparison = build_comparison(
        df,
        grouping_columns
    )

    comparison = comparison.sort_values(
        ["horizon", "approach", "volatility_bin"]
    )

    comparison.to_csv(
        VOLATILITY_OUTPUT,
        index=False
    )

    return comparison


# ============================================================
# OVERALL CONSISTENCY SUMMARY
# ============================================================

def create_consistency_summary(blocks):

    print("\nCreating consistency summary...")

    rows = []

    for (horizon, approach), group in blocks.groupby(
        ["horizon", "approach"]
    ):

        differences = group[
            "entry_rate_difference"
        ]

        rows.append({

            "horizon": horizon,

            "approach": approach,

            "time_blocks": len(group),

            "actual_below_random_blocks": int(
                group["actual_below_random"].sum()
            ),

            "actual_below_random_percentage": (
                group["actual_below_random"].mean() * 100
            ),

            "actual_below_random_q05_blocks": int(
                group["actual_below_random_q05"].sum()
            ),

            "difference_mean": differences.mean(),

            "difference_median": differences.median(),

            "difference_std": differences.std(),

            "difference_min": differences.min(),

            "difference_max": differences.max(),

            "difference_q05": differences.quantile(0.05),

            "difference_q95": differences.quantile(0.95)

        })

    summary = pd.DataFrame(rows)

    summary.to_csv(
        SUMMARY_OUTPUT,
        index=False
    )

    return summary


# ============================================================
# DISPLAY RESULTS
# ============================================================

def display_results(
    summary,
    volatility
):

    print("\n" + "=" * 110)

    print("V16: TIME-BLOCK CONSISTENCY RESULTS")

    print("=" * 110)

    columns = [
        "horizon",
        "approach",
        "time_blocks",
        "actual_below_random_blocks",
        "actual_below_random_percentage",
        "actual_below_random_q05_blocks",
        "difference_mean",
        "difference_median",
        "difference_std"
    ]

    print(
        summary[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}"
        )
    )

    print("\n" + "=" * 110)

    print("VOLATILITY CONSISTENCY RESULTS")

    print("=" * 110)

    volatility_columns = [
        "volatility_bin",
        "horizon",
        "approach",
        "observations",
        "entry_rate",
        "random_entry_mean",
        "entry_rate_difference"
    ]

    print(
        volatility[volatility_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}"
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_data()

    print("\nPreparing time-block comparison...")

    blocks = analyse_time_blocks(df)

    volatility = analyse_volatility(df)

    summary = create_consistency_summary(
        blocks
    )

    display_results(
        summary,
        volatility
    )

    print("\nOUTPUT FILES")

    print(BLOCK_OUTPUT)
    print(VOLATILITY_OUTPUT)
    print(SUMMARY_OUTPUT)

    print("\nV16 ANALYSIS COMPLETE.")


if __name__ == "__main__":

    main()