from pathlib import Path
from math import comb, ceil

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "data/processed/region_random_controls_v15.csv"
)

OUTPUT_DIR = Path("data/processed")

BLOCK_OUTPUT = (
    OUTPUT_DIR / "region_paired_block_results_v18.csv"
)

SUMMARY_OUTPUT = (
    OUTPUT_DIR / "region_statistical_summary_v18.csv"
)

VOLATILITY_OUTPUT = (
    OUTPUT_DIR / "region_volatility_summary_v18.csv"
)

BOOTSTRAP_REPEATS = 10000

BOOTSTRAP_BLOCK_LENGTHS = [5, 10, 15]

RANDOM_SEED = 42

ACTUAL_LABEL = "Original Region"
CONTROL_LABEL = "Random Control"

HORIZONS = [3, 6, 12]


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("Loading V15 observations...")

    required_columns = [
        "interval_type",
        "repeat",
        "time_block",
        "volatility_bin",
        "approach",
        "horizon",
        "entered"
    ]

    df = pd.read_csv(
        INPUT_FILE,
        usecols=required_columns
    )

    for column in [
        "time_block",
        "volatility_bin",
        "horizon",
        "entered"
    ]:

        df[column] = pd.to_numeric(
            df[column],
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

    df["time_block"] = (
        df["time_block"].astype(int)
    )

    df["volatility_bin"] = (
        df["volatility_bin"].astype(int)
    )

    df["horizon"] = (
        df["horizon"].astype(int)
    )

    df["entered"] = (
        df["entered"].astype(int)
    )

    print(f"Total observations: {len(df):,}")

    print(
        "Historical time blocks:",
        df["time_block"].nunique()
    )

    print(
        "Volatility groups:",
        sorted(df["volatility_bin"].unique())
    )

    return df


# ============================================================
# CALCULATE ACTUAL ENTRY RATES
# ============================================================

def calculate_actual_rates(
    actual,
    grouping_columns
):

    result = (
        actual.groupby(
            grouping_columns,
            observed=True
        )
        .agg(
            actual_observations=("entered", "size"),
            actual_entries=("entered", "sum")
        )
        .reset_index()
    )

    result["actual_entry_rate"] = (
        result["actual_entries"]
        / result["actual_observations"]
        * 100
    )

    return result


# ============================================================
# CALCULATE RANDOM CONTROL ENTRY RATES
# ============================================================

def calculate_random_rates(
    random,
    grouping_columns
):

    result = (
        random.groupby(
            ["repeat"] + grouping_columns,
            observed=True
        )
        .agg(
            random_observations=("entered", "size"),
            random_entries=("entered", "sum")
        )
        .reset_index()
    )

    result["random_entry_rate"] = (
        result["random_entries"]
        / result["random_observations"]
        * 100
    )

    return result


# ============================================================
# BUILD PAIRED COMPARISON
# ============================================================

def build_comparison(
    df,
    grouping_columns
):

    actual = df[
        df["interval_type"] == ACTUAL_LABEL
    ]

    random = df[
        df["interval_type"] == CONTROL_LABEL
    ]

    print("\nCalculating actual entry rates...")

    actual_rates = calculate_actual_rates(
        actual,
        grouping_columns
    )

    print("Calculating random control rates...")

    random_rates = calculate_random_rates(
        random,
        grouping_columns
    )

    print("Averaging randomization repeats...")

    random_summary = (
        random_rates.groupby(
            grouping_columns,
            observed=True
        )
        .agg(
            random_entry_mean=("random_entry_rate", "mean"),
            random_entry_std=("random_entry_rate", "std"),
            random_repeats=("random_entry_rate", "count")
        )
        .reset_index()
    )

    comparison = actual_rates.merge(
        random_summary,
        on=grouping_columns,
        how="inner"
    )

    comparison["difference"] = (
        comparison["actual_entry_rate"]
        - comparison["random_entry_mean"]
    )

    return comparison


# ============================================================
# EXACT ONE-SIDED SIGN TEST
# ============================================================

def sign_test(differences):

    """
    H0: Positive and negative differences are equally likely.

    H1: Negative differences are more likely.

    Ties are excluded.

    This is a one-sided exact binomial test.
    """

    values = np.asarray(
        differences,
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]

    negative = int(
        np.sum(values < 0)
    )

    positive = int(
        np.sum(values > 0)
    )

    tied = int(
        np.sum(values == 0)
    )

    n = negative + positive

    if n == 0:

        return {
            "negative_blocks": negative,
            "positive_blocks": positive,
            "tied_blocks": tied,
            "sign_test_p": np.nan
        }

    numerator = sum(
        comb(n, k)
        for k in range(negative, n + 1)
    )

    p_value = numerator / (2 ** n)

    return {

        "negative_blocks": negative,

        "positive_blocks": positive,

        "tied_blocks": tied,

        "sign_test_p": min(
            1.0,
            p_value
        )

    }


# ============================================================
# POSITION-AWARE MOVING-BLOCK BOOTSTRAP
# ============================================================

def moving_block_bootstrap(
    differences,
    block_length,
    rng
):

    """
    Circular moving-block bootstrap.

    Crucially, the input retains all original time positions.

    Missing volatility observations remain NaN.

    Blocks are sampled from the complete historical sequence,
    not from a compressed sequence of available observations.
    """

    values = np.asarray(
        differences,
        dtype=float
    )

    n = len(values)

    valid_count = np.isfinite(values).sum()

    if valid_count < 2:

        return {
            "bootstrap_mean": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan
        }

    block_length = min(
        block_length,
        n
    )

    blocks_needed = ceil(
        n / block_length
    )

    bootstrap_means = []

    for repeat in range(BOOTSTRAP_REPEATS):

        starts = rng.integers(
            0,
            n,
            size=blocks_needed
        )

        sampled_indices = []

        for start in starts:

            indices = (
                np.arange(block_length) + start
            ) % n

            sampled_indices.extend(
                indices.tolist()
            )

        sampled_indices = (
            sampled_indices[:n]
        )

        sample = values[
            sampled_indices
        ]

        sample = sample[
            np.isfinite(sample)
        ]

        if len(sample) == 0:
            continue

        bootstrap_means.append(
            sample.mean()
        )

    bootstrap_means = np.asarray(
        bootstrap_means
    )

    if len(bootstrap_means) == 0:

        return {
            "bootstrap_mean": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan
        }

    return {

        "bootstrap_mean": bootstrap_means.mean(),

        "ci_lower": np.quantile(
            bootstrap_means,
            0.025
        ),

        "ci_upper": np.quantile(
            bootstrap_means,
            0.975
        )

    }


# ============================================================
# HOLM MULTIPLE-TEST CORRECTION
# ============================================================

def holm_adjust(p_values):

    """
    Holm-Bonferroni family-wise error correction.

    Preserves NaN values.
    """

    p_values = np.asarray(
        p_values,
        dtype=float
    )

    adjusted = np.full(
        len(p_values),
        np.nan
    )

    valid_indices = np.where(
        np.isfinite(p_values)
    )[0]

    if len(valid_indices) == 0:
        return adjusted

    order = valid_indices[
        np.argsort(
            p_values[valid_indices]
        )
    ]

    m = len(order)

    previous_adjusted = 0.0

    for rank, original_index in enumerate(order):

        multiplier = m - rank

        adjusted_value = (
            multiplier * p_values[original_index]
        )

        adjusted_value = max(
            previous_adjusted,
            adjusted_value
        )

        adjusted[original_index] = min(
            1.0,
            adjusted_value
        )

        previous_adjusted = (
            adjusted[original_index]
        )

    return adjusted


# ============================================================
# PREPARE COMPLETE HISTORICAL TIME AXIS
# ============================================================

def prepare_time_axis(
    comparison,
    grouping_columns,
    full_time_blocks
):

    """
    Reindex every group to the complete original
    historical time-block sequence.

    Missing observations remain NaN.
    """

    results = []

    for keys, group in comparison.groupby(
        grouping_columns,
        observed=True
    ):

        if not isinstance(keys, tuple):
            keys = (keys,)

        description = dict(
            zip(grouping_columns, keys)
        )

        indexed = (
            group.set_index("time_block")["difference"]
        )

        indexed = indexed.reindex(
            full_time_blocks
        )

        result = pd.DataFrame({

            "time_block": full_time_blocks,

            "difference": indexed.to_numpy()

        })

        for column, value in description.items():

            result[column] = value

        results.append(result)

    if not results:
        return pd.DataFrame()

    return pd.concat(
        results,
        ignore_index=True
    )


# ============================================================
# RUN STATISTICAL ANALYSIS
# ============================================================

def run_statistical_analysis(
    comparison,
    grouping_columns,
    full_time_blocks,
    rng
):

    aligned = prepare_time_axis(
        comparison,
        grouping_columns,
        full_time_blocks
    )

    results = []

    for keys, group in aligned.groupby(
        grouping_columns,
        observed=True
    ):

        if not isinstance(keys, tuple):
            keys = (keys,)

        description = dict(
            zip(grouping_columns, keys)
        )

        differences = group[
            "difference"
        ].to_numpy(dtype=float)

        valid = differences[
            np.isfinite(differences)
        ]

        if len(valid) == 0:
            continue

        sign_results = sign_test(
            valid
        )

        result = {

            **description,

            "available_blocks": len(valid),

            "historical_positions": len(differences),

            "mean_difference": valid.mean(),

            "median_difference": np.median(valid),

            "difference_std": valid.std(ddof=1),

            "percentage_negative": (
                np.mean(valid < 0) * 100
            ),

            "percentage_positive": (
                np.mean(valid > 0) * 100
            ),

            **sign_results

        }

        for length in BOOTSTRAP_BLOCK_LENGTHS:

            bootstrap = moving_block_bootstrap(
                differences,
                length,
                rng
            )

            result[
                f"bootstrap_{length}_mean"
            ] = bootstrap["bootstrap_mean"]

            result[
                f"bootstrap_{length}_ci_lower"
            ] = bootstrap["ci_lower"]

            result[
                f"bootstrap_{length}_ci_upper"
            ] = bootstrap["ci_upper"]

        results.append(result)

    return pd.DataFrame(results)


# ============================================================
# APPLY HOLM CORRECTION
# ============================================================

def apply_holm(
    results,
    family_name
):

    results = results.copy()

    results["test_family"] = family_name

    results["holm_adjusted_p"] = holm_adjust(
        results["sign_test_p"].to_numpy()
    )

    results["holm_significant_05"] = (
        results["holm_adjusted_p"] < 0.05
    )

    return results


# ============================================================
# DISPLAY RESULTS
# ============================================================

def display_results(
    primary,
    volatility
):

    print("\n" + "=" * 125)

    print("V18: PRIMARY STATISTICAL RESULTS")

    print("=" * 125)

    columns = [

        "horizon",

        "approach",

        "available_blocks",

        "mean_difference",

        "percentage_negative",

        "sign_test_p",

        "holm_adjusted_p",

        "bootstrap_5_ci_lower",

        "bootstrap_5_ci_upper",

        "bootstrap_10_ci_lower",

        "bootstrap_10_ci_upper",

        "bootstrap_15_ci_lower",

        "bootstrap_15_ci_upper"

    ]

    print(
        primary[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n" + "=" * 125)

    print("V18: VOLATILITY-SPECIFIC RESULTS")

    print("=" * 125)

    columns = [

        "volatility_bin",

        "horizon",

        "approach",

        "available_blocks",

        "mean_difference",

        "percentage_negative",

        "sign_test_p",

        "holm_adjusted_p",

        "bootstrap_5_ci_lower",

        "bootstrap_5_ci_upper"

    ]

    print(
        volatility[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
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

    full_time_blocks = np.arange(
        df["time_block"].min(),
        df["time_block"].max() + 1
    )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    # --------------------------------------------------------
    # PRIMARY COMPARISON
    # --------------------------------------------------------

    print("\nBuilding primary paired comparison...")

    primary_comparison = build_comparison(
        df,
        [
            "time_block",
            "horizon",
            "approach"
        ]
    )

    primary_comparison.to_csv(
        BLOCK_OUTPUT,
        index=False
    )

    print("\nRunning primary statistical tests...")

    primary = run_statistical_analysis(
        primary_comparison,
        [
            "horizon",
            "approach"
        ],
        full_time_blocks,
        rng
    )

    primary = apply_holm(
        primary,
        "Primary six comparisons"
    )

    # --------------------------------------------------------
    # VOLATILITY COMPARISON
    # --------------------------------------------------------

    print("\nBuilding volatility-specific comparison...")

    volatility_comparison = build_comparison(
        df,
        [
            "time_block",
            "volatility_bin",
            "horizon",
            "approach"
        ]
    )

    print("\nRunning volatility-specific tests...")

    volatility = run_statistical_analysis(
        volatility_comparison,
        [
            "volatility_bin",
            "horizon",
            "approach"
        ],
        full_time_blocks,
        rng
    )

    volatility = apply_holm(
        volatility,
        "Exploratory 24 volatility comparisons"
    )

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    primary.to_csv(
        SUMMARY_OUTPUT,
        index=False
    )

    volatility.to_csv(
        VOLATILITY_OUTPUT,
        index=False
    )

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    display_results(
        primary,
        volatility
    )

    print("\nOUTPUT FILES")

    print(BLOCK_OUTPUT)
    print(SUMMARY_OUTPUT)
    print(VOLATILITY_OUTPUT)

    print("\nV18 ANALYSIS COMPLETE.")


if __name__ == "__main__":

    main()