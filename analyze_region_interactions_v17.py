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

BLOCK_RESULTS_FILE = (
    OUTPUT_DIR / "region_paired_block_results_v17.csv"
)

VOLATILITY_RESULTS_FILE = (
    OUTPUT_DIR / "region_paired_volatility_results_v17.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR / "region_statistical_summary_v17.csv"
)

BOOTSTRAP_REPEATS = 10000

BOOTSTRAP_BLOCK_LENGTHS = [5, 10]

RANDOM_SEED = 42

HORIZONS = [3, 6, 12]

ACTUAL_LABEL = "Original Region"
CONTROL_LABEL = "Random Control"


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("Loading V15 observations...")

    df = pd.read_csv(INPUT_FILE)

    required = [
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
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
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

    df["time_block"] = df["time_block"].astype(int)

    df["volatility_bin"] = (
        df["volatility_bin"].astype(int)
    )

    df["horizon"] = df["horizon"].astype(int)

    df["entered"] = df["entered"].astype(int)

    print(f"Total rows: {len(df):,}")

    print(
        f"Time blocks: {df['time_block'].nunique()}"
    )

    print(
        f"Volatility groups: "
        f"{df['volatility_bin'].nunique()}"
    )

    return df


# ============================================================
# CALCULATE ACTUAL AND RANDOM ENTRY RATES
# ============================================================

def calculate_paired_comparison(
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

    actual_rates = (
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

    actual_rates["actual_entry_rate"] = (
        actual_rates["actual_entries"]
        / actual_rates["actual_observations"]
        * 100
    )

    print("Calculating randomization entry rates...")

    random_rates = (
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

    random_rates["random_entry_rate"] = (
        random_rates["random_entries"]
        / random_rates["random_observations"]
        * 100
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
    Test whether negative differences occur
    more frequently than expected under p = 0.5.

    H0: Positive and negative differences are equally likely.
    H1: Negative differences are more likely.
    """

    values = np.asarray(
        differences,
        dtype=float
    )

    values = values[np.isfinite(values)]

    negative = int(np.sum(values < 0))
    positive = int(np.sum(values > 0))
    ties = int(np.sum(values == 0))

    n = negative + positive

    if n == 0:

        return {
            "negative_blocks": negative,
            "positive_blocks": positive,
            "tied_blocks": ties,
            "sign_test_p": np.nan
        }

    # Exact one-sided binomial probability:
    # P(X >= observed negatives), X ~ Binomial(n, 0.5)

    if negative <= n / 2:

        p_value = 0.5

    else:

        numerator = sum(
            comb(n, k)
            for k in range(negative, n + 1)
        )

        p_value = numerator / (2 ** n)

    return {
        "negative_blocks": negative,
        "positive_blocks": positive,
        "tied_blocks": ties,
        "sign_test_p": p_value
    }


# ============================================================
# MOVING-BLOCK BOOTSTRAP
# ============================================================

def moving_block_bootstrap(
    differences,
    block_length,
    rng
):

    """
    Circular moving-block bootstrap.

    Neighbouring historical blocks are sampled together
    to preserve some short-range temporal dependence.
    """

    values = np.asarray(
        differences,
        dtype=float
    )

    values = values[np.isfinite(values)]

    n = len(values)

    if n < 2:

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

    bootstrap_means = np.empty(
        BOOTSTRAP_REPEATS
    )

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

        sampled_indices = sampled_indices[:n]

        sample = values[sampled_indices]

        bootstrap_means[repeat] = sample.mean()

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
# STATISTICAL SUMMARY
# ============================================================

def analyse_group(
    group,
    group_description,
    rng
):

    group = group.sort_values(
        "time_block"
    )

    differences = group[
        "difference"
    ].to_numpy(dtype=float)

    differences = differences[
        np.isfinite(differences)
    ]

    sign_results = sign_test(
        differences
    )

    result = {

        **group_description,

        "time_blocks": len(differences),

        "mean_difference": differences.mean(),

        "median_difference": np.median(differences),

        "difference_std": differences.std(ddof=1),

        "percentage_negative": (
            np.mean(differences < 0) * 100
        ),

        "percentage_positive": (
            np.mean(differences > 0) * 100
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

    return result


# ============================================================
# MAIN STATISTICAL ANALYSIS
# ============================================================

def run_analysis(
    comparison,
    grouping_columns,
    include_volatility=False
):

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    results = []

    if include_volatility:

        group_columns = [
            "horizon",
            "approach",
            "volatility_bin"
        ]

    else:

        group_columns = [
            "horizon",
            "approach"
        ]

    for keys, group in comparison.groupby(
        group_columns,
        observed=True
    ):

        if not isinstance(keys, tuple):

            keys = (keys,)

        description = dict(
            zip(group_columns, keys)
        )

        results.append(
            analyse_group(
                group,
                description,
                rng
            )
        )

    return pd.DataFrame(results)


# ============================================================
# DISPLAY
# ============================================================

def display_results(
    summary,
    volatility
):

    print("\n" + "=" * 120)

    print("V17: PAIRED STATISTICAL VALIDATION")

    print("=" * 120)

    columns = [
        "horizon",
        "approach",
        "time_blocks",
        "mean_difference",
        "median_difference",
        "percentage_negative",
        "negative_blocks",
        "positive_blocks",
        "sign_test_p",
        "bootstrap_5_ci_lower",
        "bootstrap_5_ci_upper",
        "bootstrap_10_ci_lower",
        "bootstrap_10_ci_upper"
    ]

    print(
        summary[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n" + "=" * 120)

    print("VOLATILITY-SPECIFIC STATISTICAL RESULTS")

    print("=" * 120)

    volatility_columns = [
        "volatility_bin",
        "horizon",
        "approach",
        "time_blocks",
        "mean_difference",
        "percentage_negative",
        "sign_test_p",
        "bootstrap_5_ci_lower",
        "bootstrap_5_ci_upper"
    ]

    print(
        volatility[volatility_columns].to_string(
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

    # --------------------------------------------------------
    # Overall time-block analysis
    # --------------------------------------------------------

    print("\nPreparing paired time-block comparisons...")

    block_comparison = calculate_paired_comparison(
        df,
        [
            "time_block",
            "horizon",
            "approach"
        ]
    )

    block_comparison.to_csv(
        BLOCK_RESULTS_FILE,
        index=False
    )

    print(
        f"Paired time-block groups: "
        f"{len(block_comparison):,}"
    )

    # --------------------------------------------------------
    # Overall statistical analysis
    # --------------------------------------------------------

    print("\nRunning sign tests and bootstrap...")

    summary = run_analysis(
        block_comparison,
        ["time_block"],
        include_volatility=False
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False
    )

    # --------------------------------------------------------
    # Volatility-specific analysis
    # --------------------------------------------------------

    print("\nPreparing volatility comparisons...")

    volatility_comparison = calculate_paired_comparison(
        df,
        [
            "time_block",
            "volatility_bin",
            "horizon",
            "approach"
        ]
    )

    volatility_comparison.to_csv(
        VOLATILITY_RESULTS_FILE,
        index=False
    )

    print("\nRunning volatility-specific bootstrap...")

    volatility_summary = run_analysis(
        volatility_comparison,
        [
            "time_block",
            "volatility_bin"
        ],
        include_volatility=True
    )

    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    display_results(
        summary,
        volatility_summary
    )

    print("\nOUTPUT FILES")

    print(BLOCK_RESULTS_FILE)
    print(VOLATILITY_RESULTS_FILE)
    print(SUMMARY_FILE)

    print("\nV17 ANALYSIS COMPLETE.")


if __name__ == "__main__":

    main()