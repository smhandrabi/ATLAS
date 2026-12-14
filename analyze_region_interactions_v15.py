from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

MARKET_FILE = Path("data/raw/XAUUSD_M5.csv")

V13_FILE = Path(
    "data/processed/region_interactions_v13.csv"
)

OUTPUT_DETAIL = Path(
    "data/processed/region_random_controls_v15.csv"
)

OUTPUT_SUMMARY = Path(
    "data/processed/region_random_control_summary_v15.csv"
)

OUTPUT_COMPARISON = Path(
    "data/processed/region_random_control_comparison_v15.csv"
)

RANDOM_SEED = 42

RANDOMIZATION_REPEATS = 100

HORIZONS = [3, 6, 12]

REVERSAL_THRESHOLD_ATR = 0.25

# Five days of M5 candles.
TIME_BLOCK_CANDLES = 1440

# Divide observations into four volatility groups.
VOLATILITY_BINS = 4


# ============================================================
# LOAD MARKET DATA
# ============================================================

def load_market_data():

    print("Loading historical market data...")

    df = pd.read_csv(MARKET_FILE)

    df.columns = [
        str(col).strip().lower()
        for col in df.columns
    ]

    required = [
        "open",
        "high",
        "low",
        "close"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing OHLC columns: {missing}"
        )

    df = df.dropna(
        subset=required
    ).reset_index(drop=True)

    for col in required:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(
        subset=required
    ).reset_index(drop=True)

    print(
        f"Market candles: {len(df):,}"
    )

    return df


# ============================================================
# LOAD V13 OBSERVATIONS
# ============================================================

def load_region_observations():

    print("\nLoading V13 region observations...")

    df = pd.read_csv(V13_FILE)

    # One observation per region snapshot.
    # V13 contains three horizons per snapshot.

    df = df[
        df["horizon"] == 3
    ].copy()

    df = df.drop_duplicates(
        subset=["index", "region_id"]
    )

    required = [
        "index",
        "region_id",
        "approach",
        "lower",
        "upper",
        "atr"
    ]

    df = df.dropna(
        subset=required
    ).reset_index(drop=True)

    print(
        f"Unique region observations: {len(df):,}"
    )

    return df


# ============================================================
# PREPARE OBSERVATIONS
# ============================================================

def prepare_observations(
    regions,
    market
):

    print("\nPreparing observations...")

    regions["index"] = (
        regions["index"].astype(int)
    )

    if regions["index"].max() >= len(market):

        raise ValueError(
            "Region indices exceed market data length. "
            "Raw candle alignment must be investigated."
        )

    if regions["index"].min() < 0:

        raise ValueError(
            "Negative region indices detected."
        )

    close = market[
        "close"
    ].to_numpy()

    regions["market_close"] = close[
        regions["index"].to_numpy()
    ]

    regions["width"] = (
        regions["upper"]
        - regions["lower"]
    )

    regions["distance"] = np.where(

        regions["approach"] == "From Above",

        regions["market_close"]
        - regions["upper"],

        regions["lower"]
        - regions["market_close"]

    )

    regions = regions[
        regions["approach"].isin(
            ["From Above", "From Below"]
        )
    ].copy()

    regions = regions[
        (regions["distance"] > 0)
        & (regions["width"] >= 0)
        & (regions["atr"] > 0)
    ].copy()

    regions = regions.reset_index(
        drop=True
    )

    # --------------------------------------------------------
    # TIME BLOCKS
    # --------------------------------------------------------

    regions["time_block"] = (
        regions["index"]
        // TIME_BLOCK_CANDLES
    )

    # --------------------------------------------------------
    # VOLATILITY GROUPS
    # --------------------------------------------------------

    # Rank first so that duplicate ATR values do not prevent
    # the creation of four approximately equal-sized groups.

    ranked_atr = regions["atr"].rank(
        method="first"
    )

    regions["volatility_bin"] = pd.qcut(

        ranked_atr,

        q=VOLATILITY_BINS,

        labels=False

    ).astype(int)

    print(
        f"\nValid region observations: {len(regions):,}"
    )

    print("\nVolatility group distribution:")

    print(
        regions.groupby(
            "volatility_bin"
        )["atr"].agg(
            ["count", "min", "median", "max"]
        ).round(4)
    )

    print("\nTime blocks:")

    print(
        regions["time_block"].nunique()
    )

    print("\nOriginal distance distribution:")

    print(
        regions.groupby("approach")[
            "distance"
        ].describe().round(4)
    )

    return regions


# ============================================================
# GENERATE CONDITIONAL RANDOM CONTROLS
# ============================================================

def generate_random_controls(
    regions,
    rng
):

    controls = regions.copy()

    controls["control_distance"] = (
        controls["distance"].to_numpy()
    )

    group_columns = [
        "approach",
        "time_block",
        "volatility_bin"
    ]

    group_sizes = controls.groupby(
        group_columns
    ).size()

    singleton_groups = int(
        (group_sizes == 1).sum()
    )

    total_groups = len(group_sizes)

    shuffled_observations = 0

    # --------------------------------------------------------
    # CONDITIONAL SHUFFLING
    # --------------------------------------------------------

    for _, group in controls.groupby(
        group_columns,
        sort=False
    ):

        positions = group.index.to_numpy()

        distances = group[
            "distance"
        ].to_numpy()

        # A singleton cannot be meaningfully shuffled.

        if len(positions) <= 1:
            continue

        shuffled = rng.permutation(
            distances
        )

        controls.loc[
            positions,
            "control_distance"
        ] = shuffled

        shuffled_observations += len(
            positions
        )

    # --------------------------------------------------------
    # CONSTRUCT CONTROL INTERVALS
    # --------------------------------------------------------

    above = (
        controls["approach"] == "From Above"
    )

    below = (
        controls["approach"] == "From Below"
    )

    # From Above:
    # Current close remains above the control interval.

    controls.loc[
        above,
        "control_upper"
    ] = (

        controls.loc[
            above,
            "market_close"
        ]

        - controls.loc[
            above,
            "control_distance"
        ]

    )

    controls.loc[
        above,
        "control_lower"
    ] = (

        controls.loc[
            above,
            "control_upper"
        ]

        - controls.loc[
            above,
            "width"
        ]

    )

    # From Below:
    # Current close remains below the control interval.

    controls.loc[
        below,
        "control_lower"
    ] = (

        controls.loc[
            below,
            "market_close"
        ]

        + controls.loc[
            below,
            "control_distance"
        ]

    )

    controls.loc[
        below,
        "control_upper"
    ] = (

        controls.loc[
            below,
            "control_lower"
        ]

        + controls.loc[
            below,
            "width"
        ]

    )

    diagnostics = {

        "total_groups": total_groups,

        "singleton_groups": singleton_groups,

        "singleton_group_percentage": (
            singleton_groups
            / total_groups
            * 100
            if total_groups else 0
        ),

        "shuffled_observations": (
            shuffled_observations
        ),

        "unchanged_singleton_observations": (
            len(controls)
            - shuffled_observations
        )

    }

    return controls, diagnostics


# ============================================================
# SAFE ROW-WISE MAXIMUM
# ============================================================

def safe_row_max(
    values,
    mask
):

    masked = np.where(
        mask,
        values,
        -np.inf
    )

    result = np.max(
        masked,
        axis=1
    )

    result[
        result == -np.inf
    ] = np.nan

    return result


# ============================================================
# ANALYSE INTERVALS
# ============================================================

def analyse_intervals(
    observations,
    market,
    interval_type,
    repeat
):

    high = market[
        "high"
    ].to_numpy()

    low = market[
        "low"
    ].to_numpy()

    close = market[
        "close"
    ].to_numpy()

    indices = observations[
        "index"
    ].to_numpy(dtype=int)

    if interval_type == "Random Control":

        lowers = observations[
            "control_lower"
        ].to_numpy(dtype=float)

        uppers = observations[
            "control_upper"
        ].to_numpy(dtype=float)

    else:

        lowers = observations[
            "lower"
        ].to_numpy(dtype=float)

        uppers = observations[
            "upper"
        ].to_numpy(dtype=float)

    atrs = observations[
        "atr"
    ].to_numpy(dtype=float)

    approaches = observations[
        "approach"
    ].to_numpy()

    region_ids = observations[
        "region_id"
    ].to_numpy()

    time_blocks = observations[
        "time_block"
    ].to_numpy()

    volatility_bins = observations[
        "volatility_bin"
    ].to_numpy()

    total_candles = len(market)

    n = len(observations)

    results = []

    for horizon in HORIZONS:

        print(
            f"  Processing {interval_type}, "
            f"horizon {horizon}..."
        )

        # Future candles: index+1 through index+horizon.

        future_indices = (

            indices[:, None]

            + np.arange(
                1,
                horizon + 1
            )[None, :]

        )

        complete_horizon = (
            indices + horizon < total_candles
        )

        valid = (
            (future_indices < total_candles)
            & complete_horizon[:, None]
        )

        safe_indices = np.clip(
            future_indices,
            0,
            total_candles - 1
        )

        future_high = high[
            safe_indices
        ]

        future_low = low[
            safe_indices
        ]

        future_close = close[
            safe_indices
        ]

        # ----------------------------------------------------
        # ENTRY
        # ----------------------------------------------------

        intersects = (

            (future_high >= lowers[:, None])

            &

            (future_low <= uppers[:, None])

            &

            valid

        )

        entered = intersects.any(
            axis=1
        )

        first_position = np.argmax(
            intersects,
            axis=1
        )

        first_indices = np.where(

            entered,

            future_indices[
                np.arange(n),
                first_position
            ],

            np.nan

        )

        entry_delay = np.where(

            entered,

            first_position + 1,

            np.nan

        )

        # ----------------------------------------------------
        # APPROACH DIRECTION
        # ----------------------------------------------------

        from_above = (
            approaches == "From Above"
        )

        from_below = (
            approaches == "From Below"
        )

        # ----------------------------------------------------
        # FULL TRAVERSAL
        # ----------------------------------------------------

        entry_high = future_high[
            np.arange(n),
            first_position
        ]

        entry_low = future_low[
            np.arange(n),
            first_position
        ]

        fully_traversed = np.where(

            from_above,

            entry_low <= lowers,

            entry_high >= uppers

        )

        fully_traversed = (
            entered & fully_traversed
        )

        # ----------------------------------------------------
        # POST-ENTRY MASK
        # ----------------------------------------------------

        positions = np.arange(
            horizon
        )[None, :]

        after_entry = (

            (positions >= first_position[:, None])

            &

            valid

            &

            entered[:, None]

        )

        # ----------------------------------------------------
        # CLOSE BEYOND FAR BOUNDARY
        # ----------------------------------------------------

        beyond_far = np.where(

            from_above[:, None],

            future_close < lowers[:, None],

            future_close > uppers[:, None]

        )

        closed_beyond_far = (

            after_entry & beyond_far

        ).any(axis=1)

        # ----------------------------------------------------
        # REVERSAL BY 0.25 ATR
        # ----------------------------------------------------

        reversal_condition = np.where(

            from_above[:, None],

            future_close >= (

                uppers[:, None]

                + REVERSAL_THRESHOLD_ATR
                * atrs[:, None]

            ),

            future_close <= (

                lowers[:, None]

                - REVERSAL_THRESHOLD_ATR
                * atrs[:, None]

            )

        )

        reversed_025 = (

            after_entry & reversal_condition

        ).any(axis=1)

        # ----------------------------------------------------
        # MAXIMUM REVERSAL MOVEMENT
        # ----------------------------------------------------

        reversal_movement = np.where(

            from_above[:, None],

            future_high - uppers[:, None],

            lowers[:, None] - future_low

        )

        max_reversal = safe_row_max(

            reversal_movement,

            after_entry

        )

        max_reversal_atr = (
            max_reversal / atrs
        )

        # ----------------------------------------------------
        # MAXIMUM PENETRATION
        # ----------------------------------------------------

        penetration_movement = np.where(

            from_above[:, None],

            lowers[:, None] - future_low,

            future_high - uppers[:, None]

        )

        max_penetration = safe_row_max(

            penetration_movement,

            after_entry

        )

        max_penetration_atr = (
            max_penetration / atrs
        )

        # ----------------------------------------------------
        # CLOSE-BASED REVERSAL
        # ----------------------------------------------------

        close_reversal = np.where(

            from_above[:, None],

            future_close - uppers[:, None],

            lowers[:, None] - future_close

        )

        max_close_reversal = safe_row_max(

            close_reversal,

            after_entry

        )

        max_close_reversal_atr = (
            max_close_reversal / atrs
        )

        # ----------------------------------------------------
        # STORE RESULTS
        # ----------------------------------------------------

        for i in range(n):

            results.append({

                "repeat": repeat,

                "interval_type": interval_type,

                "index": indices[i],

                "region_id": region_ids[i],

                "approach": approaches[i],

                "time_block": time_blocks[i],

                "volatility_bin": volatility_bins[i],

                "horizon": horizon,

                "width": uppers[i] - lowers[i],

                "width_atr": (
                    (uppers[i] - lowers[i])
                    / atrs[i]
                ),

                "entered": bool(
                    entered[i]
                ),

                "entry_index": first_indices[i],

                "entry_delay": entry_delay[i],

                "fully_traversed": bool(
                    fully_traversed[i]
                ),

                "closed_beyond_far_boundary": bool(
                    closed_beyond_far[i]
                ),

                "reversed_025_atr": bool(
                    reversed_025[i]
                ),

                "post_entry_max_reversal_atr": (
                    max_reversal_atr[i]
                ),

                "post_entry_max_penetration_atr": (
                    max_penetration_atr[i]
                ),

                "post_entry_close_reversal_atr": (
                    max_close_reversal_atr[i]
                )

            })

    return results


# ============================================================
# CREATE SUMMARY
# ============================================================

def create_summary(results):

    df = pd.DataFrame(
        results
    )

    grouped = df.groupby(
        [
            "interval_type",
            "repeat",
            "horizon",
            "approach"
        ],
        dropna=False
    )

    summary = grouped.agg(

        observations=(
            "entered",
            "count"
        ),

        entries=(
            "entered",
            "sum"
        ),

        fully_traversed_count=(
            "fully_traversed",
            "sum"
        ),

        far_boundary_close_count=(
            "closed_beyond_far_boundary",
            "sum"
        ),

        reversal_count=(
            "reversed_025_atr",
            "sum"
        ),

        mean_entry_delay=(
            "entry_delay",
            "mean"
        ),

        median_entry_delay=(
            "entry_delay",
            "median"
        ),

        mean_max_reversal_atr=(
            "post_entry_max_reversal_atr",
            "mean"
        ),

        mean_max_penetration_atr=(
            "post_entry_max_penetration_atr",
            "mean"
        )

    ).reset_index()

    summary["entry_rate"] = (

        summary["entries"]

        / summary["observations"]

        * 100

    )

    summary["full_traversal_rate"] = (

        summary["fully_traversed_count"]

        / summary["entries"].replace(
            0,
            np.nan
        )

        * 100

    )

    summary["far_boundary_close_rate"] = (

        summary["far_boundary_close_count"]

        / summary["entries"].replace(
            0,
            np.nan
        )

        * 100

    )

    summary["reversal_025_atr_rate"] = (

        summary["reversal_count"]

        / summary["entries"].replace(
            0,
            np.nan
        )

        * 100

    )

    return summary


# ============================================================
# COMPARE ORIGINAL REGIONS AND RANDOM CONTROLS
# ============================================================

def create_comparison(summary):

    random_summary = summary[
        summary["interval_type"] == "Random Control"
    ]

    metrics = [

        "entry_rate",

        "full_traversal_rate",

        "far_boundary_close_rate",

        "reversal_025_atr_rate"

    ]

    grouped = random_summary.groupby(
        ["horizon", "approach"]
    )

    comparison_rows = []

    for (horizon, approach), group in grouped:

        row = {

            "horizon": horizon,

            "approach": approach,

            "randomization_repeats": len(group)

        }

        for metric in metrics:

            values = group[
                metric
            ].dropna()

            row[f"{metric}_mean"] = (
                values.mean()
            )

            row[f"{metric}_std"] = (
                values.std()
            )

            row[f"{metric}_q05"] = (
                values.quantile(0.05)
            )

            row[f"{metric}_q95"] = (
                values.quantile(0.95)
            )

        comparison_rows.append(row)

    comparison = pd.DataFrame(
        comparison_rows
    )

    actual = summary[
        summary["interval_type"] == "Original Region"
    ].drop(
        columns=[
            "interval_type",
            "repeat"
        ]
    )

    comparison = comparison.merge(

        actual,

        on=[
            "horizon",
            "approach"
        ],

        how="left"

    )

    for metric in metrics:

        comparison[f"{metric}_difference"] = (

            comparison[metric]

            - comparison[
                f"{metric}_mean"
            ]

        )

    return comparison


# ============================================================
# MAIN
# ============================================================

def main():

    market = load_market_data()

    regions = load_region_observations()

    regions = prepare_observations(
        regions,
        market
    )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    all_results = []

    # --------------------------------------------------------
    # ORIGINAL REGIONS
    # --------------------------------------------------------

    print(
        "\nAnalysing original consolidated regions..."
    )

    original_results = analyse_intervals(

        regions,

        market,

        "Original Region",

        0

    )

    all_results.extend(
        original_results
    )

    print(
        f"Original observations processed: "
        f"{len(original_results):,}"
    )

    # --------------------------------------------------------
    # RANDOM CONTROLS
    # --------------------------------------------------------

    diagnostic_runs = []

    for repeat in range(
        1,
        RANDOMIZATION_REPEATS + 1
    ):

        print(
            f"\nRandomization "
            f"{repeat}/{RANDOMIZATION_REPEATS}"
        )

        controls, diagnostics = (
            generate_random_controls(
                regions,
                rng
            )
        )

        diagnostics["repeat"] = repeat

        diagnostic_runs.append(
            diagnostics
        )

        control_results = analyse_intervals(

            controls,

            market,

            "Random Control",

            repeat

        )

        all_results.extend(
            control_results
        )

        print(
            f"Control observations processed: "
            f"{len(control_results):,}"
        )

        if repeat == 1:

            print(
                "\nRandomization group diagnostics:"
            )

            for key, value in diagnostics.items():

                if key != "repeat":

                    print(
                        f"  {key}: {value}"
                    )

    # --------------------------------------------------------
    # SAVE DETAIL
    # --------------------------------------------------------

    print(
        "\nCreating output files..."
    )

    detail = pd.DataFrame(
        all_results
    )

    detail.to_csv(
        OUTPUT_DETAIL,
        index=False
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    summary = create_summary(
        all_results
    )

    summary.to_csv(
        OUTPUT_SUMMARY,
        index=False
    )

    # --------------------------------------------------------
    # COMPARISON
    # --------------------------------------------------------

    comparison = create_comparison(
        summary
    )

    comparison.to_csv(
        OUTPUT_COMPARISON,
        index=False
    )

    # --------------------------------------------------------
    # DISPLAY COMPARISON
    # --------------------------------------------------------

    print(
        "\n" + "=" * 110
    )

    print(
        "V15: CONDITIONAL RANDOMIZATION RESULTS"
    )

    print(
        "=" * 110
    )

    display_columns = [

        "horizon",

        "approach",

        "entry_rate",

        "entry_rate_mean",

        "entry_rate_std",

        "entry_rate_q05",

        "entry_rate_q95",

        "entry_rate_difference",

        "full_traversal_rate",

        "full_traversal_rate_mean",

        "full_traversal_rate_difference",

        "far_boundary_close_rate",

        "far_boundary_close_rate_mean",

        "far_boundary_close_rate_difference",

        "reversal_025_atr_rate",

        "reversal_025_atr_rate_mean",

        "reversal_025_atr_rate_difference"

    ]

    print(
        comparison[
            display_columns
        ].round(3).to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # RANDOMIZATION DIAGNOSTICS
    # --------------------------------------------------------

    diagnostics_df = pd.DataFrame(
        diagnostic_runs
    )

    print(
        "\nRANDOMIZATION DIAGNOSTICS"
    )

    print(
        diagnostics_df[
            [
                "singleton_groups",
                "singleton_group_percentage",
                "unchanged_singleton_observations"
            ]
        ].describe().round(3)
    )

    # --------------------------------------------------------
    # COMPLETION
    # --------------------------------------------------------

    print(
        "\nOUTPUT FILES"
    )

    print(
        OUTPUT_DETAIL
    )

    print(
        OUTPUT_SUMMARY
    )

    print(
        OUTPUT_COMPARISON
    )

    print(
        "\nV15 ANALYSIS COMPLETE."
    )


if __name__ == "__main__":

    main()