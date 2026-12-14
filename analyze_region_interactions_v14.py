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
    "data/processed/region_random_controls_v14.csv"
)

OUTPUT_SUMMARY = Path(
    "data/processed/region_random_control_summary_v14.csv"
)

OUTPUT_COMPARISON = Path(
    "data/processed/region_random_control_comparison_v14.csv"
)

RANDOM_SEED = 42

RANDOMIZATION_REPEATS = 20

HORIZONS = [3, 6, 12]

REVERSAL_THRESHOLD_ATR = 0.25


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

    required = ["open", "high", "low", "close"]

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

    print(f"Market candles: {len(df):,}")

    return df


# ============================================================
# LOAD V13 OBSERVATIONS
# ============================================================

def load_region_observations():

    print("\nLoading V13 region observations...")

    df = pd.read_csv(V13_FILE)

    # One row per region snapshot.
    # V13 contains three rows per snapshot, one per horizon.

    df = df[df["horizon"] == 3].copy()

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

def prepare_observations(regions, market):

    print("\nPreparing control observations...")

    regions["index"] = (
        regions["index"].astype(int)
    )

    if regions["index"].max() >= len(market):

        raise ValueError(
            "Region indices exceed market data length. "
            "Raw candle alignment must be investigated."
        )

    close = market["close"].to_numpy()

    regions["market_close"] = close[
        regions["index"].to_numpy()
    ]

    regions["width"] = (
        regions["upper"] - regions["lower"]
    )

    regions["distance"] = np.where(
        regions["approach"] == "From Above",
        regions["market_close"] - regions["upper"],
        regions["lower"] - regions["market_close"]
    )

    regions = regions[
        regions["distance"] > 0
    ].copy()

    regions = regions[
        (regions["width"] >= 0)
        & (regions["atr"] > 0)
    ].copy()

    regions = regions.reset_index(drop=True)

    print(
        f"Valid region observations: {len(regions):,}"
    )

    print("\nOriginal distance distribution:")

    print(
        regions.groupby("approach")[
            "distance"
        ].describe().round(4)
    )

    return regions


# ============================================================
# GENERATE RANDOM CONTROLS
# ============================================================

def generate_random_controls(regions, rng):

    controls = regions.copy()

    # Shuffle distances separately for each approach.
    # This preserves the overall distance distribution
    # within each approach category.

    for approach in ["From Above", "From Below"]:

        mask = (
            controls["approach"] == approach
        )

        distances = controls.loc[
            mask,
            "distance"
        ].to_numpy()

        controls.loc[
            mask,
            "control_distance"
        ] = rng.permutation(distances)

    above = (
        controls["approach"] == "From Above"
    )

    below = (
        controls["approach"] == "From Below"
    )

    # From Above:
    # Current close is above the control interval.

    controls.loc[above, "control_upper"] = (
        controls.loc[above, "market_close"]
        - controls.loc[above, "control_distance"]
    )

    controls.loc[above, "control_lower"] = (
        controls.loc[above, "control_upper"]
        - controls.loc[above, "width"]
    )

    # From Below:
    # Current close is below the control interval.

    controls.loc[below, "control_lower"] = (
        controls.loc[below, "market_close"]
        + controls.loc[below, "control_distance"]
    )

    controls.loc[below, "control_upper"] = (
        controls.loc[below, "control_lower"]
        + controls.loc[below, "width"]
    )

    return controls


# ============================================================
# SAFE ROW-WISE MAXIMUM
# ============================================================

def safe_row_max(values, mask):

    masked = np.where(
        mask,
        values,
        -np.inf
    )

    result = np.max(
        masked,
        axis=1
    )

    result[result == -np.inf] = np.nan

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

    high = market["high"].to_numpy()
    low = market["low"].to_numpy()
    close = market["close"].to_numpy()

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
            + np.arange(1, horizon + 1)[None, :]
        )

        # IMPORTANT FIX:
        #
        # An observation is valid only if its COMPLETE
        # future horizon exists.
        #
        # This matches the V13 boundary behaviour.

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

        future_high = high[safe_indices]
        future_low = low[safe_indices]
        future_close = close[safe_indices]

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

        entered = intersects.any(axis=1)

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

        row_numbers = np.arange(n)

        entry_high = future_high[
            row_numbers,
            first_position
        ]

        entry_low = future_low[
            row_numbers,
            first_position
        ]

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

        fully_traversed = np.where(
            from_above,
            entry_low <= lowers,
            entry_high >= uppers
        )

        fully_traversed = (
            entered & fully_traversed
        )

        # ----------------------------------------------------
        # POST-ENTRY CANDLE MASK
        # ----------------------------------------------------

        positions = np.arange(horizon)[None, :]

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

                "region_id": observations.iloc[i][
                    "region_id"
                ],

                "approach": approaches[i],

                "horizon": horizon,

                "width": uppers[i] - lowers[i],

                "width_atr": (
                    (uppers[i] - lowers[i])
                    / atrs[i]
                ),

                "entered": bool(entered[i]),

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

    df = pd.DataFrame(results)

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
        / summary["entries"].replace(0, np.nan)
        * 100
    )

    summary["far_boundary_close_rate"] = (
        summary["far_boundary_close_count"]
        / summary["entries"].replace(0, np.nan)
        * 100
    )

    summary["reversal_025_atr_rate"] = (
        summary["reversal_count"]
        / summary["entries"].replace(0, np.nan)
        * 100
    )

    return summary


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

    print("\nAnalysing original consolidated regions...")

    original = regions.copy()

    original_results = analyse_intervals(
        original,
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

    for repeat in range(
        1,
        RANDOMIZATION_REPEATS + 1
    ):

        print(
            f"\nRandomization "
            f"{repeat}/{RANDOMIZATION_REPEATS}"
        )

        controls = generate_random_controls(
            regions,
            rng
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

    # --------------------------------------------------------
    # SAVE DETAIL
    # --------------------------------------------------------

    print("\nCreating output files...")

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
    # AGGREGATE RANDOM CONTROLS
    # --------------------------------------------------------

    random_summary = summary[
        summary["interval_type"] == "Random Control"
    ]

    comparison = random_summary.groupby(
        ["horizon", "approach"]
    ).agg(

        random_entry_rate_mean=(
            "entry_rate",
            "mean"
        ),

        random_entry_rate_std=(
            "entry_rate",
            "std"
        ),

        random_full_traversal_mean=(
            "full_traversal_rate",
            "mean"
        ),

        random_far_close_mean=(
            "far_boundary_close_rate",
            "mean"
        ),

        random_reversal_mean=(
            "reversal_025_atr_rate",
            "mean"
        )

    ).reset_index()

    actual = summary[
        summary["interval_type"] == "Original Region"
    ].drop(
        columns=["interval_type", "repeat"]
    )

    comparison = comparison.merge(
        actual,
        on=["horizon", "approach"],
        how="left"
    )

    comparison["entry_rate_difference"] = (
        comparison["entry_rate"]
        - comparison["random_entry_rate_mean"]
    )

    comparison["traversal_rate_difference"] = (
        comparison["full_traversal_rate"]
        - comparison["random_full_traversal_mean"]
    )

    comparison["far_close_rate_difference"] = (
        comparison["far_boundary_close_rate"]
        - comparison["random_far_close_mean"]
    )

    comparison["reversal_rate_difference"] = (
        comparison["reversal_025_atr_rate"]
        - comparison["random_reversal_mean"]
    )

    comparison.to_csv(
        OUTPUT_COMPARISON,
        index=False
    )

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    print("\n" + "=" * 95)

    print(
        "V14 ORIGINAL REGIONS VS RANDOM CONTROL INTERVALS"
    )

    print("=" * 95)

    display_columns = [

        "horizon",
        "approach",

        "entry_rate",
        "random_entry_rate_mean",
        "entry_rate_difference",

        "full_traversal_rate",
        "random_full_traversal_mean",
        "traversal_rate_difference",

        "far_boundary_close_rate",
        "random_far_close_mean",
        "far_close_rate_difference",

        "reversal_025_atr_rate",
        "random_reversal_mean",
        "reversal_rate_difference"

    ]

    print(
        comparison[
            display_columns
        ].round(3).to_string(index=False)
    )

    # --------------------------------------------------------
    # COMPLETION
    # --------------------------------------------------------

    print("\nOUTPUT FILES")

    print(OUTPUT_DETAIL)
    print(OUTPUT_SUMMARY)
    print(OUTPUT_COMPARISON)

    print("\nV14 ANALYSIS COMPLETE.")


if __name__ == "__main__":

    main()