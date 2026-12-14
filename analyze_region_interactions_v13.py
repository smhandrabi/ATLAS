from pathlib import Path

import pandas as pd
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("data/processed")

RAW_FILE = Path("data/raw/XAUUSD_M5.csv")

REGION_FILE = (
    DATA_DIR / "consolidated_regions_v2_0_25atr.csv"
)

OUTPUT_FILE = (
    DATA_DIR / "region_interactions_v13.csv"
)

SUMMARY_FILE = (
    DATA_DIR / "region_interaction_summary_v13.csv"
)

HORIZONS = [3, 6, 12]

REVERSAL_THRESHOLD_ATR = 0.25

EPSILON = 1e-9


# ============================================================
# LOAD MARKET DATA
# ============================================================

def load_market_data():

    print("Loading historical market data...")

    df = pd.read_csv(RAW_FILE)

    # Standardize column names.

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

    for col in required:

        if col not in df.columns:

            raise ValueError(
                f"Missing market-data column: {col}"
            )

    for col in required:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(
        subset=required
    ).reset_index(drop=True)

    print("Market candles:", len(df))

    return df


# ============================================================
# LOAD CONSOLIDATED REGIONS
# ============================================================

def load_regions():

    print("\nLoading consolidated regions...")

    regions = pd.read_csv(
        REGION_FILE
    )

    print("Region observations:", len(regions))

    required = [
        "index",
        "region_id",
        "lower",
        "upper",
        "middle",
        "width",
        "width_atr",
        "atr"
    ]

    for col in required:

        if col not in regions.columns:

            raise ValueError(
                f"Missing region column: {col}"
            )

    regions["index"] = pd.to_numeric(
        regions["index"],
        errors="coerce"
    )

    regions = regions.dropna(
        subset=["index"]
    ).copy()

    regions["index"] = (
        regions["index"].astype(int)
    )

    return regions


# ============================================================
# CLASSIFY APPROACH DIRECTION
# ============================================================

def classify_approach(close, lower, upper):

    if close > upper:

        return "From Above"

    if close < lower:

        return "From Below"

    return "Already Inside"


# ============================================================
# ANALYSE ONE REGION OBSERVATION
# ============================================================

def analyse_region(region, market):

    index = int(region["index"])

    lower = float(region["lower"])

    upper = float(region["upper"])

    middle = float(region["middle"])

    atr = float(region["atr"])

    width = upper - lower

    if atr <= 0 or width < -EPSILON:

        return []

    if index < 0 or index >= len(market):

        return []

    current_close = float(
        market.iloc[index]["close"]
    )

    approach = classify_approach(
        current_close,
        lower,
        upper
    )

    # We only analyse regions approached from outside.

    if approach == "Already Inside":

        return []

    results = []

    for horizon in HORIZONS:

        record = {

            "index": index,

            "region_id": region["region_id"],

            "approach": approach,

            "lower": lower,

            "upper": upper,

            "middle": middle,

            "width": width,

            "atr": atr,

            "width_atr": width / atr,

            "horizon": horizon,

            "entered": False,

            "entry_index": np.nan,

            "entry_delay": np.nan,

            "fully_traversed": False,

            "closed_beyond_far_boundary": False,

            "reversed_025_atr": False,

            "post_entry_max_reversal_atr": np.nan,

            "post_entry_max_penetration_atr": np.nan,

            "post_entry_close_reversal_atr": np.nan

        }

        # Future candles only.

        future = market.iloc[
            index + 1:index + horizon + 1
        ]

        if len(future) < horizon:

            results.append(record)

            continue

        # ----------------------------------------------------
        # Find first interaction with region
        # ----------------------------------------------------

        entry_position = None

        for position, (_, candle) in enumerate(
            future.iterrows()
        ):

            candle_high = float(candle["high"])

            candle_low = float(candle["low"])

            intersects = (
                candle_high >= lower
                and candle_low <= upper
            )

            if intersects:

                entry_position = position

                break

        if entry_position is None:

            results.append(record)

            continue

        entry_candle = future.iloc[
            entry_position
        ]

        record["entered"] = True

        record["entry_index"] = (
            index + 1 + entry_position
        )

        record["entry_delay"] = (
            entry_position + 1
        )

        # ----------------------------------------------------
        # Determine full traversal
        # ----------------------------------------------------

        if approach == "From Above":

            traversed = (
                float(entry_candle["low"])
                <= lower
            )

        else:

            traversed = (
                float(entry_candle["high"])
                >= upper
            )

        record["fully_traversed"] = traversed

        # ----------------------------------------------------
        # Analyse all candles from first entry onward
        # ----------------------------------------------------

        post_entry = future.iloc[
            entry_position:
        ]

        if approach == "From Above":

            # Far boundary is the lower boundary.

            far_close = (
                post_entry["close"] < lower
            ).any()

            max_reversal = (
                post_entry["high"].max() - upper
            ) / atr

            max_penetration = (
                upper - post_entry["low"].min()
            ) / atr

            close_reversal = (
                post_entry["close"].max() - upper
            ) / atr

            reversal = (
                post_entry["close"]
                >= upper + REVERSAL_THRESHOLD_ATR * atr
            ).any()

        else:

            # Far boundary is the upper boundary.

            far_close = (
                post_entry["close"] > upper
            ).any()

            max_reversal = (
                lower - post_entry["low"].min()
            ) / atr

            max_penetration = (
                post_entry["high"].max() - lower
            ) / atr

            close_reversal = (
                lower - post_entry["close"].min()
            ) / atr

            reversal = (
                post_entry["close"]
                <= lower - REVERSAL_THRESHOLD_ATR * atr
            ).any()

        record["closed_beyond_far_boundary"] = (
            far_close
        )

        record["reversed_025_atr"] = reversal

        record["post_entry_max_reversal_atr"] = (
            max_reversal
        )

        record["post_entry_max_penetration_atr"] = (
            max_penetration
        )

        record["post_entry_close_reversal_atr"] = (
            close_reversal
        )

        results.append(record)

    return results


# ============================================================
# FULL DATASET
# ============================================================

def analyse_all(regions, market):

    print("\nAnalysing future price interactions...")

    results = []

    total = len(regions)

    for counter, (_, region) in enumerate(
        regions.iterrows(),
        start=1
    ):

        results.extend(
            analyse_region(
                region,
                market
            )
        )

        if counter % 10000 == 0:

            print(
                f"Processed {counter:,} / {total:,}"
            )

    return pd.DataFrame(results)


# ============================================================
# SUMMARY
# ============================================================

def create_summary(df):

    valid = df[
        df["entry_delay"].notna()
    ].copy()

    summaries = []

    for horizon in HORIZONS:

        horizon_data = df[
            df["horizon"] == horizon
        ]

        for approach in [
            "From Above",
            "From Below"
        ]:

            group = horizon_data[
                horizon_data["approach"] == approach
            ]

            entered = group[
                group["entered"]
            ]

            entry_count = len(entered)

            summaries.append({

                "horizon": horizon,

                "approach": approach,

                "observations": len(group),

                "entries": entry_count,

                "entry_rate": (
                    entry_count / len(group)
                    if len(group) else np.nan
                ),

                "full_traversal_rate": (
                    entered["fully_traversed"].mean()
                    if entry_count else np.nan
                ),

                "far_boundary_close_rate": (
                    entered[
                        "closed_beyond_far_boundary"
                    ].mean()
                    if entry_count else np.nan
                ),

                "reversal_025_atr_rate": (
                    entered["reversed_025_atr"].mean()
                    if entry_count else np.nan
                ),

                "mean_entry_delay": (
                    entered["entry_delay"].mean()
                    if entry_count else np.nan
                ),

                "median_entry_delay": (
                    entered["entry_delay"].median()
                    if entry_count else np.nan
                ),

                "mean_max_reversal_atr": (
                    entered[
                        "post_entry_max_reversal_atr"
                    ].mean()
                    if entry_count else np.nan
                ),

                "mean_max_penetration_atr": (
                    entered[
                        "post_entry_max_penetration_atr"
                    ].mean()
                    if entry_count else np.nan
                )

            })

    return pd.DataFrame(summaries)


# ============================================================
# PRINT REPORT
# ============================================================

def print_report(df, summary):

    print("\n" + "=" * 85)

    print("V13 CONSOLIDATED REGION PRICE INTERACTIONS")

    print("=" * 85)

    print("\n1. OBSERVATIONS")

    print("Total region-horizon observations:", len(df))

    print(
        "Unique region snapshots:",
        df["region_id"].nunique()
    )

    print("\n2. APPROACH DISTRIBUTION")

    print(
        df[
            [
                "approach",
                "horizon"
            ]
        ].value_counts().to_string()
    )

    print("\n3. PRICE INTERACTION SUMMARY")

    display = summary.copy()

    percentage_columns = [
        "entry_rate",
        "full_traversal_rate",
        "far_boundary_close_rate",
        "reversal_025_atr_rate"
    ]

    for col in percentage_columns:

        display[col] = (
            display[col] * 100
        )

    print(
        display.round(3).to_string(index=False)
    )

    print("\n4. ENTRY DELAY DISTRIBUTION")

    entered = df[
        df["entered"]
    ]

    if not entered.empty:

        print(
            entered.groupby(
                ["horizon", "approach"]
            )["entry_delay"].describe().round(3).to_string()
        )

    print("\n5. REGIONS WITH NO ENTRY")

    for horizon in HORIZONS:

        group = df[
            df["horizon"] == horizon
        ]

        no_entry = group[
            ~group["entered"]
        ]

        print(
            f"{horizon} candles:",
            len(no_entry),
            "/",
            len(group)
        )


# ============================================================
# MAIN
# ============================================================

def main():

    market = load_market_data()

    regions = load_regions()

    # Ensure region indices refer to valid market candles.

    invalid = regions[
        (regions["index"] < 0)
        |
        (regions["index"] >= len(market))
    ]

    if len(invalid):

        print(
            "\nWARNING: Invalid region indices:",
            len(invalid)
        )

        regions = regions[
            (regions["index"] >= 0)
            &
            (regions["index"] < len(market))
        ].copy()

    result = analyse_all(
        regions,
        market
    )

    if result.empty:

        raise ValueError(
            "No region interaction observations generated."
        )

    summary = create_summary(
        result
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False
    )

    print_report(
        result,
        summary
    )

    print("\nOUTPUT FILES")

    print(OUTPUT_FILE)

    print(SUMMARY_FILE)

    print("\nV13 ANALYSIS COMPLETE.")


if __name__ == "__main__":

    main()