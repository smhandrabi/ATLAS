from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V20.25
# ZONE IDENTITY AND GEOMETRIC PERSISTENCE AUDIT
# ============================================================

BASE_DIR = Path("data/processed/v19")
REGION_DIR = BASE_DIR / "v20_11" / "regions"

MARKET_FILE = BASE_DIR / "validation_market_v19.csv"

OUTPUT_DIR = BASE_DIR / "v20_25_zone_geometric_persistence"

VALIDATION_START_INDEX = 94932

THRESHOLDS = ["015", "025", "035"]

LAGS = [1, 3, 6, 12]

TIME_BLOCK_SIZE = 1440

ATR_Q25 = 2.126228
ATR_Q50 = 3.343632
ATR_Q75 = 5.322673


# ============================================================
# LOADING
# ============================================================

def require_columns(df, required, label):
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{label} missing columns: {sorted(missing)}"
        )


def load_market():
    market = pd.read_csv(MARKET_FILE)

    require_columns(
        market,
        {"time", "close"},
        "Validation market",
    )

    market["time"] = pd.to_datetime(
        market["time"],
        errors="raise",
    )

    market["close"] = pd.to_numeric(
        market["close"],
        errors="raise",
    )

    return market.reset_index(drop=True)


def load_regions(threshold):
    path = REGION_DIR / (
        f"validation_regions_{threshold}.csv"
    )

    regions = pd.read_csv(path)

    required = {
        "index",
        "time",
        "region_id",
        "zone_ids",
        "lower",
        "upper",
        "atr",
    }

    require_columns(
        regions,
        required,
        path.name,
    )

    numeric_columns = [
        "index",
        "lower",
        "upper",
        "atr",
    ]

    for column in numeric_columns:
        regions[column] = pd.to_numeric(
            regions[column],
            errors="raise",
        )

    regions["index"] = regions["index"].astype(int)

    regions["time"] = pd.to_datetime(
        regions["time"],
        errors="raise",
    )

    if regions["region_id"].duplicated().any():
        raise ValueError(
            f"Duplicate region IDs in {path.name}"
        )

    return regions


# ============================================================
# ZONE IDS
# ============================================================

def parse_zone_ids(value):
    if pd.isna(value):
        return frozenset()

    return frozenset(
        item.strip()
        for item in str(value).split(",")
        if item.strip()
    )


# ============================================================
# VOLATILITY BINS
# ============================================================

def volatility_bin(atr):
    if not np.isfinite(atr):
        return None

    if atr < ATR_Q25:
        return "Q1_Low"

    if atr < ATR_Q50:
        return "Q2_Lower_Middle"

    if atr < ATR_Q75:
        return "Q3_Upper_Middle"

    return "Q4_High"


# ============================================================
# ALIGNMENT
# ============================================================

def validate_alignment(regions, market):
    positions = (
        regions["index"].to_numpy()
        - VALIDATION_START_INDEX
    )

    if np.any(positions < 0):
        raise ValueError(
            "Region index precedes validation start."
        )

    if np.any(positions >= len(market)):
        raise ValueError(
            "Region index exceeds validation market."
        )

    market_times = (
        market["time"]
        .iloc[positions]
        .reset_index(drop=True)
    )

    region_times = (
        regions["time"]
        .reset_index(drop=True)
    )

    if not np.array_equal(
        market_times.to_numpy(),
        region_times.to_numpy(),
    ):
        raise ValueError(
            "Region timestamps do not align with market."
        )


# ============================================================
# PREPARE REGION OBSERVATIONS
# ============================================================

def prepare_observations(regions, market):
    positions = (
        regions["index"].to_numpy()
        - VALIDATION_START_INDEX
    )

    observations = regions.copy()

    observations["close"] = (
        market["close"]
        .iloc[positions]
        .to_numpy()
    )

    observations["approach"] = np.where(
        observations["close"] > observations["upper"],
        "From Above",
        np.where(
            observations["close"] < observations["lower"],
            "From Below",
            "Already Inside",
        ),
    )

    observations["distance"] = np.where(
        observations["approach"] == "From Above",
        observations["close"] - observations["upper"],
        np.where(
            observations["approach"] == "From Below",
            observations["lower"] - observations["close"],
            np.nan,
        ),
    )

    observations["distance_atr"] = (
        observations["distance"]
        / observations["atr"]
    )

    observations["volatility_bin"] = (
        observations["atr"].apply(volatility_bin)
    )

    observations["time_block"] = (
        (
            observations["index"]
            - VALIDATION_START_INDEX
        )
        // TIME_BLOCK_SIZE
    ).astype(int)

    observations["zone_id_set"] = (
        observations["zone_ids"].apply(parse_zone_ids)
    )

    observations = observations[
        observations["approach"].isin(
            ["From Above", "From Below"]
        )
    ].copy()

    observations = observations[
        np.isfinite(observations["distance_atr"])
        & (observations["distance_atr"] > 0)
        & np.isfinite(observations["atr"])
        & (observations["atr"] > 0)
    ].copy()

    observations = observations[
        observations["zone_id_set"].map(len) > 0
    ].copy()

    observations["observation_id"] = np.arange(
        len(observations)
    )

    return observations


# ============================================================
# PAIR OBSERVATIONS AT EXACT LAGS
# ============================================================

def build_pairs(observations, threshold):
    grouped = {
        int(index): group
        for index, group in observations.groupby("index")
    }

    records = []

    for lag in LAGS:
        print(f"  Processing lag {lag}...")

        for current_index in sorted(grouped):
            previous_index = current_index - lag

            previous_group = grouped.get(previous_index)

            if previous_group is None:
                continue

            current_group = grouped[current_index]

            # Do not compare observations across time blocks.
            current_block = (
                current_index - VALIDATION_START_INDEX
            ) // TIME_BLOCK_SIZE

            previous_block = (
                previous_index - VALIDATION_START_INDEX
            ) // TIME_BLOCK_SIZE

            if current_block != previous_block:
                continue

            previous_by_stratum = {}

            for previous in previous_group.itertuples():
                key = (
                    previous.approach,
                    previous.volatility_bin,
                )

                previous_by_stratum.setdefault(
                    key,
                    [],
                ).append(previous)

            for current in current_group.itertuples():
                key = (
                    current.approach,
                    current.volatility_bin,
                )

                candidates = previous_by_stratum.get(
                    key,
                    [],
                )

                for previous in candidates:
                    shared = (
                        current.zone_id_set
                        & previous.zone_id_set
                    )

                    union = (
                        current.zone_id_set
                        | previous.zone_id_set
                    )

                    jaccard = (
                        len(shared) / len(union)
                        if union else np.nan
                    )

                    distance_change = (
                        current.distance_atr
                        - previous.distance_atr
                    )

                    records.append({
                        "threshold": threshold,
                        "lag_candles": lag,
                        "lag_minutes": lag * 5,

                        "previous_index": previous_index,
                        "current_index": current_index,

                        "time_block": current_block,

                        "approach": current.approach,
                        "volatility_bin": (
                            current.volatility_bin
                        ),

                        "previous_region_id": (
                            previous.region_id
                        ),

                        "current_region_id": (
                            current.region_id
                        ),

                        "previous_observation_id": (
                            previous.observation_id
                        ),

                        "current_observation_id": (
                            current.observation_id
                        ),

                        "previous_distance_atr": (
                            previous.distance_atr
                        ),

                        "current_distance_atr": (
                            current.distance_atr
                        ),

                        "distance_change_atr": (
                            distance_change
                        ),

                        "absolute_distance_change_atr": (
                            abs(distance_change)
                        ),

                        "shared_zone_count": len(shared),

                        "previous_zone_count": len(
                            previous.zone_id_set
                        ),

                        "current_zone_count": len(
                            current.zone_id_set
                        ),

                        "zone_jaccard": jaccard,

                        "identity_relation": (
                            "Shared"
                            if shared
                            else "Not_Shared"
                        ),
                    })

    return pd.DataFrame(records)


# ============================================================
# SUMMARY
# ============================================================

def summarize_pairs(pairs):
    if pairs.empty:
        return pd.DataFrame()

    grouped = pairs.groupby(
        [
            "threshold",
            "lag_candles",
            "approach",
            "volatility_bin",
            "identity_relation",
        ],
        dropna=False,
    )

    summary = grouped.agg(
        pair_count=(
            "absolute_distance_change_atr",
            "size",
        ),

        mean_absolute_change_atr=(
            "absolute_distance_change_atr",
            "mean",
        ),

        median_absolute_change_atr=(
            "absolute_distance_change_atr",
            "median",
        ),

        mean_signed_change_atr=(
            "distance_change_atr",
            "mean",
        ),

        std_signed_change_atr=(
            "distance_change_atr",
            "std",
        ),

        mean_previous_distance_atr=(
            "previous_distance_atr",
            "mean",
        ),

        mean_current_distance_atr=(
            "current_distance_atr",
            "mean",
        ),

        mean_zone_jaccard=(
            "zone_jaccard",
            "mean",
        ),
    ).reset_index()

    return summary


# ============================================================
# DIRECT SHARED VS NON-SHARED COMPARISON
# ============================================================

def build_comparisons(summary):
    if summary.empty:
        return pd.DataFrame()

    records = []

    keys = [
        "threshold",
        "lag_candles",
        "approach",
        "volatility_bin",
    ]

    for key, group in summary.groupby(
        keys,
        dropna=False,
    ):
        shared = group[
            group["identity_relation"] == "Shared"
        ]

        non_shared = group[
            group["identity_relation"] == "Not_Shared"
        ]

        if shared.empty or non_shared.empty:
            continue

        shared_row = shared.iloc[0]
        non_shared_row = non_shared.iloc[0]

        shared_change = (
            shared_row["mean_absolute_change_atr"]
        )

        non_shared_change = (
            non_shared_row["mean_absolute_change_atr"]
        )

        records.append({
            "threshold": key[0],
            "lag_candles": key[1],
            "approach": key[2],
            "volatility_bin": key[3],

            "shared_pair_count": (
                shared_row["pair_count"]
            ),

            "non_shared_pair_count": (
                non_shared_row["pair_count"]
            ),

            "shared_mean_absolute_change_atr": (
                shared_change
            ),

            "non_shared_mean_absolute_change_atr": (
                non_shared_change
            ),

            "difference_shared_minus_non_shared": (
                shared_change - non_shared_change
            ),

            "ratio_shared_to_non_shared": (
                shared_change / non_shared_change
                if non_shared_change > 0
                else np.nan
            ),
        })

    return pd.DataFrame(records)


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print(
        "ATLAS V20.25 - ZONE IDENTITY AND "
        "GEOMETRIC PERSISTENCE AUDIT"
    )
    print("=" * 78)

    market = load_market()

    print(
        f"\nValidation market candles: {len(market):,}"
    )

    all_pairs = []
    all_summaries = []
    all_comparisons = []

    for threshold in THRESHOLDS:
        print("\n" + "-" * 78)
        print(f"THRESHOLD: {threshold}")
        print("-" * 78)

        regions = load_regions(threshold)

        validate_alignment(
            regions,
            market,
        )

        observations = prepare_observations(
            regions,
            market,
        )

        print(
            f"Eligible region observations: "
            f"{len(observations):,}"
        )

        pairs = build_pairs(
            observations,
            threshold,
        )

        print(
            f"Matched observation pairs: {len(pairs):,}"
        )

        summary = summarize_pairs(pairs)

        comparisons = build_comparisons(summary)

        pairs.to_csv(
            OUTPUT_DIR
            / f"v20_25_pairs_{threshold}.csv",
            index=False,
        )

        summary.to_csv(
            OUTPUT_DIR
            / f"v20_25_summary_{threshold}.csv",
            index=False,
        )

        comparisons.to_csv(
            OUTPUT_DIR
            / f"v20_25_comparison_{threshold}.csv",
            index=False,
        )

        all_pairs.append(pairs)
        all_summaries.append(summary)
        all_comparisons.append(comparisons)

        print("\nShared vs non-shared comparisons:")

        if comparisons.empty:
            print("No comparable strata.")
        else:
            print(
                comparisons[
                    [
                        "lag_candles",
                        "approach",
                        "volatility_bin",
                        "shared_pair_count",
                        "non_shared_pair_count",
                        "shared_mean_absolute_change_atr",
                        "non_shared_mean_absolute_change_atr",
                        "difference_shared_minus_non_shared",
                    ]
                ].to_string(index=False)
            )

    pd.concat(
        all_pairs,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "v20_25_combined_pairs.csv",
        index=False,
    )

    pd.concat(
        all_summaries,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "v20_25_combined_summary.csv",
        index=False,
    )

    pd.concat(
        all_comparisons,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "v20_25_combined_comparison.csv",
        index=False,
    )

    print("\n" + "=" * 78)
    print("V20.25 COMPLETED")
    print("=" * 78)

    print(f"\nOutput directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()