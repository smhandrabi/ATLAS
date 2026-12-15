from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V20.26
# REGION GEOMETRIC PERSISTENCE
# ============================================================

BASE_DIR = Path("data/processed/v19")

REGION_DIR = BASE_DIR / "v20_11" / "regions"

OUTPUT_DIR = (
    BASE_DIR / "v20_26_region_geometric_persistence"
)

VALIDATION_START_INDEX = 94932

THRESHOLDS = ["015", "025", "035"]

LAGS = [1, 3, 6, 12]

TIME_BLOCK_SIZE = 1440

# Maximum interval separation for candidate matching.
# Expressed in current ATR units.
MAX_MATCH_DISTANCE_ATR = 2.0


# ============================================================
# LOADING
# ============================================================

def load_regions(threshold):

    path = REGION_DIR / (
        f"validation_regions_{threshold}.csv"
    )

    df = pd.read_csv(path)

    required = {
        "index",
        "time",
        "region_id",
        "zone_ids",
        "lower",
        "upper",
        "middle",
        "width",
        "atr",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    for col in [
        "index",
        "lower",
        "upper",
        "middle",
        "width",
        "atr",
    ]:

        df[col] = pd.to_numeric(
            df[col],
            errors="raise",
        )

    df["index"] = df["index"].astype(int)

    df["time"] = pd.to_datetime(
        df["time"],
        errors="raise",
    )

    if df["region_id"].duplicated().any():

        raise ValueError(
            "Duplicate region IDs."
        )

    if (
        (df["upper"] < df["lower"]).any()
        or (df["atr"] <= 0).any()
    ):

        raise ValueError(
            "Invalid region geometry."
        )

    df["zone_id_set"] = df["zone_ids"].apply(
        lambda x: frozenset(
            item.strip()
            for item in str(x).split(",")
            if item.strip()
        )
    )

    return df


# ============================================================
# GEOMETRIC METRICS
# ============================================================

def calculate_geometry(previous, current):

    previous_lower = previous.lower
    previous_upper = previous.upper

    current_lower = current.lower
    current_upper = current.upper

    atr = current.atr

    intersection = max(
        0.0,
        min(previous_upper, current_upper)
        - max(previous_lower, current_lower),
    )

    union = (
        max(previous_upper, current_upper)
        - min(previous_lower, current_lower)
    )

    iou = (
        intersection / union
        if union > 0
        else np.nan
    )

    shared = (
        previous.zone_id_set
        & current.zone_id_set
    )

    zone_union = (
        previous.zone_id_set
        | current.zone_id_set
    )

    zone_jaccard = (
        len(shared) / len(zone_union)
        if zone_union
        else np.nan
    )

    midpoint_change = (
        current.middle - previous.middle
    )

    lower_change = (
        current_lower - previous_lower
    )

    upper_change = (
        current_upper - previous_upper
    )

    width_change = (
        current.width - previous.width
    )

    return {

        "lower_displacement_atr": (
            lower_change / atr
        ),

        "upper_displacement_atr": (
            upper_change / atr
        ),

        "midpoint_displacement_atr": (
            abs(midpoint_change) / atr
        ),

        "width_change_atr": (
            width_change / atr
        ),

        "absolute_width_change_atr": (
            abs(width_change) / atr
        ),

        "geometric_iou": iou,

        "shared_zone_count": len(shared),

        "zone_jaccard": zone_jaccard,

        "identity_relation": (
            "Shared"
            if shared
            else "Not_Shared"
        ),

        "candidate_distance_atr": (
            abs(midpoint_change) / atr
        ),
    }


# ============================================================
# REGION MATCHING
# ============================================================

def build_pairs(df, threshold):

    grouped = {
        int(index): group
        for index, group in df.groupby("index")
    }

    records = []

    for lag in LAGS:

        print(f"  Processing lag {lag}...")

        for current_index in sorted(grouped):

            previous_index = current_index - lag

            previous_group = grouped.get(
                previous_index
            )

            if previous_group is None:
                continue

            current_group = grouped[current_index]

            current_block = (
                current_index - VALIDATION_START_INDEX
            ) // TIME_BLOCK_SIZE

            previous_block = (
                previous_index - VALIDATION_START_INDEX
            ) // TIME_BLOCK_SIZE

            if current_block != previous_block:
                continue

            for current in current_group.itertuples():

                candidates = []

                for previous in previous_group.itertuples():

                    metrics = calculate_geometry(
                        previous,
                        current,
                    )

                    if (
                        metrics["candidate_distance_atr"]
                        > MAX_MATCH_DISTANCE_ATR
                    ):
                        continue

                    candidates.append(
                        (previous, metrics)
                    )

                if not candidates:
                    continue

                # Nearest previous region by midpoint.
                # Deterministic tie-breaking by region ID.
                candidates.sort(
                    key=lambda x: (
                        x[1]["candidate_distance_atr"],
                        str(x[0].region_id),
                    )
                )

                previous, metrics = candidates[0]

                records.append({

                    "threshold": threshold,

                    "lag_candles": lag,

                    "previous_index": previous_index,

                    "current_index": current_index,

                    "time_block": current_block,

                    "previous_region_id": (
                        previous.region_id
                    ),

                    "current_region_id": (
                        current.region_id
                    ),

                    "previous_lower": previous.lower,

                    "current_lower": current.lower,

                    "previous_upper": previous.upper,

                    "current_upper": current.upper,

                    "previous_middle": previous.middle,

                    "current_middle": current.middle,

                    "previous_width": previous.width,

                    "current_width": current.width,

                    "previous_atr": previous.atr,

                    "current_atr": current.atr,

                    **metrics,

                })

    return pd.DataFrame(records)


# ============================================================
# SUMMARY
# ============================================================

def summarize(pairs):

    if pairs.empty:
        return pd.DataFrame()

    keys = [
        "threshold",
        "lag_candles",
        "identity_relation",
    ]

    return (

        pairs.groupby(
            keys,
            dropna=False,
        )

        .agg(

            pair_count=(
                "geometric_iou",
                "size",
            ),

            mean_geometric_iou=(
                "geometric_iou",
                "mean",
            ),

            median_geometric_iou=(
                "geometric_iou",
                "median",
            ),

            mean_midpoint_displacement_atr=(
                "midpoint_displacement_atr",
                "mean",
            ),

            median_midpoint_displacement_atr=(
                "midpoint_displacement_atr",
                "median",
            ),

            mean_lower_displacement_atr=(
                "lower_displacement_atr",
                lambda x: x.abs().mean(),
            ),

            mean_upper_displacement_atr=(
                "upper_displacement_atr",
                lambda x: x.abs().mean(),
            ),

            mean_absolute_width_change_atr=(
                "absolute_width_change_atr",
                "mean",
            ),

            mean_zone_jaccard=(
                "zone_jaccard",
                "mean",
            ),

        )

        .reset_index()
    )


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
        "ATLAS V20.26 - REGION GEOMETRIC PERSISTENCE"
    )

    print("=" * 78)

    all_pairs = []

    all_summaries = []

    for threshold in THRESHOLDS:

        print("\n" + "-" * 78)

        print(f"THRESHOLD: {threshold}")

        print("-" * 78)

        regions = load_regions(threshold)

        print(
            f"Region observations: {len(regions):,}"
        )

        pairs = build_pairs(
            regions,
            threshold,
        )

        print(
            f"Matched region pairs: {len(pairs):,}"
        )

        summary = summarize(pairs)

        pairs.to_csv(
            OUTPUT_DIR
            / f"v20_26_pairs_{threshold}.csv",
            index=False,
        )

        summary.to_csv(
            OUTPUT_DIR
            / f"v20_26_summary_{threshold}.csv",
            index=False,
        )

        all_pairs.append(pairs)

        all_summaries.append(summary)

        print("\nGeometric persistence summary:")

        if not summary.empty:

            print(
                summary.to_string(
                    index=False
                )
            )

    pd.concat(
        all_pairs,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "v20_26_combined_pairs.csv",
        index=False,
    )

    pd.concat(
        all_summaries,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "v20_26_combined_summary.csv",
        index=False,
    )

    print("\n" + "=" * 78)

    print("V20.26 COMPLETED")

    print("=" * 78)

    print(f"\nOutput directory: {OUTPUT_DIR}")


if __name__ == "__main__":

    main()