import pandas as pd
import numpy as np

from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

INPUT_FILE = Path("data/processed/zone_history.csv")

OUTPUT_DIR = Path("data/processed")

PROXIMITY_THRESHOLDS = [0.15, 0.25, 0.35]

MAX_REGION_WIDTH_ATR = 1.0

MIN_ZONES_PER_REGION = 2


# ==========================================
# LOAD HISTORICAL ZONES
# ==========================================

def load_zone_history():

    print("Loading historical zone snapshots...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "index",
        "zone_id",
        "zone_type",
        "status",
        "lower",
        "upper",
        "middle",
        "touches",
        "tolerance",
        "time",
        "atr",
        "width_atr",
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

    numeric_columns = [
        "index",
        "zone_id",
        "lower",
        "upper",
        "middle",
        "touches",
        "tolerance",
        "atr",
        "width_atr",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=[
            "index",
            "zone_id",
            "lower",
            "upper",
            "middle",
            "atr",
        ]
    )

    print(f"Total snapshots: {len(df):,}")

    print(
        f"Unique zones: {df['zone_id'].nunique():,}"
    )

    return df


# ==========================================
# FIND COMPATIBLE REGION
# ==========================================

def find_compatible_region(
    zone,
    regions,
    proximity_limit,
    max_width
):

    compatible = []

    for region_index, region in enumerate(regions):

        # Compare the new zone with every existing
        # member to prevent unrestricted chaining.

        distances = [
            abs(zone["middle"] - member["middle"])
            for member in region["members"]
        ]

        if not all(
            distance <= proximity_limit
            for distance in distances
        ):
            continue

        proposed_lower = min(
            region["lower"],
            zone["lower"]
        )

        proposed_upper = max(
            region["upper"],
            zone["upper"]
        )

        proposed_width = (
            proposed_upper - proposed_lower
        )

        if proposed_width > max_width:
            continue

        average_distance = np.mean(distances)

        compatible.append(
            (
                average_distance,
                region_index
            )
        )

    if not compatible:
        return None

    compatible.sort()

    return compatible[0][1]


# ==========================================
# BUILD REGIONS FOR ONE CANDLE
# ==========================================

def build_regions_for_candle(
    candle_zones,
    threshold
):

    if candle_zones.empty:
        return []

    atr = candle_zones["atr"].iloc[0]

    if pd.isna(atr) or atr <= 0:
        return []

    proximity_limit = threshold * atr

    max_width = MAX_REGION_WIDTH_ATR * atr

    # Process zones in price order.

    candle_zones = candle_zones.sort_values(
        ["middle", "zone_id"]
    )

    regions = []

    for _, row in candle_zones.iterrows():

        zone = row.to_dict()

        region_index = find_compatible_region(
            zone,
            regions,
            proximity_limit,
            max_width
        )

        if region_index is None:

            regions.append(
                {
                    "members": [zone],

                    "lower": zone["lower"],

                    "upper": zone["upper"],
                }
            )

        else:

            region = regions[region_index]

            region["members"].append(zone)

            region["lower"] = min(
                region["lower"],
                zone["lower"]
            )

            region["upper"] = max(
                region["upper"],
                zone["upper"]
            )

    return [
        region
        for region in regions
        if len(region["members"]) >= MIN_ZONES_PER_REGION
    ]


# ==========================================
# CALCULATE REGION STATISTICS
# ==========================================

def calculate_region_statistics(
    region,
    candle_index,
    timestamp,
    atr,
    threshold,
    region_number
):

    members = region["members"]

    lower = min(
        member["lower"]
        for member in members
    )

    upper = max(
        member["upper"]
        for member in members
    )

    middle = (lower + upper) / 2

    width = upper - lower

    zone_types = [
        member["zone_type"]
        for member in members
    ]

    support_count = zone_types.count("support")

    resistance_count = zone_types.count("resistance")

    if support_count > 0 and resistance_count > 0:

        composition = "Mixed"

    elif support_count > 0:

        composition = "Support"

    else:

        composition = "Resistance"

    zone_ids = sorted(
        int(member["zone_id"])
        for member in members
    )

    total_touches = sum(
        int(member["touches"])
        if pd.notna(member["touches"])
        else 0
        for member in members
    )

    average_touches = np.mean(
        [
            member["touches"]
            for member in members
            if pd.notna(member["touches"])
        ]
    )

    return {

        "index": candle_index,

        "time": timestamp,

        "region_id": (
            f"{candle_index}_{region_number}"
        ),

        "proximity_threshold_atr": threshold,

        "zone_count": len(members),

        "zone_ids": ",".join(
            map(str, zone_ids)
        ),

        "composition": composition,

        "support_count": support_count,

        "resistance_count": resistance_count,

        "lower": lower,

        "upper": upper,

        "middle": middle,

        "width": width,

        "width_atr": width / atr,

        "atr": atr,

        "total_touches": total_touches,

        "average_touches": average_touches,

        "centre_distance_max_atr": max(
            abs(member["middle"] - middle) / atr
            for member in members
        ),

        "interval_overlap_count": sum(
            1
            for i in range(len(members))
            for j in range(i + 1, len(members))
            if (
                members[i]["lower"] <= members[j]["upper"]
                and members[j]["lower"] <= members[i]["upper"]
            )
        ),

    }


# ==========================================
# BUILD HISTORICAL REGION SNAPSHOTS
# ==========================================

def build_region_history(
    df,
    threshold
):

    print(
        f"\nProcessing proximity threshold: "
        f"{threshold} ATR"
    )

    active = df[
        df["status"] == "active"
    ].copy()

    active = active.sort_values(
        ["index", "middle"]
    )

    output = []

    candle_groups = active.groupby(
        "index",
        sort=True
    )

    total_candles = len(candle_groups)

    for count, (candle_index, candle_zones) in enumerate(
        candle_groups,
        start=1
    ):

        if count % 10000 == 0:

            print(
                f"Processed {count:,} / "
                f"{total_candles:,} candles"
            )

        regions = build_regions_for_candle(
            candle_zones,
            threshold
        )

        if not regions:
            continue

        atr = candle_zones["atr"].iloc[0]

        timestamp = candle_zones["time"].iloc[0]

        for region_number, region in enumerate(
            regions,
            start=1
        ):

            result = calculate_region_statistics(
                region,
                candle_index,
                timestamp,
                atr,
                threshold,
                region_number
            )

            output.append(result)

    return pd.DataFrame(output)


# ==========================================
# PRINT DIAGNOSTICS
# ==========================================

def print_diagnostics(df, threshold):

    print("\n" + "=" * 70)

    print(
        f"CONSOLIDATED REGION RESULTS "
        f"| THRESHOLD {threshold} ATR"
    )

    print("=" * 70)

    if df.empty:

        print("No consolidated regions found.")

        return

    print(
        f"\nTotal region snapshots: {len(df):,}"
    )

    print(
        f"Unique snapshot region IDs: "
        f"{df['region_id'].nunique():,}"
    )

    print(
        f"Average zones per region: "
        f"{df['zone_count'].mean():.2f}"
    )

    print(
        f"Median zones per region: "
        f"{df['zone_count'].median():.2f}"
    )

    print("\nREGION WIDTH DISTRIBUTION")

    print(
        df["width_atr"].describe(
            percentiles=[
                0.25,
                0.50,
                0.75,
                0.90,
                0.95,
                0.99
            ]
        ).to_string()
    )

    print("\nREGION COMPOSITION")

    print(
        df["composition"].value_counts().to_string()
    )

    print("\nZONE COUNT DISTRIBUTION")

    print(
        df["zone_count"].value_counts(
            sort=False
        ).sort_index().to_string()
    )

    print("\nREGIONS PER CANDLE")

    regions_per_candle = (
        df.groupby("index")
        .size()
    )

    print(
        regions_per_candle.describe().to_string()
    )


# ==========================================
# MAIN
# ==========================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_zone_history()

    comparison = []

    for threshold in PROXIMITY_THRESHOLDS:

        region_history = build_region_history(
            df,
            threshold
        )

        print_diagnostics(
            region_history,
            threshold
        )

        output_file = OUTPUT_DIR / (
            f"consolidated_regions_"
            f"{str(threshold).replace('.', '_')}atr.csv"
        )

        region_history.to_csv(
            output_file,
            index=False
        )

        print(
            f"\nSaved: {output_file}"
        )

        comparison.append(
            {
                "threshold_atr": threshold,

                "region_snapshots": len(
                    region_history
                ),

                "unique_candles_with_regions": (
                    region_history["index"].nunique()
                    if not region_history.empty
                    else 0
                ),

                "average_zones_per_region": (
                    region_history["zone_count"].mean()
                    if not region_history.empty
                    else 0
                ),

                "average_region_width_atr": (
                    region_history["width_atr"].mean()
                    if not region_history.empty
                    else 0
                ),

                "median_region_width_atr": (
                    region_history["width_atr"].median()
                    if not region_history.empty
                    else 0
                ),

                "mixed_region_snapshots": (
                    int(
                        (
                            region_history["composition"]
                            == "Mixed"
                        ).sum()
                    )
                    if not region_history.empty
                    else 0
                ),

            }
        )

    comparison_df = pd.DataFrame(comparison)

    comparison_file = (
        OUTPUT_DIR
        / "consolidated_region_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_file,
        index=False
    )

    print("\n" + "=" * 70)

    print("PROXIMITY THRESHOLD COMPARISON")

    print("=" * 70)

    print(
        comparison_df.to_string(index=False)
    )

    print(
        f"\nSaved comparison: {comparison_file}"
    )

    print("\nVALIDATION COMPLETE.")


if __name__ == "__main__":

    main()