from pathlib import Path
from itertools import combinations

import pandas as pd
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("data/processed")

REGION_FILE = (
    DATA_DIR / "consolidated_regions_v2_0_25atr.csv"
)

ZONE_FILE = (
    DATA_DIR / "zone_history.csv"
)

OUTPUT_FILE = (
    DATA_DIR / "full_region_geometry_v11.csv"
)

SUMMARY_FILE = (
    DATA_DIR / "full_region_geometry_summary_v11.csv"
)

EPSILON = 1e-9


# ============================================================
# HELPERS
# ============================================================

def normalize_id(value):

    if pd.isna(value):
        return None

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    return value


def parse_zone_ids(value):

    if pd.isna(value):
        return []

    return [
        normalize_id(x)
        for x in str(value).split(",")
        if normalize_id(x) is not None
    ]


def interval_gap(a_lower, a_upper, b_lower, b_upper):

    if a_upper < b_lower:
        return b_lower - a_upper

    if b_upper < a_lower:
        return a_lower - b_upper

    return 0.0


def interval_overlap(a_lower, a_upper, b_lower, b_upper):

    intersection = max(
        0.0,
        min(a_upper, b_upper) - max(a_lower, b_lower)
    )

    enclosing = (
        max(a_upper, b_upper)
        - min(a_lower, b_lower)
    )

    if enclosing <= EPSILON:
        return 1.0

    return intersection / enclosing


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("Loading consolidated regions...")

    regions = pd.read_csv(REGION_FILE)

    print("Region observations:", len(regions))

    print("\nLoading original zone history...")

    zones = pd.read_csv(ZONE_FILE)

    print("Zone observations:", len(zones))

    id_col = next(
        (
            col for col in ["zone_id", "id"]
            if col in zones.columns
        ),
        None
    )

    if id_col is None:
        raise ValueError("Could not identify zone ID column.")

    required_region_columns = [
        "index",
        "zone_ids",
        "lower",
        "upper",
        "width",
        "width_atr",
        "atr"
    ]

    required_zone_columns = [
        "index",
        "lower",
        "upper"
    ]

    for col in required_region_columns:

        if col not in regions.columns:
            raise ValueError(
                f"Missing consolidated-region column: {col}"
            )

    for col in required_zone_columns:

        if col not in zones.columns:
            raise ValueError(
                f"Missing original-zone column: {col}"
            )

    regions["index"] = pd.to_numeric(
        regions["index"],
        errors="coerce"
    )

    zones["index"] = pd.to_numeric(
        zones["index"],
        errors="coerce"
    )

    regions = regions.dropna(
        subset=["index"]
    ).copy()

    zones = zones.dropna(
        subset=["index"]
    ).copy()

    regions["index"] = regions["index"].astype(int)

    zones["index"] = zones["index"].astype(int)

    regions["zone_ids_list"] = regions["zone_ids"].apply(
        parse_zone_ids
    )

    zones["_zone_id"] = zones[id_col].map(
        normalize_id
    )

    return regions, zones


# ============================================================
# MATCH ORIGINAL ZONES TO REGION OBSERVATIONS
# ============================================================

def match_zone_snapshots(regions, zones):

    print("\nMatching constituent zones to their exact candles...")

    expanded = regions[
        ["index", "region_id", "zone_ids_list"]
    ].explode("zone_ids_list")

    expanded = expanded.rename(
        columns={
            "zone_ids_list": "_zone_id"
        }
    )

    expanded["_zone_id"] = expanded["_zone_id"].map(
        normalize_id
    )

    expanded = expanded.dropna(
        subset=["_zone_id"]
    )

    zone_columns = [
        "index",
        "_zone_id",
        "lower",
        "upper"
    ]

    if "type" in zones.columns:
        zone_columns.append("type")

    zone_data = zones[zone_columns].copy()

    matched = expanded.merge(
        zone_data,
        on=["index", "_zone_id"],
        how="left",
        indicator=True
    )

    matched["zone_found"] = (
        matched["_merge"] == "both"
    )

    print("Expected constituent-zone snapshots:", len(expanded))

    print(
        "Successfully matched:",
        int(matched["zone_found"].sum())
    )

    print(
        "Missing:",
        int((~matched["zone_found"]).sum())
    )

    return matched


# ============================================================
# ANALYSE ONE CONSOLIDATED REGION
# ============================================================

def analyse_region(region, group):

    index = int(region["index"])

    region_id = region["region_id"]

    atr = float(region["atr"])

    region_lower = float(region["lower"])

    region_upper = float(region["upper"])

    region_width = float(region["width"])

    expected_ids = parse_zone_ids(
        region["zone_ids"]
    )

    valid = group[
        group["zone_found"]
    ].copy()

    valid = valid.dropna(
        subset=["lower", "upper"]
    )

    zone_count = len(expected_ids)

    available_count = len(valid)

    record = {

        "index": index,

        "region_id": region_id,

        "composition": region.get(
            "composition",
            None
        ),

        "atr": atr,

        "region_lower": region_lower,

        "region_upper": region_upper,

        "region_width": region_width,

        "region_width_atr": region["width_atr"],

        "zone_count": zone_count,

        "available_zone_count": available_count,

        "missing_zone_count": (
            zone_count - available_count
        ),

        "pair_count": 0,

        "overlapping_pair_count": 0,

        "separated_pair_count": 0,

        "minimum_pair_gap_atr": np.nan,

        "median_pair_gap_atr": np.nan,

        "maximum_pair_gap_atr": np.nan,

        "minimum_centre_distance_atr": np.nan,

        "median_centre_distance_atr": np.nan,

        "maximum_centre_distance_atr": np.nan,

        "maximum_pair_overlap": np.nan,

        "reconstructed_lower": np.nan,

        "reconstructed_upper": np.nan,

        "reconstructed_width": np.nan,

        "lower_boundary_error": np.nan,

        "upper_boundary_error": np.nan,

        "geometry_match": False

    }

    if available_count == 0 or atr <= 0:
        return record

    lower_values = valid["lower"].astype(float).tolist()

    upper_values = valid["upper"].astype(float).tolist()

    reconstructed_lower = min(lower_values)

    reconstructed_upper = max(upper_values)

    reconstructed_width = (
        reconstructed_upper - reconstructed_lower
    )

    record["reconstructed_lower"] = reconstructed_lower

    record["reconstructed_upper"] = reconstructed_upper

    record["reconstructed_width"] = reconstructed_width

    record["lower_boundary_error"] = (
        reconstructed_lower - region_lower
    )

    record["upper_boundary_error"] = (
        reconstructed_upper - region_upper
    )

    record["geometry_match"] = (
        abs(reconstructed_lower - region_lower) < 0.000001
        and
        abs(reconstructed_upper - region_upper) < 0.000001
    )

    gaps = []

    centre_distances = []

    overlaps = []

    for i, j in combinations(
        range(available_count),
        2
    ):

        a_lower = lower_values[i]

        a_upper = upper_values[i]

        b_lower = lower_values[j]

        b_upper = upper_values[j]

        gap = interval_gap(
            a_lower,
            a_upper,
            b_lower,
            b_upper
        )

        centre_distance = abs(
            (a_lower + a_upper) / 2
            -
            (b_lower + b_upper) / 2
        )

        overlap = interval_overlap(
            a_lower,
            a_upper,
            b_lower,
            b_upper
        )

        gaps.append(gap / atr)

        centre_distances.append(
            centre_distance / atr
        )

        overlaps.append(overlap)

    if gaps:

        record["pair_count"] = len(gaps)

        record["overlapping_pair_count"] = sum(
            x <= EPSILON for x in gaps
        )

        record["separated_pair_count"] = sum(
            x > EPSILON for x in gaps
        )

        record["minimum_pair_gap_atr"] = min(gaps)

        record["median_pair_gap_atr"] = np.median(gaps)

        record["maximum_pair_gap_atr"] = max(gaps)

        record["minimum_centre_distance_atr"] = min(
            centre_distances
        )

        record["median_centre_distance_atr"] = np.median(
            centre_distances
        )

        record["maximum_centre_distance_atr"] = max(
            centre_distances
        )

        record["maximum_pair_overlap"] = max(overlaps)

    return record


# ============================================================
# FULL-DATASET ANALYSIS
# ============================================================

def analyse_all(regions, matched):

    print("\nAnalysing region geometry...")

    groups = {
        key: group
        for key, group in matched.groupby(
            ["index", "region_id"],
            sort=False
        )
    }

    records = []

    total = len(regions)

    for counter, (_, region) in enumerate(
        regions.iterrows(),
        start=1
    ):

        key = (
            int(region["index"]),
            region["region_id"]
        )

        group = groups.get(
            key,
            pd.DataFrame()
        )

        records.append(
            analyse_region(region, group)
        )

        if counter % 10000 == 0:

            print(
                f"Processed {counter:,} / {total:,} regions"
            )

    result = pd.DataFrame(records)

    return result


# ============================================================
# VOLATILITY ANALYSIS
# ============================================================

def volatility_analysis(df):

    valid = df[
        (df["atr"] > 0)
        & df["atr"].notna()
    ].copy()

    valid["volatility_group"] = pd.qcut(
        valid["atr"],
        q=4,
        labels=[
            "Low",
            "Medium-Low",
            "Medium-High",
            "High"
        ],
        duplicates="drop"
    )

    summary = valid.groupby(
        "volatility_group",
        observed=False
    ).agg(

        observations=("region_id", "count"),

        mean_atr=("atr", "mean"),

        mean_region_width_atr=(
            "region_width_atr",
            "mean"
        ),

        median_region_width_atr=(
            "region_width_atr",
            "median"
        ),

        mean_zone_count=(
            "zone_count",
            "mean"
        ),

        mean_pair_gap_atr=(
            "median_pair_gap_atr",
            "mean"
        ),

        geometry_match_rate=(
            "geometry_match",
            "mean"
        )

    ).reset_index()

    return summary


# ============================================================
# PRINT REPORT
# ============================================================

def print_report(df, volatility):

    print("\n" + "=" * 80)
    print("V11 FULL-DATASET CONSOLIDATION GEOMETRY")
    print("=" * 80)

    print("\n1. REGION OBSERVATIONS")

    print("Total:", len(df))

    print(
        "Unique candles:",
        df["index"].nunique()
    )

    print(
        "Unique region IDs:",
        df["region_id"].nunique()
    )

    print("\n2. ZONES PER REGION")

    print(
        df["zone_count"].value_counts().sort_index().to_string()
    )

    print("\n3. REGION WIDTH IN ATR")

    print(
        df["region_width_atr"].describe(
            percentiles=[
                0.10,
                0.25,
                0.50,
                0.75,
                0.90,
                0.95,
                0.99
            ]
        ).round(4).to_string()
    )

    print("\n4. PAIRWISE DISTANCE IN ATR")

    metrics = [

        "minimum_pair_gap_atr",

        "median_pair_gap_atr",

        "maximum_pair_gap_atr",

        "minimum_centre_distance_atr",

        "median_centre_distance_atr",

        "maximum_centre_distance_atr"

    ]

    print(
        df[metrics].describe().round(4).to_string()
    )

    print("\n5. PAIRWISE OVERLAP")

    total_pairs = int(
        df["pair_count"].sum()
    )

    overlapping_pairs = int(
        df["overlapping_pair_count"].sum()
    )

    separated_pairs = int(
        df["separated_pair_count"].sum()
    )

    print("Total pairs:", total_pairs)

    print("Overlapping pairs:", overlapping_pairs)

    print("Separated pairs:", separated_pairs)

    if total_pairs:

        print(
            "Overlap percentage:",
            round(
                overlapping_pairs / total_pairs * 100,
                3
            )
        )

    print("\n6. RECONSTRUCTED GEOMETRY")

    print(
        "Exact geometry matches:",
        int(df["geometry_match"].sum()),
        "/",
        len(df)
    )

    print(
        "Missing constituent-zone snapshots:",
        int(df["missing_zone_count"].sum())
    )

    print("\n7. VOLATILITY GROUPS")

    print(
        volatility.round(4).to_string(index=False)
    )

    print("\n8. WIDEST REGIONS")

    columns = [

        "index",

        "region_id",

        "zone_count",

        "region_width",

        "region_width_atr",

        "maximum_pair_gap_atr",

        "maximum_centre_distance_atr"

    ]

    print(
        df.nlargest(
            15,
            "region_width_atr"
        )[columns].round(4).to_string(index=False)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    regions, zones = load_data()

    matched = match_zone_snapshots(
        regions,
        zones
    )

    result = analyse_all(
        regions,
        matched
    )

    volatility = volatility_analysis(
        result
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False
    )

    volatility.to_csv(
        SUMMARY_FILE,
        index=False
    )

    print_report(
        result,
        volatility
    )

    print("\nOUTPUT FILES")

    print(OUTPUT_FILE)

    print(SUMMARY_FILE)

    print("\nV11 ANALYSIS COMPLETE.")


if __name__ == "__main__":
    main()