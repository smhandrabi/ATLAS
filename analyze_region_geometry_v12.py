from pathlib import Path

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
    DATA_DIR / "region_width_decomposition_v12.csv"
)

SUMMARY_FILE = (
    DATA_DIR / "region_width_decomposition_summary_v12.csv"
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


def calculate_union(intervals):
    """
    Calculate the total price width occupied by intervals.

    Overlapping intervals are counted only once.

    Returns:
        union_width
        overlap_width
        merged_intervals
    """

    if not intervals:
        return 0.0, 0.0, []

    intervals = sorted(intervals)

    merged = []

    current_lower, current_upper = intervals[0]

    for lower, upper in intervals[1:]:

        if lower <= current_upper + EPSILON:

            current_upper = max(
                current_upper,
                upper
            )

        else:

            merged.append(
                (current_lower, current_upper)
            )

            current_lower = lower
            current_upper = upper

    merged.append(
        (current_lower, current_upper)
    )

    union_width = sum(
        upper - lower
        for lower, upper in merged
    )

    total_original_width = sum(
        upper - lower
        for lower, upper in intervals
    )

    overlap_width = max(
        0.0,
        total_original_width - union_width
    )

    return (
        union_width,
        overlap_width,
        merged
    )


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

        raise ValueError(
            "Could not identify original zone ID column."
        )

    required_region_columns = [
        "index",
        "region_id",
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
                f"Missing region column: {col}"
            )

    for col in required_zone_columns:

        if col not in zones.columns:

            raise ValueError(
                f"Missing zone column: {col}"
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

    regions["zone_ids_list"] = (
        regions["zone_ids"].apply(parse_zone_ids)
    )

    zones["_zone_id"] = zones[id_col].map(
        normalize_id
    )

    return regions, zones


# ============================================================
# MATCH CONSTITUENT ZONES
# ============================================================

def match_zone_snapshots(regions, zones):

    print("\nMatching constituent zones...")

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

    print(
        "Expected zone snapshots:",
        len(expanded)
    )

    print(
        "Successfully matched:",
        int(matched["zone_found"].sum())
    )

    print(
        "Missing zone snapshots:",
        int((~matched["zone_found"]).sum())
    )

    return matched


# ============================================================
# DECOMPOSE ONE REGION
# ============================================================

def analyse_region(region, group):

    region_lower = float(region["lower"])

    region_upper = float(region["upper"])

    region_width = region_upper - region_lower

    atr = float(region["atr"])

    expected_count = len(
        parse_zone_ids(region["zone_ids"])
    )

    valid = group[
        group["zone_found"]
    ].dropna(
        subset=["lower", "upper"]
    ).copy()

    intervals = []

    original_widths = []

    for _, zone in valid.iterrows():

        lower = float(zone["lower"])

        upper = float(zone["upper"])

        if upper < lower:
            lower, upper = upper, lower

        intervals.append(
            (lower, upper)
        )

        original_widths.append(
            upper - lower
        )

    available_count = len(intervals)

    missing_count = (
        expected_count - available_count
    )

    record = {

        "index": int(region["index"]),

        "region_id": region["region_id"],

        "zone_count": expected_count,

        "available_zone_count": available_count,

        "missing_zone_count": missing_count,

        "atr": atr,

        "region_width": region_width,

        "region_width_atr": region["width_atr"],

        "average_original_zone_width": np.nan,

        "average_original_zone_width_atr": np.nan,

        "total_original_zone_width": np.nan,

        "total_original_zone_width_atr": np.nan,

        "occupied_union_width": np.nan,

        "occupied_union_width_atr": np.nan,

        "overlap_width": np.nan,

        "overlap_width_atr": np.nan,

        "empty_gap_width": np.nan,

        "empty_gap_width_atr": np.nan,

        "occupied_percentage": np.nan,

        "empty_percentage": np.nan,

        "overlap_percentage_of_total_width": np.nan,

        "gap_count": np.nan,

        "largest_gap": np.nan,

        "largest_gap_atr": np.nan,

        "geometry_valid": False

    }

    # Incomplete constituent snapshots are excluded from
    # the decomposition to avoid misleading measurements.

    if (
        missing_count != 0
        or available_count != expected_count
        or atr <= 0
        or region_width < -EPSILON
    ):

        return record

    if not intervals:

        return record

    union_width, overlap_width, merged = (
        calculate_union(intervals)
    )

    total_original_width = sum(
        original_widths
    )

    empty_gap_width = max(
        0.0,
        region_width - union_width
    )

    # Gaps between the merged occupied intervals.

    gaps = []

    for i in range(len(merged) - 1):

        gap = (
            merged[i + 1][0]
            - merged[i][1]
        )

        if gap > EPSILON:

            gaps.append(gap)

    occupied_percentage = np.nan

    empty_percentage = np.nan

    if region_width > EPSILON:

        occupied_percentage = (
            union_width / region_width * 100
        )

        empty_percentage = (
            empty_gap_width / region_width * 100
        )

    overlap_percentage = np.nan

    if total_original_width > EPSILON:

        overlap_percentage = (
            overlap_width / total_original_width * 100
        )

    record.update({

        "average_original_zone_width": np.mean(
            original_widths
        ),

        "average_original_zone_width_atr": (
            np.mean(original_widths) / atr
        ),

        "total_original_zone_width": (
            total_original_width
        ),

        "total_original_zone_width_atr": (
            total_original_width / atr
        ),

        "occupied_union_width": union_width,

        "occupied_union_width_atr": (
            union_width / atr
        ),

        "overlap_width": overlap_width,

        "overlap_width_atr": (
            overlap_width / atr
        ),

        "empty_gap_width": empty_gap_width,

        "empty_gap_width_atr": (
            empty_gap_width / atr
        ),

        "occupied_percentage": (
            occupied_percentage
        ),

        "empty_percentage": (
            empty_percentage
        ),

        "overlap_percentage_of_total_width": (
            overlap_percentage
        ),

        "gap_count": len(gaps),

        "largest_gap": (
            max(gaps) if gaps else 0.0
        ),

        "largest_gap_atr": (
            max(gaps) / atr if gaps else 0.0
        ),

        "geometry_valid": True

    })

    return record


# ============================================================
# FULL DATASET
# ============================================================

def analyse_all(regions, matched):

    print("\nDecomposing consolidated regions...")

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
            analyse_region(
                region,
                group
            )
        )

        if counter % 10000 == 0:

            print(
                f"Processed {counter:,} / {total:,}"
            )

    return pd.DataFrame(records)


# ============================================================
# SUMMARY
# ============================================================

def create_summary(df):

    valid = df[
        df["geometry_valid"]
    ].copy()

    if valid.empty:

        raise ValueError(
            "No complete region geometries available."
        )

    metrics = [

        "region_width_atr",

        "average_original_zone_width_atr",

        "total_original_zone_width_atr",

        "occupied_union_width_atr",

        "overlap_width_atr",

        "empty_gap_width_atr",

        "occupied_percentage",

        "empty_percentage",

        "overlap_percentage_of_total_width",

        "largest_gap_atr"

    ]

    print("\nCreating summary...")

    summaries = []

    for metric in metrics:

        summaries.append({

            "group": "All regions",

            "metric": metric,

            "count": valid[metric].count(),

            "mean": valid[metric].mean(),

            "median": valid[metric].median(),

            "p75": valid[metric].quantile(0.75),

            "p90": valid[metric].quantile(0.90),

            "p95": valid[metric].quantile(0.95),

            "p99": valid[metric].quantile(0.99),

            "maximum": valid[metric].max()

        })

    summary = pd.DataFrame(summaries)

    # Compare two-zone and three-zone regions.

    for zone_count, group in valid.groupby(
        "zone_count"
    ):

        for metric in metrics:

            summaries.append({

                "group": f"{zone_count} zones",

                "metric": metric,

                "count": group[metric].count(),

                "mean": group[metric].mean(),

                "median": group[metric].median(),

                "p75": group[metric].quantile(0.75),

                "p90": group[metric].quantile(0.90),

                "p95": group[metric].quantile(0.95),

                "p99": group[metric].quantile(0.99),

                "maximum": group[metric].max()

            })

    return pd.DataFrame(summaries)


# ============================================================
# REPORT
# ============================================================

def print_report(df, summary):

    valid = df[
        df["geometry_valid"]
    ].copy()

    print("\n" + "=" * 85)

    print("V12 REGION WIDTH DECOMPOSITION")

    print("=" * 85)

    print("\n1. DATA COVERAGE")

    print("Total observations:", len(df))

    print(
        "Valid decompositions:",
        len(valid)
    )

    print(
        "Incomplete/invalid observations:",
        len(df) - len(valid)
    )

    print("\n2. ZONE COUNT")

    print(
        valid["zone_count"].value_counts().sort_index()
    )

    print("\n3. WIDTH DECOMPOSITION IN ATR")

    columns = [

        "region_width_atr",

        "average_original_zone_width_atr",

        "total_original_zone_width_atr",

        "occupied_union_width_atr",

        "overlap_width_atr",

        "empty_gap_width_atr"

    ]

    print(
        valid[columns].describe(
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

    print("\n4. REGION OCCUPANCY")

    print(
        valid[
            [
                "occupied_percentage",
                "empty_percentage",
                "overlap_percentage_of_total_width"
            ]
        ].describe(
            percentiles=[
                0.10,
                0.25,
                0.50,
                0.75,
                0.90,
                0.95
            ]
        ).round(3).to_string()
    )

    print("\n5. GAPS BETWEEN ORIGINAL ZONES")

    print(
        valid[
            [
                "gap_count",
                "largest_gap",
                "largest_gap_atr"
            ]
        ].describe().round(4).to_string()
    )

    print("\n6. SUMMARY BY REGION TYPE")

    for group_name in summary["group"].unique():

        print(f"\n{group_name}")

        selected = summary[
            summary["group"] == group_name
        ]

        print(
            selected[
                [
                    "metric",
                    "mean",
                    "median",
                    "p90",
                    "maximum"
                ]
            ].round(4).to_string(index=False)
        )

    print("\n7. REGIONS WITH THE LARGEST EMPTY GAPS")

    columns = [

        "index",

        "region_id",

        "zone_count",

        "region_width_atr",

        "occupied_union_width_atr",

        "empty_gap_width_atr",

        "empty_percentage",

        "largest_gap_atr"

    ]

    print(
        valid.nlargest(
            15,
            "empty_percentage"
        )[columns].round(4).to_string(index=False)
    )

    print("\n8. REGIONS WITH THE HIGHEST OCCUPANCY")

    print(
        valid.nlargest(
            15,
            "occupied_percentage"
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

    print("\nV12 ANALYSIS COMPLETE.")


if __name__ == "__main__":

    main()