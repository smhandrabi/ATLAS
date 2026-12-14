from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("data/processed")

EPISODES_FILE = DATA_DIR / "region_expanded_states_v7.csv"
REGION_HISTORY_FILE = DATA_DIR / "persistent_region_history_v3.csv"
ZONE_HISTORY_FILE = DATA_DIR / "zone_history.csv"

OUTPUT_FILE = DATA_DIR / "added_zone_spatial_analysis_v9.csv"
SUMMARY_FILE = DATA_DIR / "added_zone_spatial_summary_v9.csv"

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
        return set()

    return {
        normalize_id(x)
        for x in str(value).split(",")
        if normalize_id(x) is not None
    }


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

    enclosing_span = max(
        a_upper,
        b_upper
    ) - min(
        a_lower,
        b_lower
    )

    if enclosing_span <= EPSILON:
        return 1.0 if intersection == 0 else 0.0

    return intersection / enclosing_span


def get_region(regions, track_id, index):

    rows = regions[
        (regions["track_id"].astype(str) == str(track_id))
        & (regions["index"] == index)
    ]

    if rows.empty:
        return None

    return rows.iloc[0]


def get_zone(zones, id_col, zone_id, index):

    rows = zones[
        (zones["index"] == index)
        & (
            zones[id_col].map(normalize_id)
            == normalize_id(zone_id)
        )
    ]

    if rows.empty:
        return None

    return rows.iloc[0]


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("Loading completed reversal episodes...")

    episodes = pd.read_csv(EPISODES_FILE)

    episodes = episodes[
        episodes["episode_status"] == "COMPLETED_REVERSAL"
    ].copy()

    print("Completed reversals:", len(episodes))

    print("\nLoading persistent region history...")

    regions = pd.read_csv(REGION_HISTORY_FILE)

    print("Region observations:", len(regions))

    print("\nLoading original zone history...")

    zones = pd.read_csv(ZONE_HISTORY_FILE)

    print("Zone observations:", len(zones))

    id_col = next(
        (
            col for col in ["zone_id", "id"]
            if col in zones.columns
        ),
        None
    )

    if id_col is None:
        raise ValueError("Zone ID column not found.")

    required = [
        "index",
        "lower",
        "upper"
    ]

    for col in required:

        if col not in zones.columns:
            raise ValueError(
                f"Missing required zone column: {col}"
            )

    zones["_normalized_id"] = zones[id_col].map(
        normalize_id
    )

    return episodes, regions, zones, id_col


# ============================================================
# ANALYSE ONE ADDED ZONE
# ============================================================

def analyse_added_zone(
    track_id,
    added_zone_id,
    original_zone_ids,
    index,
    baseline_region,
    expanded_region,
    zones,
    id_col
):

    added_zone = get_zone(
        zones,
        id_col,
        added_zone_id,
        index
    )

    if added_zone is None:
        return None

    added_lower = float(added_zone["lower"])
    added_upper = float(added_zone["upper"])

    region_lower = float(baseline_region["lower"])
    region_upper = float(baseline_region["upper"])

    atr = float(expanded_region["atr"])

    if atr <= 0:
        return None

    gap = interval_gap(
        region_lower,
        region_upper,
        added_lower,
        added_upper
    )

    centre_distance = abs(
        (region_lower + region_upper) / 2
        -
        (added_lower + added_upper) / 2
    )

    overlap = interval_overlap(
        region_lower,
        region_upper,
        added_lower,
        added_upper
    )

    union_lower = min(
        region_lower,
        added_lower
    )

    union_upper = max(
        region_upper,
        added_upper
    )

    union_width = union_upper - union_lower

    record = {

        "track_id": track_id,

        "index": index,

        "added_zone_id": added_zone_id,

        "added_zone_type": added_zone.get("type", None),

        "added_zone_status": added_zone.get("status", None),

        "added_zone_lower": added_lower,

        "added_zone_upper": added_upper,

        "added_zone_width": added_upper - added_lower,

        "original_region_lower": region_lower,

        "original_region_upper": region_upper,

        "original_region_width": region_upper - region_lower,

        "expanded_region_lower": expanded_region["lower"],

        "expanded_region_upper": expanded_region["upper"],

        "expanded_region_width": expanded_region["width"],

        "atr": atr,

        "interval_gap": gap,

        "interval_gap_atr": gap / atr,

        "centre_distance": centre_distance,

        "centre_distance_atr": centre_distance / atr,

        "interval_overlap_ratio": overlap,

        "combined_width": union_width,

        "combined_width_atr": union_width / atr,

        "overlaps_original_region": gap == 0

    }

    # Compare the added zone with every original
    # constituent zone at the same candle.

    member_gaps = []
    member_distances = []
    member_overlaps = []

    for original_id in original_zone_ids:

        member = get_zone(
            zones,
            id_col,
            original_id,
            index
        )

        if member is None:
            continue

        member_lower = float(member["lower"])
        member_upper = float(member["upper"])

        member_gap = interval_gap(
            member_lower,
            member_upper,
            added_lower,
            added_upper
        )

        member_centre_distance = abs(
            (member_lower + member_upper) / 2
            -
            (added_lower + added_upper) / 2
        )

        member_overlap = interval_overlap(
            member_lower,
            member_upper,
            added_lower,
            added_upper
        )

        member_gaps.append(member_gap)
        member_distances.append(member_centre_distance)
        member_overlaps.append(member_overlap)

    if member_gaps:

        record["minimum_member_gap_atr"] = (
            min(member_gaps) / atr
        )

        record["minimum_member_centre_distance_atr"] = (
            min(member_distances) / atr
        )

        record["maximum_member_overlap_ratio"] = (
            max(member_overlaps)
        )

        record["compared_original_members"] = len(
            member_gaps
        )

    else:

        record["minimum_member_gap_atr"] = np.nan

        record["minimum_member_centre_distance_atr"] = np.nan

        record["maximum_member_overlap_ratio"] = np.nan

        record["compared_original_members"] = 0

    return record


# ============================================================
# PROCESS ALL REVERSALS
# ============================================================

def analyse_all(
    episodes,
    regions,
    zones,
    id_col
):

    records = []

    print("\nAnalysing added-zone spatial relationships...")

    for _, episode in episodes.iterrows():

        track_id = episode["track_id"]

        start_index = int(episode["start_index"])

        reversal_index = int(episode["reversal_index"])

        baseline_index = start_index - 1

        track_rows = regions[
            regions["track_id"].astype(str)
            == str(track_id)
        ]

        episode_rows = track_rows[
            (track_rows["index"] >= start_index)
            & (track_rows["index"] < reversal_index)
        ].copy()

        if episode_rows.empty:
            continue

        episode_rows["region_width"] = (
            episode_rows["upper"]
            - episode_rows["lower"]
        )

        maximum_row = episode_rows.loc[
            episode_rows["region_width"].idxmax()
        ]

        maximum_index = int(maximum_row["index"])

        baseline_region = get_region(
            regions,
            track_id,
            baseline_index
        )

        expanded_region = get_region(
            regions,
            track_id,
            maximum_index
        )

        if (
            baseline_region is None
            or expanded_region is None
        ):
            continue

        original_zone_ids = parse_zone_ids(
            baseline_region["zone_ids"]
        )

        expanded_zone_ids = parse_zone_ids(
            expanded_region["zone_ids"]
        )

        added_zone_ids = (
            expanded_zone_ids - original_zone_ids
        )

        removed_zone_ids = (
            original_zone_ids - expanded_zone_ids
        )

        for added_zone_id in added_zone_ids:

            result = analyse_added_zone(
                track_id,
                added_zone_id,
                original_zone_ids,
                maximum_index,
                baseline_region,
                expanded_region,
                zones,
                id_col
            )

            if result is not None:

                result["start_index"] = start_index

                result["maximum_expansion_index"] = maximum_index

                result["reversal_index"] = reversal_index

                result["original_zone_ids"] = ",".join(
                    sorted(original_zone_ids)
                )

                result["added_zone_ids"] = ",".join(
                    sorted(added_zone_ids)
                )

                result["removed_zone_ids"] = ",".join(
                    sorted(removed_zone_ids)
                )

                records.append(result)

    return pd.DataFrame(records)


# ============================================================
# SUMMARY
# ============================================================

def print_summary(df):

    print("\n" + "=" * 75)
    print("V9 ADDED-ZONE SPATIAL COMPATIBILITY ANALYSIS")
    print("=" * 75)

    print("\n1. ADDED ZONE OBSERVATIONS")

    print("Total:", len(df))

    if df.empty:
        print("No added-zone observations available.")
        return

    print("\n2. DISTANCE FROM ORIGINAL REGION")

    print(
        df[
            [
                "interval_gap_atr",
                "centre_distance_atr",
                "interval_overlap_ratio"
            ]
        ].describe().round(4).to_string()
    )

    print("\n3. DISTANCE FROM ORIGINAL CONSTITUENT ZONES")

    print(
        df[
            [
                "minimum_member_gap_atr",
                "minimum_member_centre_distance_atr",
                "maximum_member_overlap_ratio"
            ]
        ].describe().round(4).to_string()
    )

    print("\n4. COMBINED REGION WIDTH")

    print(
        df[
            [
                "original_region_width",
                "added_zone_width",
                "combined_width",
                "combined_width_atr"
            ]
        ].describe().round(4).to_string()
    )

    print("\n5. INTERVAL RELATIONSHIPS")

    print(
        "Added zones overlapping original region:",
        int(df["overlaps_original_region"].sum())
    )

    print(
        "Added zones separated from original region:",
        int((~df["overlaps_original_region"]).sum())
    )

    print(
        "Added zones within 0.25 ATR centre distance:",
        int((df["centre_distance_atr"] <= 0.25).sum())
    )

    print(
        "Added zones beyond 0.25 ATR centre distance:",
        int((df["centre_distance_atr"] > 0.25).sum())
    )

    print("\n6. INDIVIDUAL ADDED-ZONE OBSERVATIONS")

    columns = [

        "track_id",

        "maximum_expansion_index",

        "added_zone_id",

        "interval_gap_atr",

        "centre_distance_atr",

        "interval_overlap_ratio",

        "minimum_member_gap_atr",

        "combined_width_atr"

    ]

    print(
        df[columns].round(4).to_string(index=False)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    episodes, regions, zones, id_col = load_data()

    results = analyse_all(
        episodes,
        regions,
        zones,
        id_col
    )

    results.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print_summary(results)

    print("\nOUTPUT FILES")

    print(OUTPUT_FILE)

    print("\nV9 ANALYSIS COMPLETE.")


if __name__ == "__main__":
    main()