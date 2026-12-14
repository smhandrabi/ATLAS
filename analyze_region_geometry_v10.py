from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("data/processed")

EPISODES_FILE = DATA_DIR / "region_expanded_states_v7.csv"
REGION_FILE = DATA_DIR / "persistent_region_history_v3.csv"
ZONE_FILE = DATA_DIR / "zone_history.csv"

OUTPUT_FILE = DATA_DIR / "region_spatial_alignment_v10.csv"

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


def parse_ids(value):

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

    print("Loading completed reversals...")

    episodes = pd.read_csv(EPISODES_FILE)

    episodes = episodes[
        episodes["episode_status"] == "COMPLETED_REVERSAL"
    ].copy()

    print("Completed reversals:", len(episodes))

    print("\nLoading persistent regions...")

    regions = pd.read_csv(REGION_FILE)

    print("Region observations:", len(regions))

    print("\nLoading original zones...")

    zones = pd.read_csv(ZONE_FILE)

    print("Zone observations:", len(zones))

    id_col = next(
        (
            c for c in ["zone_id", "id"]
            if c in zones.columns
        ),
        None
    )

    if id_col is None:
        raise ValueError("Zone ID column not found.")

    zones["_id"] = zones[id_col].map(normalize_id)

    return episodes, regions, zones


# ============================================================
# LOOKUPS
# ============================================================

def get_region(regions, track_id, index):

    result = regions[
        (regions["track_id"].astype(str) == str(track_id))
        & (regions["index"] == index)
    ]

    if result.empty:
        return None

    return result.iloc[0]


def get_zones_at_index(zones, zone_ids, index):

    result = zones[
        (zones["index"] == index)
        & zones["_id"].isin(zone_ids)
    ].copy()

    return result


# ============================================================
# PAIRWISE SPATIAL RELATIONSHIPS
# ============================================================

def compare_zone_groups(original, added, atr):

    gaps = []
    centre_distances = []
    overlaps = []

    for _, a in original.iterrows():

        for _, b in added.iterrows():

            a_lower = float(a["lower"])
            a_upper = float(a["upper"])

            b_lower = float(b["lower"])
            b_upper = float(b["upper"])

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

            gaps.append(gap)
            centre_distances.append(centre_distance)
            overlaps.append(overlap)

    if not gaps:
        return {}

    return {

        "minimum_pair_gap_atr": min(gaps) / atr,

        "minimum_pair_centre_distance_atr": (
            min(centre_distances) / atr
        ),

        "maximum_pair_overlap": max(overlaps),

        "overlapping_pair_count": sum(
            gap <= EPSILON for gap in gaps
        ),

        "total_pair_count": len(gaps)

    }


# ============================================================
# PROCESS REVERSALS
# ============================================================

def analyse(episodes, regions, zones):

    records = []

    print("\nPerforming same-candle spatial comparisons...")

    for _, episode in episodes.iterrows():

        track_id = episode["track_id"]

        start = int(episode["start_index"])

        reversal = int(episode["reversal_index"])

        baseline_index = start - 1

        track_rows = regions[
            regions["track_id"].astype(str) == str(track_id)
        ]

        episode_rows = track_rows[
            (track_rows["index"] >= start)
            & (track_rows["index"] < reversal)
        ].copy()

        if episode_rows.empty:
            continue

        episode_rows["region_width"] = (
            episode_rows["upper"] - episode_rows["lower"]
        )

        maximum = episode_rows.loc[
            episode_rows["region_width"].idxmax()
        ]

        max_index = int(maximum["index"])

        baseline = get_region(
            regions,
            track_id,
            baseline_index
        )

        expanded = get_region(
            regions,
            track_id,
            max_index
        )

        if baseline is None or expanded is None:
            continue

        original_ids = parse_ids(baseline["zone_ids"])

        expanded_ids = parse_ids(expanded["zone_ids"])

        added_ids = expanded_ids - original_ids

        removed_ids = original_ids - expanded_ids

        atr = float(expanded["atr"])

        if atr <= 0:
            continue

        # Retrieve BOTH groups at the same timestamp.

        original_zones = get_zones_at_index(
            zones,
            original_ids,
            max_index
        )

        added_zones = get_zones_at_index(
            zones,
            added_ids,
            max_index
        )

        all_zones = get_zones_at_index(
            zones,
            expanded_ids,
            max_index
        )

        original_available = set(
            original_zones["_id"]
        )

        added_available = set(
            added_zones["_id"]
        )

        # Reconstruct geometry.

        if not all_zones.empty:

            reconstructed_lower = float(
                all_zones["lower"].min()
            )

            reconstructed_upper = float(
                all_zones["upper"].max()
            )

            reconstructed_width = (
                reconstructed_upper - reconstructed_lower
            )

        else:

            reconstructed_lower = np.nan
            reconstructed_upper = np.nan
            reconstructed_width = np.nan

        pair_metrics = compare_zone_groups(
            original_zones,
            added_zones,
            atr
        )

        record = {

            "track_id": track_id,

            "start_index": start,

            "maximum_expansion_index": max_index,

            "reversal_index": reversal,

            "atr": atr,

            "original_zone_ids": ",".join(sorted(original_ids)),

            "added_zone_ids": ",".join(sorted(added_ids)),

            "removed_zone_ids": ",".join(sorted(removed_ids)),

            "original_zone_count": len(original_ids),

            "original_zones_available": len(original_available),

            "added_zone_count": len(added_ids),

            "added_zones_available": len(added_available),

            "original_region_lower_at_baseline": baseline["lower"],

            "original_region_upper_at_baseline": baseline["upper"],

            "actual_expanded_lower": expanded["lower"],

            "actual_expanded_upper": expanded["upper"],

            "actual_expanded_width": expanded["width"],

            "reconstructed_lower": reconstructed_lower,

            "reconstructed_upper": reconstructed_upper,

            "reconstructed_width": reconstructed_width,

            "lower_boundary_difference": (
                reconstructed_lower - expanded["lower"]
                if pd.notna(reconstructed_lower)
                else np.nan
            ),

            "upper_boundary_difference": (
                reconstructed_upper - expanded["upper"]
                if pd.notna(reconstructed_upper)
                else np.nan
            ),

            "reconstructed_width_atr": (
                reconstructed_width / atr
                if pd.notna(reconstructed_width)
                else np.nan
            )

        }

        record.update(pair_metrics)

        records.append(record)

    return pd.DataFrame(records)


# ============================================================
# REPORT
# ============================================================

def report(df):

    print("\n" + "=" * 75)
    print("V10 SAME-CANDLE SPATIAL ALIGNMENT")
    print("=" * 75)

    print("\nReversals analysed:", len(df))

    if df.empty:
        return

    print("\n1. ORIGINAL ZONE AVAILABILITY")

    print(
        df[
            [
                "original_zone_count",
                "original_zones_available",
                "added_zone_count",
                "added_zones_available"
            ]
        ].describe().round(3).to_string()
    )

    print("\n2. DISTANCE BETWEEN ORIGINAL AND ADDED ZONES")

    metrics = [
        "minimum_pair_gap_atr",
        "minimum_pair_centre_distance_atr",
        "maximum_pair_overlap"
    ]

    print(
        df[metrics].describe().round(4).to_string()
    )

    print("\n3. RECONSTRUCTED VS ACTUAL REGION")

    metrics = [
        "actual_expanded_width",
        "reconstructed_width",
        "lower_boundary_difference",
        "upper_boundary_difference"
    ]

    print(
        df[metrics].describe().round(4).to_string()
    )

    print("\n4. INDIVIDUAL OBSERVATIONS")

    columns = [
        "track_id",
        "maximum_expansion_index",
        "original_zone_ids",
        "added_zone_ids",
        "minimum_pair_gap_atr",
        "minimum_pair_centre_distance_atr",
        "actual_expanded_width",
        "reconstructed_width",
        "lower_boundary_difference",
        "upper_boundary_difference"
    ]

    print(
        df[columns].round(4).to_string(index=False)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    episodes, regions, zones = load_data()

    results = analyse(
        episodes,
        regions,
        zones
    )

    results.to_csv(
        OUTPUT_FILE,
        index=False
    )

    report(results)

    print("\nOutput:", OUTPUT_FILE)

    print("\nV10 ANALYSIS COMPLETE.")


if __name__ == "__main__":
    main()