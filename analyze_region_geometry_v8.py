from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("data/processed")

EPISODES_FILE = DATA_DIR / "region_expanded_states_v7.csv"

REGION_HISTORY_FILE = (
    DATA_DIR / "persistent_region_history_v3.csv"
)

ZONE_HISTORY_FILE = DATA_DIR / "zone_history.csv"

REGION_AUDIT_FILE = (
    DATA_DIR / "region_reversal_audit_v8.csv"
)

ZONE_AUDIT_FILE = (
    DATA_DIR / "zone_reversal_details_v8.csv"
)


# ============================================================
# LOAD FILES
# ============================================================

def load_files():

    print("Loading reversal episodes...")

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

    return episodes, regions, zones


# ============================================================
# COLUMN DETECTION
# ============================================================

def detect_zone_columns(zones):

    id_candidates = ["zone_id", "id"]

    id_col = next(
        (
            col for col in id_candidates
            if col in zones.columns
        ),
        None
    )

    if id_col is None:
        raise ValueError(
            "Could not identify zone ID column."
        )

    required = [
        "index",
        "lower",
        "upper"
    ]

    for col in required:

        if col not in zones.columns:
            raise ValueError(
                f"Missing zone history column: {col}"
            )

    return id_col


# ============================================================
# PARSE ZONE MEMBERSHIP
# ============================================================

def parse_zone_ids(value):

    if pd.isna(value):
        return set()

    return {
        item.strip()
        for item in str(value).split(",")
        if item.strip()
    }


# ============================================================
# GET REGION SNAPSHOT
# ============================================================

def get_region_snapshot(regions, track_id, index):

    result = regions[
        (regions["track_id"].astype(str) == str(track_id))
        & (regions["index"] == index)
    ]

    if result.empty:
        return None

    return result.iloc[0]


# ============================================================
# GET ZONE SNAPSHOTS
# ============================================================

def get_zone_snapshots(
    zones,
    id_col,
    zone_ids,
    index
):

    result = zones[
        (zones["index"] == index)
        & (
            zones[id_col].astype(str).isin(zone_ids)
        )
    ].copy()

    return result


# ============================================================
# ANALYSE ORIGINAL ZONE GEOMETRY
# ============================================================

def analyse_zone_geometry(
    zones,
    id_col,
    zone_ids,
    index,
    stage,
    track_id
):

    snapshots = get_zone_snapshots(
        zones,
        id_col,
        zone_ids,
        index
    )

    records = []

    for _, row in snapshots.iterrows():

        records.append({

            "track_id": track_id,

            "index": index,

            "stage": stage,

            "zone_id": str(row[id_col]),

            "zone_type": row.get("type", None),

            "status": row.get("status", None),

            "lower": row["lower"],

            "upper": row["upper"],

            "middle": row.get("middle", np.nan),

            "touches": row.get("touches", np.nan),

            "created_index": row.get(
                "created_index",
                np.nan
            ),

            "last_event_index": row.get(
                "last_event_index",
                np.nan
            )

        })

    return records


# ============================================================
# REGION AUDIT
# ============================================================

def analyse_reversals(episodes, regions, zones):

    print("\nAnalysing completed reversals...")

    id_col = detect_zone_columns(zones)

    region_records = []
    zone_records = []

    for _, episode in episodes.iterrows():

        track_id = episode["track_id"]

        start_index = int(
            episode["start_index"]
        )

        reversal_index = int(
            episode["reversal_index"]
        )

        baseline_index = start_index - 1

        # Select the maximum expansion observation.
        # This is the observation with the widest
        # interval relative to the baseline.

        track_rows = regions[
            regions["track_id"].astype(str)
            == str(track_id)
        ].copy()

        episode_rows = track_rows[
            (track_rows["index"] >= start_index)
            & (track_rows["index"] < reversal_index)
        ].copy()

        if episode_rows.empty:
            continue

        episode_rows["expansion_width"] = (
            episode_rows["upper"]
            - episode_rows["lower"]
        )

        maximum_row = episode_rows.loc[
            episode_rows["expansion_width"].idxmax()
        ]

        maximum_index = int(
            maximum_row["index"]
        )

        stages = {

            "BEFORE": baseline_index,

            "EXPANSION_START": start_index,

            "MAXIMUM_EXPANSION": maximum_index,

            "REVERSAL": reversal_index

        }

        snapshots = {}

        for stage, index in stages.items():

            snapshots[stage] = get_region_snapshot(
                regions,
                track_id,
                index
            )

        if any(
            snapshot is None
            for snapshot in snapshots.values()
        ):
            continue

        memberships = {}

        for stage, snapshot in snapshots.items():

            memberships[stage] = parse_zone_ids(
                snapshot["zone_ids"]
            )

        all_zone_ids = set().union(
            *memberships.values()
        )

        # ----------------------------------------------------
        # MEMBERSHIP CHANGES
        # ----------------------------------------------------

        before = memberships["BEFORE"]
        expanded = memberships["MAXIMUM_EXPANSION"]
        after = memberships["REVERSAL"]

        added_during_expansion = expanded - before
        removed_during_expansion = before - expanded

        retained_after = expanded & after

        added_after_reversal = after - expanded
        removed_after_reversal = expanded - after

        returned_to_original_membership = (
            before == after
        )

        # ----------------------------------------------------
        # GEOMETRY
        # ----------------------------------------------------

        before_row = snapshots["BEFORE"]
        expanded_row = snapshots["MAXIMUM_EXPANSION"]
        after_row = snapshots["REVERSAL"]

        region_records.append({

            "track_id": track_id,

            "start_index": start_index,

            "maximum_expansion_index": maximum_index,

            "reversal_index": reversal_index,

            "duration_candles": episode["duration_candles"],

            "before_zone_ids": ",".join(sorted(before)),

            "expanded_zone_ids": ",".join(sorted(expanded)),

            "after_zone_ids": ",".join(sorted(after)),

            "before_zone_count": len(before),

            "expanded_zone_count": len(expanded),

            "after_zone_count": len(after),

            "added_during_expansion": ",".join(
                sorted(added_during_expansion)
            ),

            "removed_during_expansion": ",".join(
                sorted(removed_during_expansion)
            ),

            "retained_after_reversal": ",".join(
                sorted(retained_after)
            ),

            "added_after_reversal": ",".join(
                sorted(added_after_reversal)
            ),

            "removed_after_reversal": ",".join(
                sorted(removed_after_reversal)
            ),

            "returned_to_original_membership": (
                returned_to_original_membership
            ),

            "before_lower": before_row["lower"],

            "before_upper": before_row["upper"],

            "expanded_lower": expanded_row["lower"],

            "expanded_upper": expanded_row["upper"],

            "after_lower": after_row["lower"],

            "after_upper": after_row["upper"],

            "before_width": before_row["width"],

            "expanded_width": expanded_row["width"],

            "after_width": after_row["width"],

            "added_zone_count": len(
                added_during_expansion
            ),

            "removed_zone_count": len(
                removed_during_expansion
            )

        })

        # ----------------------------------------------------
        # ORIGINAL ZONE GEOMETRY
        # ----------------------------------------------------

        for stage, index in stages.items():

            records = analyse_zone_geometry(
                zones,
                id_col,
                all_zone_ids,
                index,
                stage,
                track_id
            )

            zone_records.extend(records)

    region_audit = pd.DataFrame(region_records)

    zone_audit = pd.DataFrame(zone_records)

    region_audit.to_csv(
        REGION_AUDIT_FILE,
        index=False
    )

    zone_audit.to_csv(
        ZONE_AUDIT_FILE,
        index=False
    )

    return region_audit, zone_audit


# ============================================================
# REPORT
# ============================================================

def print_report(region_audit, zone_audit):

    print("\n" + "=" * 75)
    print("V8 ORIGINAL ZONE VS CONSOLIDATED REGION AUDIT")
    print("=" * 75)

    print("\n1. REVERSALS ANALYSED")

    print(len(region_audit))

    print("\n2. ORIGINAL MEMBERSHIP RESTORED")

    print(
        region_audit[
            "returned_to_original_membership"
        ].value_counts().to_string()
    )

    print("\n3. MEMBERSHIP CHANGES")

    print(
        "Average zones added during expansion:",
        round(
            region_audit[
                "added_zone_count"
            ].mean(),
            3
        )
    )

    print(
        "Average zones removed during expansion:",
        round(
            region_audit[
                "removed_zone_count"
            ].mean(),
            3
        )
    )

    print("\n4. REGION WIDTH CHANGES")

    print(
        region_audit[
            [
                "before_width",
                "expanded_width",
                "after_width"
            ]
        ].describe().round(3).to_string()
    )

    print("\n5. ORIGINAL ZONE SNAPSHOT AVAILABILITY")

    if not zone_audit.empty:

        print(
            zone_audit.groupby("stage")[
                "zone_id"
            ].count().to_string()
        )

    print("\n6. INDIVIDUAL REVERSAL SUMMARY")

    columns = [

        "track_id",

        "start_index",

        "reversal_index",

        "before_zone_ids",

        "expanded_zone_ids",

        "after_zone_ids",

        "returned_to_original_membership"

    ]

    print(
        region_audit[columns].to_string(
            index=False
        )
    )

    print("\nOUTPUT FILES")

    print(REGION_AUDIT_FILE)

    print(ZONE_AUDIT_FILE)

    print("\nV8 ANALYSIS COMPLETE.")


# ============================================================
# MAIN
# ============================================================

def main():

    episodes, regions, zones = load_files()

    region_audit, zone_audit = analyse_reversals(
        episodes,
        regions,
        zones
    )

    print_report(
        region_audit,
        zone_audit
    )


if __name__ == "__main__":
    main()