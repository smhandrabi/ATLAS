
from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd

import validate_consolidated_regions_v2 as v2


# ============================================================
# ATLAS V21.4.2
# FULL-HISTORY REGION RECONSTRUCTION
# ============================================================

VERSION = "V21.4.2"

ZONE_HISTORY_FILE = Path(
    "data/processed/zone_history.csv"
)

OUTPUT_DIR = Path(
    "data/processed/v21/v21_4"
)

REGIONS_DIR = OUTPUT_DIR / "regions"

ASSIGNMENTS_DIR = OUTPUT_DIR / "zone_assignments"

MANIFESTS_DIR = OUTPUT_DIR / "manifests"

SUMMARY_DIR = OUTPUT_DIR / "summaries"


# ============================================================
# FROZEN CONFIGURATION
# ============================================================

PROXIMITY_THRESHOLDS = [
    0.15,
    0.25,
    0.35
]

MAX_REGION_WIDTH_ATR = 1.0

MIN_ZONES_PER_REGION = 2

MAX_ACTIVE_ZONES = 22

EXPECTED_FIRST_INDEX = 19

EXPECTED_LAST_INDEX = 135617

EXPECTED_CANDLES = 135599

WIDTH_TOLERANCE = 1e-9

EXPECTED_ACTIVE_OBSERVATIONS = 1172020


# ============================================================
# DIRECTORY SETUP
# ============================================================

def create_directories():

    for directory in [
        REGIONS_DIR,
        ASSIGNMENTS_DIR,
        MANIFESTS_DIR,
        SUMMARY_DIR
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )


# ============================================================
# CONFIGURE ORIGINAL V2 ALGORITHM
# ============================================================

def configure_v2():

    print("\nConfiguring original V2 algorithm...")

    v2.MAX_REGION_WIDTH_ATR = (
        MAX_REGION_WIDTH_ATR
    )

    v2.MIN_ZONES_PER_REGION = (
        MIN_ZONES_PER_REGION
    )

    if not np.isclose(
        v2.MAX_REGION_WIDTH_ATR,
        MAX_REGION_WIDTH_ATR
    ):

        raise ValueError(
            "V2 maximum width configuration mismatch."
        )

    if (
        v2.MIN_ZONES_PER_REGION
        != MIN_ZONES_PER_REGION
    ):

        raise ValueError(
            "V2 minimum zone count configuration mismatch."
        )

    print(
        f"Maximum width: {MAX_REGION_WIDTH_ATR} ATR"
    )

    print(
        f"Minimum zones: {MIN_ZONES_PER_REGION}"
    )

    print(
        f"Maximum supported active zones: "
        f"{MAX_ACTIVE_ZONES}"
    )

    print("Original V2 configuration: PASSED")


# ============================================================
# LOAD FULL ZONE HISTORY
# ============================================================

def load_zone_history():

    print("\nLoading complete zone history...")

    if not ZONE_HISTORY_FILE.exists():

        raise FileNotFoundError(
            f"Missing file: {ZONE_HISTORY_FILE}"
        )

    df = v2.load_zone_history()

    required_columns = [
        "index",
        "zone_id",
        "zone_type",
        "status",
        "lower",
        "upper",
        "middle",
        "touches",
        "time",
        "atr"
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

    df["index"] = (
        df["index"].astype(int)
    )

    df["zone_id"] = (
        df["zone_id"].astype(int)
    )

    df["time"] = pd.to_datetime(
        df["time"],
        utc=True,
        errors="coerce"
    )

    if df["time"].isna().any():

        raise ValueError(
            "Invalid timestamps found in zone history."
        )

    if df.duplicated(
        subset=["index", "zone_id"]
    ).any():

        raise ValueError(
            "Duplicate candle-zone observations detected."
        )

    if (
        df["index"].min() != EXPECTED_FIRST_INDEX
        or df["index"].max() != EXPECTED_LAST_INDEX
    ):

        raise ValueError(
            "Unexpected historical index boundaries."
        )

    if (
        df["index"].nunique()
        != EXPECTED_CANDLES
    ):

        raise ValueError(
            "Unexpected number of historical snapshots."
        )

    print(
        f"Total zone observations: {len(df):,}"
    )

    print(
        f"Unique zones: {df['zone_id'].nunique():,}"
    )

    print(
        f"Historical snapshots: {df['index'].nunique():,}"
    )

    print(
        f"First index: {df['index'].min():,}"
    )

    print(
        f"Last index: {df['index'].max():,}"
    )

    return df


# ============================================================
# VALIDATE CANDLE-LEVEL INPUTS
# ============================================================

def validate_input_data(df):

    print("\nValidating full-history zone inputs...")

    active = df[
        df["status"] == "active"
    ].copy()

    if active.empty:

        raise ValueError(
            "No active zones found."
        )

    active_counts = (
        active.groupby("index")
        .size()
    )

    complete_counts = active_counts.reindex(
        range(
            EXPECTED_FIRST_INDEX,
            EXPECTED_LAST_INDEX + 1
        ),
        fill_value=0
    )

    maximum_active = int(
        complete_counts.max()
    )

    if maximum_active > MAX_ACTIVE_ZONES:

        raise ValueError(
            f"Maximum active zones ({maximum_active}) "
            f"exceeds V2 limit ({MAX_ACTIVE_ZONES})."
        )

    if len(active) != EXPECTED_ACTIVE_OBSERVATIONS:

        raise ValueError(
            "Active zone observation count mismatch. "
            f"Expected {EXPECTED_ACTIVE_OBSERVATIONS:,}; "
            f"observed {len(active):,}."
        )

    if (
        active["lower"] > active["upper"]
    ).any():

        raise ValueError(
            "Invalid active-zone boundaries."
        )

    if (
        active["atr"].isna().any()
        or (active["atr"] <= 0).any()
    ):

        raise ValueError(
            "Invalid ATR values in active zones."
        )

    if not np.isfinite(
        active[
            [
                "lower",
                "upper",
                "middle",
                "atr"
            ]
        ].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Non-finite active-zone geometry."
        )

    candle_atr_counts = (
        active.groupby("index")["atr"]
        .nunique(dropna=False)
    )

    if (candle_atr_counts > 1).any():

        raise ValueError(
            "Different ATR values found within a candle."
        )

    candle_time_counts = (
        active.groupby("index")["time"]
        .nunique(dropna=False)
    )

    if (candle_time_counts > 1).any():

        raise ValueError(
            "Different timestamps found within a candle."
        )

    print(
        f"Active observations: {len(active):,}"
    )

    print(
        f"Candles with active zones: "
        f"{len(active_counts):,}"
    )

    print(
        f"Maximum active zones: {maximum_active}"
    )

    print(
        f"Candles above V2 limit: "
        f"{int((complete_counts > MAX_ACTIVE_ZONES).sum())}"
    )

    print("Input validation: PASSED")

    return active, complete_counts


# ============================================================
# VALIDATE REGION GEOMETRY
# ============================================================

def validate_regions(
    regions,
    threshold
):

    if regions.empty:

        raise ValueError(
            f"No regions generated at {threshold} ATR."
        )

    required_columns = [
        "index",
        "time",
        "region_id",
        "proximity_threshold_atr",
        "zone_count",
        "zone_ids",
        "lower",
        "upper",
        "middle",
        "width",
        "width_atr",
        "atr"
    ]

    missing = [
        column
        for column in required_columns
        if column not in regions.columns
    ]

    if missing:

        raise ValueError(
            f"Missing region columns: {missing}"
        )

    if regions["region_id"].duplicated().any():

        raise ValueError(
            "Duplicate snapshot region IDs."
        )

    if not (
        regions["proximity_threshold_atr"]
        == threshold
    ).all():

        raise ValueError(
            "Region threshold mismatch."
        )

    if (
        regions["zone_count"] < MIN_ZONES_PER_REGION
    ).any():

        raise ValueError(
            "Region below minimum zone count."
        )

    if (
        regions["upper"] < regions["lower"]
    ).any():

        raise ValueError(
            "Invalid region boundaries."
        )

    calculated_width = (
        regions["upper"] - regions["lower"]
    )

    if not np.allclose(
        calculated_width.to_numpy(dtype=float),
        regions["width"].to_numpy(dtype=float),
        rtol=1e-9,
        atol=1e-9
    ):

        raise ValueError(
            "Region width calculation mismatch."
        )

    expected_middle = (
        regions["lower"] + regions["upper"]
    ) / 2

    if not np.allclose(
        expected_middle.to_numpy(dtype=float),
        regions["middle"].to_numpy(dtype=float),
        rtol=1e-9,
        atol=1e-9
    ):

        raise ValueError(
            "Region midpoint calculation mismatch."
        )

    maximum_width = (
        MAX_REGION_WIDTH_ATR * regions["atr"]
    )

    if (
        calculated_width
        > maximum_width + WIDTH_TOLERANCE
    ).any():

        raise ValueError(
            "Region exceeds maximum permitted width."
        )

    calculated_width_atr = (
        calculated_width / regions["atr"]
    )

    if not np.allclose(
        calculated_width_atr.to_numpy(dtype=float),
        regions["width_atr"].to_numpy(dtype=float),
        rtol=1e-9,
        atol=1e-9
    ):

        raise ValueError(
            "Normalized region width mismatch."
        )

    geometry = [
        "lower",
        "upper",
        "middle",
        "width",
        "width_atr",
        "atr"
    ]

    if not np.isfinite(
        regions[geometry].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Non-finite region geometry."
        )

    if (
        regions["index"].min() < EXPECTED_FIRST_INDEX
        or regions["index"].max() > EXPECTED_LAST_INDEX
    ):

        raise ValueError(
            "Region outside expected historical boundaries."
        )

    print(
        f"Region geometry validation passed: "
        f"{threshold:.2f} ATR"
    )


# ============================================================
# BUILD ZONE-TO-REGION ASSIGNMENTS
# ============================================================

def build_zone_assignments(
    active_zones,
    regions
):

    print("\nBuilding zone-to-region assignments...")

    assignments = []

    for row in regions.itertuples(index=False):

        zone_ids = [
            int(value)
            for value in row.zone_ids.split(",")
            if value
        ]

        if len(zone_ids) != int(row.zone_count):

            raise ValueError(
                f"Zone ID count mismatch for region "
                f"{row.region_id} at index {row.index}."
            )

        for zone_id in zone_ids:

            assignments.append(
                {
                    "index": int(row.index),

                    "zone_id": zone_id,

                    "region_id": row.region_id
                }
            )

    grouped = pd.DataFrame(
        assignments,
        columns=[
            "index",
            "zone_id",
            "region_id"
        ]
    )

    if not grouped.empty:

        if grouped.duplicated(
            subset=["index", "zone_id"]
        ).any():

            raise ValueError(
                "A zone has been assigned to multiple regions "
                "on the same candle."
            )

    all_zones = active_zones[
        [
            "index",
            "zone_id"
        ]
    ].copy()

    all_zones["index"] = (
        all_zones["index"].astype(int)
    )

    all_zones["zone_id"] = (
        all_zones["zone_id"].astype(int)
    )

    result = all_zones.merge(
        grouped,
        on=[
            "index",
            "zone_id"
        ],
        how="left",
        validate="one_to_one"
    )

    result["is_grouped"] = (
        result["region_id"].notna()
    )

    result["assignment_status"] = np.where(
        result["is_grouped"],
        "Grouped",
        "Ungrouped"
    )

    if len(result) != len(active_zones):

        raise ValueError(
            "Zone assignment output lost active observations."
        )

    if result.duplicated(
        subset=["index", "zone_id"]
    ).any():

        raise ValueError(
            "Duplicate zone assignments."
        )

    grouped_count = int(
        result["is_grouped"].sum()
    )

    ungrouped_count = (
        len(result) - grouped_count
    )

    print(
        f"Total active zones: {len(result):,}"
    )

    print(
        f"Grouped zone observations: {grouped_count:,}"
    )

    print(
        f"Ungrouped zone observations: {ungrouped_count:,}"
    )

    print(
        f"Grouped percentage: "
        f"{grouped_count / len(result) * 100:.2f}%"
    )

    return result


# ============================================================
# BUILD CANDLE-LEVEL ASSIGNMENT SUMMARY
# ============================================================

def build_assignment_summary(
    assignments,
    complete_counts,
    regions
):

    print("\nBuilding candle-level assignment summary...")

    # --------------------------------------------------------
    # 1. Start with the complete historical index
    # --------------------------------------------------------

    summary = pd.DataFrame(
        index=complete_counts.index
    )

    summary.index.name = "index"

    # --------------------------------------------------------
    # 2. Active zone counts
    # --------------------------------------------------------

    summary["active_zone_count"] = (
        complete_counts.astype(int)
    )

    # --------------------------------------------------------
    # 3. Grouped and ungrouped zone counts
    # --------------------------------------------------------

    assignment_counts = (
        assignments.groupby("index")
        .agg(
            grouped_zone_count=(
                "is_grouped",
                "sum"
            )
        )
    )

    summary["grouped_zone_count"] = (
        assignment_counts["grouped_zone_count"]
        .reindex(
            summary.index,
            fill_value=0
        )
        .fillna(0)
        .astype(int)
    )

    summary["ungrouped_zone_count"] = (
        summary["active_zone_count"]
        - summary["grouped_zone_count"]
    )

    # --------------------------------------------------------
    # 4. Region counts
    #
    # IMPORTANT:
    # Some candles have active zones but no qualifying
    # multi-zone regions.
    #
    # reindex(fill_value=0) alone does not replace NaN values
    # created when assigning a Series with missing indexes.
    # Therefore, explicitly apply fillna(0).
    # --------------------------------------------------------

    region_counts = (
        regions.groupby("index")
        .size()
    )

    summary["region_count"] = (
        region_counts
        .reindex(
            summary.index,
            fill_value=0
        )
        .fillna(0)
        .astype(int)
    )

    # --------------------------------------------------------
    # 5. Reconciliation checks
    # --------------------------------------------------------

    if summary[
        [
            "active_zone_count",
            "grouped_zone_count",
            "ungrouped_zone_count",
            "region_count"
        ]
    ].isna().any().any():

        raise ValueError(
            "Missing values remain in candle-level summary."
        )

    if (
        summary["grouped_zone_count"]
        > summary["active_zone_count"]
    ).any():

        raise ValueError(
            "Grouped zone count exceeds active zone count."
        )

    if not (
        summary["grouped_zone_count"]
        + summary["ungrouped_zone_count"]
        == summary["active_zone_count"]
    ).all():

        raise ValueError(
            "Grouped and ungrouped counts do not reconcile."
        )

    expected_region_counts = (
        regions.groupby("index")
        .size()
        .reindex(
            summary.index,
            fill_value=0
        )
        .fillna(0)
        .astype(int)
    )

    if not (
        summary["region_count"]
        == expected_region_counts
    ).all():

        raise ValueError(
            "Candle-level region counts do not reconcile."
        )

    if int(
        summary["active_zone_count"].sum()
    ) != len(assignments):

        raise ValueError(
            "Candle-level active zone total does not match "
            "zone assignment observations."
        )

    if int(
        summary["grouped_zone_count"].sum()
    ) != int(
        assignments["is_grouped"].sum()
    ):

        raise ValueError(
            "Candle-level grouped zone total does not match "
            "zone assignment observations."
        )

    if int(
        summary["region_count"].sum()
    ) != len(regions):

        raise ValueError(
            "Candle-level region total does not match "
            "region observations."
        )

    # --------------------------------------------------------
    # 6. Grouped zone percentage
    # --------------------------------------------------------

    summary["grouped_zone_percentage"] = np.where(
        summary["active_zone_count"] > 0,

        (
            summary["grouped_zone_count"]
            / summary["active_zone_count"]
            * 100
        ),

        0.0
    )

    print(
        "Candle-level summary reconciliation: PASSED"
    )

    print(
        f"Candles with regions: "
        f"{int((summary['region_count'] > 0).sum()):,}"
    )

    print(
        f"Candles without regions: "
        f"{int((summary['region_count'] == 0).sum()):,}"
    )

    return summary.reset_index()


# ============================================================
# BUILD DIAGNOSTICS
# ============================================================

def build_diagnostics(
    regions,
    assignments,
    candle_summary,
    threshold
):

    regions_per_candle = (
        regions.groupby("index")
        .size()
    )

    return {

        "threshold_atr": float(threshold),

        "region_snapshots": int(
            len(regions)
        ),

        "unique_candles_with_regions": int(
            regions["index"].nunique()
        ),

        "unique_snapshot_region_ids": int(
            regions["region_id"].nunique()
        ),

        "average_zones_per_region": float(
            regions["zone_count"].mean()
        ),

        "median_zones_per_region": float(
            regions["zone_count"].median()
        ),

        "average_region_width_atr": float(
            regions["width_atr"].mean()
        ),

        "median_region_width_atr": float(
            regions["width_atr"].median()
        ),

        "maximum_region_width_atr": float(
            regions["width_atr"].max()
        ),

        "average_regions_per_candle": float(
            regions_per_candle.mean()
        ),

        "mixed_region_snapshots": int(
            (regions["composition"] == "Mixed").sum()
        ),

        "support_region_snapshots": int(
            (regions["composition"] == "Support").sum()
        ),

        "resistance_region_snapshots": int(
            (regions["composition"] == "Resistance").sum()
        ),

        "active_zone_observations": int(
            len(assignments)
        ),

        "grouped_zone_observations": int(
            assignments["is_grouped"].sum()
        ),

        "ungrouped_zone_observations": int(
            (~assignments["is_grouped"]).sum()
        ),

        "grouped_zone_percentage": float(
            assignments["is_grouped"].mean() * 100
        ),

        "candles_without_regions": int(
            (candle_summary["region_count"] == 0).sum()
        ),

        "candles_with_regions": int(
            (candle_summary["region_count"] > 0).sum()
        ),

        "average_grouped_zones_per_candle": float(
            candle_summary["grouped_zone_count"].mean()
        ),

        "average_ungrouped_zones_per_candle": float(
            candle_summary["ungrouped_zone_count"].mean()
        )
    }


# ============================================================
# SAVE CONFIGURATION MANIFEST
# ============================================================

def save_manifest(
    threshold,
    diagnostics,
    region_file,
    assignment_file,
    candle_summary_file
):

    threshold_label = (
        f"{int(round(threshold * 100)):03d}"
    )

    manifest = {

        "project": "ATLAS",

        "version": VERSION,

        "experiment": "Full-history region reconstruction",

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "configuration": threshold_label,

        "proximity_threshold_atr": float(
            threshold
        ),

        "maximum_region_width_atr": float(
            MAX_REGION_WIDTH_ATR
        ),

        "minimum_zones_per_region": int(
            MIN_ZONES_PER_REGION
        ),

        "maximum_active_zones_supported": int(
            MAX_ACTIVE_ZONES
        ),

        "region_algorithm": (
            "Original validate_consolidated_regions_v2.py"
        ),

        "grouping_method": (
            "Exact enumeration of compatible zone groups "
            "followed by optimal non-overlapping group selection."
        ),

        "grouping_objective": [

            "Maximize number of grouped zones",

            "Minimize number of regions",

            "Minimize normalized pairwise distance"
        ],

        "historical_start_index": int(
            EXPECTED_FIRST_INDEX
        ),

        "historical_end_index": int(
            EXPECTED_LAST_INDEX
        ),

        "historical_snapshots": int(
            EXPECTED_CANDLES
        ),

        "zone_history_source": str(
            ZONE_HISTORY_FILE
        ),

        "eligible_zone_status": "active",

        "temporal_tracking": False,

        "region_ids": (
            "Snapshot-local identifiers; "
            "not persistent region identities."
        ),

        "ungrouped_zones": (
            "Preserved in the zone assignment output "
            "with assignment_status = Ungrouped."
        ),

        "snapshot_timing": (
            "Original zone-history snapshots captured before "
            "current-candle breakout detection."
        ),

        "diagnostics": diagnostics,

        "outputs": {

            "region_file": str(region_file),

            "zone_assignment_file": str(assignment_file),

            "candle_summary_file": str(candle_summary_file)
        }
    }

    manifest_file = (
        MANIFESTS_DIR
        / f"v21_4_2_regions_{threshold_label}_manifest.json"
    )

    with open(
        manifest_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4
        )

    return manifest_file


# ============================================================
# BUILD ONE THRESHOLD CONFIGURATION
# ============================================================

def build_configuration(
    active_zones,
    complete_counts,
    threshold
):

    threshold_label = (
        f"{int(round(threshold * 100)):03d}"
    )

    print("\n" + "=" * 85)

    print(
        f"V21.4.2 FULL-HISTORY RECONSTRUCTION "
        f"| {threshold:.2f} ATR"
    )

    print("=" * 85)

    print(
        f"Input active observations: "
        f"{len(active_zones):,}"
    )

    # --------------------------------------------------------
    # Run original V2 algorithm
    # --------------------------------------------------------

    print("\nRunning original V2 grouping algorithm...")

    regions = v2.build_region_history(
        active_zones,
        threshold
    )

    # --------------------------------------------------------
    # Validate regions
    # --------------------------------------------------------

    validate_regions(
        regions,
        threshold
    )

    # --------------------------------------------------------
    # Build assignments for every active zone
    # --------------------------------------------------------

    assignments = build_zone_assignments(
        active_zones,
        regions
    )

    # --------------------------------------------------------
    # Build candle-level summary
    # --------------------------------------------------------

    candle_summary = build_assignment_summary(
        assignments,
        complete_counts,
        regions
    )

    # --------------------------------------------------------
    # Output paths
    # --------------------------------------------------------

    region_file = (
        REGIONS_DIR
        / f"full_history_regions_{threshold_label}.csv"
    )

    assignment_file = (
        ASSIGNMENTS_DIR
        / f"full_history_zone_assignments_{threshold_label}.csv"
    )

    candle_summary_file = (
        SUMMARY_DIR
        / f"full_history_candle_summary_{threshold_label}.csv"
    )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    print("\nSaving region snapshots...")

    regions.to_csv(
        region_file,
        index=False
    )

    print("Saving zone assignments...")

    assignments.to_csv(
        assignment_file,
        index=False
    )

    print("Saving candle-level summary...")

    candle_summary.to_csv(
        candle_summary_file,
        index=False
    )

    # --------------------------------------------------------
    # Diagnostics
    # --------------------------------------------------------

    diagnostics = build_diagnostics(
        regions,
        assignments,
        candle_summary,
        threshold
    )

    # --------------------------------------------------------
    # Save manifest
    # --------------------------------------------------------

    manifest_file = save_manifest(
        threshold,
        diagnostics,
        region_file,
        assignment_file,
        candle_summary_file
    )

    print("\nCONFIGURATION RESULTS")

    print("-" * 85)

    for key, value in diagnostics.items():

        print(
            f"{key}: {value}"
        )

    print("\nSAVED FILES")

    print(region_file)

    print(assignment_file)

    print(candle_summary_file)

    print(manifest_file)

    return {

        **diagnostics,

        "region_file": str(region_file),

        "assignment_file": str(assignment_file),

        "candle_summary_file": str(candle_summary_file),

        "manifest_file": str(manifest_file)
    }


# ============================================================
# SAVE FINAL COMPARISON
# ============================================================

def save_comparison(results):

    comparison = pd.DataFrame(
        results
    )

    comparison_file = (
        SUMMARY_DIR
        / "v21_4_2_full_history_region_comparison.csv"
    )

    comparison.to_csv(
        comparison_file,
        index=False
    )

    print("\n" + "=" * 85)

    print("V21.4.2 THRESHOLD COMPARISON")

    print("=" * 85)

    columns = [

        "threshold_atr",

        "region_snapshots",

        "unique_candles_with_regions",

        "average_zones_per_region",

        "average_region_width_atr",

        "median_region_width_atr",

        "grouped_zone_observations",

        "ungrouped_zone_observations",

        "grouped_zone_percentage"
    ]

    print(
        comparison[columns].to_string(
            index=False
        )
    )

    print(
        f"\nSaved comparison: {comparison_file}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 85)

    print(
        "ATLAS V21.4.2 - FULL-HISTORY REGION RECONSTRUCTION"
    )

    print("=" * 85)

    create_directories()

    # --------------------------------------------------------
    # 1. Configure original V2 algorithm
    # --------------------------------------------------------

    configure_v2()

    # --------------------------------------------------------
    # 2. Load complete zone history
    # --------------------------------------------------------

    df = load_zone_history()

    # --------------------------------------------------------
    # 3. Validate active zones and historical coverage
    # --------------------------------------------------------

    active_zones, complete_counts = (
        validate_input_data(df)
    )

    # --------------------------------------------------------
    # 4. Build all three threshold configurations
    # --------------------------------------------------------

    results = []

    for threshold in PROXIMITY_THRESHOLDS:

        result = build_configuration(
            active_zones,
            complete_counts,
            threshold
        )

        results.append(result)

    # --------------------------------------------------------
    # 5. Save comparison
    # --------------------------------------------------------

    save_comparison(results)

    # --------------------------------------------------------
    # 6. Final completion
    # --------------------------------------------------------

    print("\n" + "=" * 85)

    print(
        "V21.4.2 FULL-HISTORY RECONSTRUCTION COMPLETED."
    )

    print("=" * 85)


if __name__ == "__main__":

    main()
