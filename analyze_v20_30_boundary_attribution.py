from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V20.30
# REGION BOUNDARY ATTRIBUTION ANALYSIS
# ============================================================

BASE_DIR = Path("data/processed/v19")

INPUT_DIR = BASE_DIR / "v20_11" / "regions"

OUTPUT_DIR = BASE_DIR / "v20_30_boundary_attribution"

REGION_OUTPUT_DIR = OUTPUT_DIR / "regions"

ZONE_OUTPUT_DIR = OUTPUT_DIR / "zones"

THRESHOLDS = [
    15,
    25,
    35
]

TOLERANCE = 1e-9


# ============================================================
# DIRECTORY SETUP
# ============================================================

def create_directories():

    REGION_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    ZONE_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# LOAD REGION DATA
# ============================================================

def load_regions(threshold):

    filename = (
        f"validation_regions_{threshold:03d}.csv"
    )

    filepath = INPUT_DIR / filename

    if not filepath.exists():

        raise FileNotFoundError(
            f"Missing region file: {filepath}"
        )

    regions = pd.read_csv(filepath)

    required_columns = [
        "index",
        "region_id",
        "zone_count",
        "zone_ids",
        "lower",
        "upper",
        "middle",
        "width",
        "atr",
        "proximity_threshold_atr"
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

    if regions.empty:

        raise ValueError(
            f"Empty region dataset: {filepath}"
        )

    if regions.duplicated(
        ["index", "region_id"]
    ).any():

        raise ValueError(
            "Duplicate region snapshot identifiers."
        )

    print(
        f"Loaded {len(regions):,} regions "
        f"for threshold {threshold / 100:.2f} ATR."
    )

    return regions


# ============================================================
# LOAD ZONE DATA
# ============================================================

def load_zones(regions):

    filepath = Path(
        "data/processed/zone_history.csv"
    )

    if not filepath.exists():

        raise FileNotFoundError(
            f"Missing zone history: {filepath}"
        )

    print("\nLoading zone history...")

    zones = pd.read_csv(
        filepath,
        usecols=[
            "index",
            "zone_id",
            "status",
            "lower",
            "upper"
        ]
    )

    zones["index"] = zones["index"].astype(int)

    zones["zone_id"] = zones["zone_id"].astype(int)

    zones = zones[
        zones["index"].between(
            int(regions["index"].min()),
            int(regions["index"].max())
        )
    ].copy()

    if zones.duplicated(
        ["index", "zone_id"]
    ).any():

        raise ValueError(
            "Duplicate zone snapshot keys detected."
        )

    if not np.isfinite(
        zones[["lower", "upper"]].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Non-finite zone boundaries detected."
        )

    if (
        zones["upper"] < zones["lower"]
    ).any():

        raise ValueError(
            "Invalid zone geometry detected."
        )

    print(
        f"Zone observations: {len(zones):,}"
    )

    print(
        f"Unique zone IDs: {zones['zone_id'].nunique():,}"
    )

    print(
        f"Unique zone snapshots: "
        f"{zones[['index', 'zone_id']].drop_duplicates().shape[0]:,}"
    )

    return zones


# ============================================================
# PARSE REGION MEMBERSHIP
# ============================================================

def parse_zone_ids(value):

    if pd.isna(value):

        raise ValueError(
            "Missing constituent zone IDs."
        )

    zone_ids = [
        int(item)
        for item in str(value).split(",")
    ]

    if not zone_ids:

        raise ValueError(
            "Empty constituent zone membership."
        )

    if len(zone_ids) != len(set(zone_ids)):

        raise ValueError(
            "Duplicate constituent zone IDs within a region."
        )

    return zone_ids


# ============================================================
# VALIDATE REGION MEMBERSHIP
# ============================================================

def validate_membership(
    regions,
    zone_lookup
):

    print("\nValidating constituent membership...")

    missing_members = 0

    inactive_members = 0

    count_mismatches = 0

    for row in regions.itertuples(index=False):

        zone_ids = parse_zone_ids(
            row.zone_ids
        )

        if len(zone_ids) != int(row.zone_count):

            count_mismatches += 1

            continue

        keys = [
            (int(row.index), zone_id)
            for zone_id in zone_ids
        ]

        try:

            members = zone_lookup.loc[keys]

        except KeyError:

            missing_members += 1

            continue

        if not (
            members["status"] == "active"
        ).all():

            inactive_members += 1

    print(
        f"Membership count mismatches: {count_mismatches:,}"
    )

    print(
        f"Regions with missing members: {missing_members:,}"
    )

    print(
        f"Regions with inactive members: {inactive_members:,}"
    )

    if (
        missing_members
        or inactive_members
        or count_mismatches
    ):

        raise ValueError(
            "Constituent membership validation failed."
        )

    print("Membership validation: PASSED")


# ============================================================
# ATTRIBUTE ONE REGION
# ============================================================

def attribute_region(
    row,
    zone_lookup
):

    zone_ids = parse_zone_ids(
        row.zone_ids
    )

    keys = [
        (int(row.index), zone_id)
        for zone_id in zone_ids
    ]

    members = zone_lookup.loc[keys]

    member_lower = members["lower"].to_numpy(
        dtype=float
    )

    member_upper = members["upper"].to_numpy(
        dtype=float
    )

    # --------------------------------------------------------
    # Reconstruct boundaries
    # --------------------------------------------------------

    reconstructed_lower = np.min(
        member_lower
    )

    reconstructed_upper = np.max(
        member_upper
    )

    # --------------------------------------------------------
    # Verify exact construction
    # --------------------------------------------------------

    if not np.isclose(
        reconstructed_lower,
        row.lower,
        rtol=0,
        atol=TOLERANCE
    ):

        raise ValueError(
            f"Lower boundary reconstruction failed: "
            f"{row.region_id}"
        )

    if not np.isclose(
        reconstructed_upper,
        row.upper,
        rtol=0,
        atol=TOLERANCE
    ):

        raise ValueError(
            f"Upper boundary reconstruction failed: "
            f"{row.region_id}"
        )

    # --------------------------------------------------------
    # Identify all boundary controllers
    # --------------------------------------------------------

    lower_mask = np.isclose(
        member_lower,
        reconstructed_lower,
        rtol=0,
        atol=TOLERANCE
    )

    upper_mask = np.isclose(
        member_upper,
        reconstructed_upper,
        rtol=0,
        atol=TOLERANCE
    )

    lower_controllers = sorted(
        members.loc[lower_mask].index.get_level_values(
            "zone_id"
        ).astype(int).tolist()
    )

    upper_controllers = sorted(
        members.loc[upper_mask].index.get_level_values(
            "zone_id"
        ).astype(int).tolist()
    )

    # --------------------------------------------------------
    # Controller relationships
    # --------------------------------------------------------

    lower_set = set(
        lower_controllers
    )

    upper_set = set(
        upper_controllers
    )

    shared_controllers = (
        lower_set & upper_set
    )

    all_controllers = (
        lower_set | upper_set
    )

    # --------------------------------------------------------
    # Construct attribution record
    # --------------------------------------------------------

    return {

        "index": int(row.index),

        "region_id": row.region_id,

        "zone_count": int(row.zone_count),

        "region_lower": float(row.lower),

        "region_upper": float(row.upper),

        "region_middle": float(row.middle),

        "region_width": float(row.width),

        "reconstructed_lower": float(
            reconstructed_lower
        ),

        "reconstructed_upper": float(
            reconstructed_upper
        ),

        "lower_boundary_zone_ids": ",".join(
            map(str, lower_controllers)
        ),

        "upper_boundary_zone_ids": ",".join(
            map(str, upper_controllers)
        ),

        "lower_controller_count": len(
            lower_controllers
        ),

        "upper_controller_count": len(
            upper_controllers
        ),

        "shared_controller_count": len(
            shared_controllers
        ),

        "unique_boundary_controller_count": len(
            all_controllers
        ),

        "lower_boundary_tied": (
            len(lower_controllers) > 1
        ),

        "upper_boundary_tied": (
            len(upper_controllers) > 1
        ),

        "same_zone_controls_both_boundaries": (
            len(shared_controllers) > 0
        ),

        "all_zones_control_boundaries": (
            len(all_controllers) == len(zone_ids)
        )
    }


# ============================================================
# BUILD REGION ATTRIBUTION DATASET
# ============================================================

def build_region_attribution(
    regions,
    zone_lookup
):

    records = []

    print("\nAttributing region boundaries...")

    for position, row in enumerate(
        regions.itertuples(index=False),
        start=1
    ):

        records.append(
            attribute_region(
                row,
                zone_lookup
            )
        )

        if position % 5000 == 0:

            print(
                f"Processed {position:,} regions..."
            )

    result = pd.DataFrame(
        records
    )

    if len(result) != len(regions):

        raise ValueError(
            "Attribution row count mismatch."
        )

    return result


# ============================================================
# BUILD ZONE-LEVEL ATTRIBUTION
# ============================================================

def build_zone_attribution(
    regions,
    region_attribution
):

    print("\nAggregating zone-level attribution...")

    zone_records = {}

    for region, attribution in zip(
        regions.itertuples(index=False),
        region_attribution.itertuples(index=False)
    ):

        member_ids = parse_zone_ids(
            region.zone_ids
        )

        lower_ids = [
            int(x)
            for x in attribution.lower_boundary_zone_ids.split(",")
        ]

        upper_ids = [
            int(x)
            for x in attribution.upper_boundary_zone_ids.split(",")
        ]

        lower_set = set(lower_ids)

        upper_set = set(upper_ids)

        for zone_id in member_ids:

            if zone_id not in zone_records:

                zone_records[zone_id] = {

                    "zone_id": zone_id,

                    "member_region_observations": 0,

                    "lower_controller_observations": 0,

                    "upper_controller_observations": 0,

                    "both_boundary_controller_observations": 0,

                    "boundary_controller_observations": 0
                }

            record = zone_records[zone_id]

            record[
                "member_region_observations"
            ] += 1

            is_lower = (
                zone_id in lower_set
            )

            is_upper = (
                zone_id in upper_set
            )

            if is_lower:

                record[
                    "lower_controller_observations"
                ] += 1

            if is_upper:

                record[
                    "upper_controller_observations"
                ] += 1

            if is_lower or is_upper:

                record[
                    "boundary_controller_observations"
                ] += 1

            if is_lower and is_upper:

                record[
                    "both_boundary_controller_observations"
                ] += 1

    result = pd.DataFrame(
        list(zone_records.values())
    )

    # --------------------------------------------------------
    # Calculate attribution rates
    # --------------------------------------------------------

    result["lower_control_rate"] = (
        result["lower_controller_observations"]
        / result["member_region_observations"]
    )

    result["upper_control_rate"] = (
        result["upper_controller_observations"]
        / result["member_region_observations"]
    )

    result["boundary_control_rate"] = (
        result["boundary_controller_observations"]
        / result["member_region_observations"]
    )

    result["both_boundary_control_rate"] = (
        result["both_boundary_controller_observations"]
        / result["member_region_observations"]
    )

    result = result.sort_values(
        [
            "boundary_controller_observations",
            "member_region_observations",
            "zone_id"
        ],
        ascending=[
            False,
            False,
            True
        ]
    ).reset_index(drop=True)

    return result


# ============================================================
# CALCULATE SUMMARY
# ============================================================

def calculate_summary(
    threshold,
    regions,
    region_attribution,
    zone_attribution
):

    total = len(
        region_attribution
    )

    same_controller = int(
        region_attribution[
            "same_zone_controls_both_boundaries"
        ].sum()
    )

    lower_ties = int(
        region_attribution[
            "lower_boundary_tied"
        ].sum()
    )

    upper_ties = int(
        region_attribution[
            "upper_boundary_tied"
        ].sum()
    )

    all_zones_control = int(
        region_attribution[
            "all_zones_control_boundaries"
        ].sum()
    )

    unique_zone_count = int(
        zone_attribution["zone_id"].nunique()
    )

    total_member_observations = int(
        zone_attribution[
            "member_region_observations"
        ].sum()
    )

    total_controller_observations = int(
        zone_attribution[
            "boundary_controller_observations"
        ].sum()
    )

    return {

        "threshold_atr": threshold / 100,

        "region_observations": total,

        "unique_candles": int(
            regions["index"].nunique()
        ),

        "unique_constituent_zone_ids": unique_zone_count,

        "lower_boundary_tied_regions": lower_ties,

        "lower_boundary_tied_rate": (
            lower_ties / total
        ),

        "upper_boundary_tied_regions": upper_ties,

        "upper_boundary_tied_rate": (
            upper_ties / total
        ),

        "same_zone_controls_both_regions": same_controller,

        "same_zone_controls_both_rate": (
            same_controller / total
        ),

        "all_member_zones_control_a_boundary": (
            all_zones_control
        ),

        "all_member_zones_control_rate": (
            all_zones_control / total
        ),

        "total_member_region_observations": (
            total_member_observations
        ),

        "total_boundary_controller_observations": (
            total_controller_observations
        ),

        "average_boundary_controllers_per_region": (
            region_attribution[
                "unique_boundary_controller_count"
            ].mean()
        ),

        "average_lower_controllers_per_region": (
            region_attribution[
                "lower_controller_count"
            ].mean()
        ),

        "average_upper_controllers_per_region": (
            region_attribution[
                "upper_controller_count"
            ].mean()
        ),

        "exact_reconstruction_success": (
            len(region_attribution) == total
        )
    }


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_outputs(
    threshold,
    region_attribution,
    zone_attribution
):

    label = f"{threshold:03d}"

    region_file = (
        REGION_OUTPUT_DIR
        / f"region_boundary_attribution_{label}.csv"
    )

    zone_file = (
        ZONE_OUTPUT_DIR
        / f"zone_boundary_attribution_{label}.csv"
    )

    region_attribution.to_csv(
        region_file,
        index=False
    )

    zone_attribution.to_csv(
        zone_file,
        index=False
    )

    print("\nSaved:")
    print(region_file)
    print(zone_file)


# ============================================================
# RUN ONE THRESHOLD
# ============================================================

def run_threshold(threshold):

    print("\n" + "=" * 80)

    print(
        f"V20.30 BOUNDARY ATTRIBUTION "
        f"| {threshold / 100:.2f} ATR"
    )

    print("=" * 80)

    # --------------------------------------------------------
    # Load regions
    # --------------------------------------------------------

    regions = load_regions(
        threshold
    )

    # --------------------------------------------------------
    # Load corresponding zone snapshots
    # --------------------------------------------------------

    zones = load_zones(
        regions
    )

    # --------------------------------------------------------
    # Build lookup
    # --------------------------------------------------------

    zone_lookup = zones.set_index(
        ["index", "zone_id"]
    )[[
        "lower",
        "upper",
        "status"
    ]]

    # --------------------------------------------------------
    # Validate membership
    # --------------------------------------------------------

    validate_membership(
        regions,
        zone_lookup
    )

    # --------------------------------------------------------
    # Attribute boundaries
    # --------------------------------------------------------

    region_attribution = build_region_attribution(
        regions,
        zone_lookup
    )

    # --------------------------------------------------------
    # Aggregate zone-level statistics
    # --------------------------------------------------------

    zone_attribution = build_zone_attribution(
        regions,
        region_attribution
    )

    # --------------------------------------------------------
    # Calculate summary
    # --------------------------------------------------------

    summary = calculate_summary(
        threshold,
        regions,
        region_attribution,
        zone_attribution
    )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    save_outputs(
        threshold,
        region_attribution,
        zone_attribution
    )

    print("\nTHRESHOLD SUMMARY")
    print("-" * 80)

    for key, value in summary.items():

        print(
            f"{key}: {value}"
        )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)

    print(
        "ATLAS V20.30 - REGION BOUNDARY ATTRIBUTION"
    )

    print("=" * 80)

    create_directories()

    summaries = []

    for threshold in THRESHOLDS:

        summary = run_threshold(
            threshold
        )

        summaries.append(
            summary
        )

    summary_df = pd.DataFrame(
        summaries
    )

    summary_file = (
        OUTPUT_DIR
        / "v20_30_boundary_attribution_summary.csv"
    )

    summary_df.to_csv(
        summary_file,
        index=False
    )

    print("\n" + "=" * 80)

    print(
        "FINAL THRESHOLD COMPARISON"
    )

    print("=" * 80)

    display_columns = [

        "threshold_atr",

        "region_observations",

        "unique_constituent_zone_ids",

        "lower_boundary_tied_rate",

        "upper_boundary_tied_rate",

        "same_zone_controls_both_rate",

        "average_boundary_controllers_per_region"
    ]

    print(
        summary_df[
            display_columns
        ].to_string(index=False)
    )

    print("\nSummary saved:")
    print(summary_file)

    print("\n" + "=" * 80)

    print(
        "V20.30 BOUNDARY ATTRIBUTION COMPLETED."
    )

    print("=" * 80)


if __name__ == "__main__":

    main()