from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


# ============================================================
# ATLAS V20.29
# GEOMETRIC CONTINUITY UNDER ZONE REPLACEMENT
# ============================================================

BASE_DIR = Path("data/processed/v19")

INPUT_DIR = BASE_DIR / "v20_11" / "regions"

OUTPUT_DIR = (
    BASE_DIR /
    "v20_29_geometric_continuity_under_replacement"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


THRESHOLDS = {
    15: "validation_regions_015.csv",
    25: "validation_regions_025.csv",
    35: "validation_regions_035.csv",
}

LAGS = [1, 3, 6, 12]

TIME_BLOCK_SIZE = 1440

MINOR_JACCARD_THRESHOLD = 0.50

# Maximum midpoint displacement, measured in current ATR.
GEOMETRIC_MATCH_THRESHOLDS_ATR = [0.25, 0.50, 1.00]

EPSILON = 1e-12


# ============================================================
# INPUT VALIDATION
# ============================================================

REQUIRED_COLUMNS = [
    "index",
    "time",
    "region_id",
    "zone_ids",
    "lower",
    "upper",
    "middle",
    "width",
    "atr",
]


def parse_zone_ids(value):

    if pd.isna(value):
        return set()

    return {
        item.strip()
        for item in str(value).split(",")
        if item.strip()
    }


def load_regions(path):

    df = pd.read_csv(path)

    missing = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns in {path}: {sorted(missing)}"
        )

    numeric_columns = [
        "index",
        "lower",
        "upper",
        "middle",
        "width",
        "atr",
    ]

    for col in numeric_columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(
        subset=numeric_columns
    ).copy()

    df["index"] = df["index"].astype(int)

    df["zone_set"] = df["zone_ids"].apply(
        parse_zone_ids
    )

    df["zone_count_parsed"] = df["zone_set"].apply(
        len
    )

    if (df["atr"] <= 0).any():

        raise ValueError(
            "Non-positive ATR detected."
        )

    if (df["upper"] < df["lower"]).any():

        raise ValueError(
            "Invalid region boundaries detected."
        )

    if df["zone_count_parsed"].eq(0).any():

        raise ValueError(
            "Region with empty zone composition detected."
        )

    if df.duplicated(
        ["index", "region_id"]
    ).any():

        raise ValueError(
            "Duplicate region_id within the same candle detected."
        )

    df["time_block"] = (
        df["index"] // TIME_BLOCK_SIZE
    )

    df = df.sort_values(
        ["index", "region_id"]
    ).reset_index(drop=True)

    return df


# ============================================================
# GEOMETRY METRICS
# ============================================================

def calculate_geometry(previous, current):

    prev_lower = float(previous["lower"])
    prev_upper = float(previous["upper"])

    curr_lower = float(current["lower"])
    curr_upper = float(current["upper"])

    prev_middle = float(previous["middle"])
    curr_middle = float(current["middle"])

    prev_width = float(previous["width"])
    curr_width = float(current["width"])

    intersection = max(
        0.0,
        min(prev_upper, curr_upper)
        - max(prev_lower, curr_lower)
    )

    union = (
        max(prev_upper, curr_upper)
        - min(prev_lower, curr_lower)
    )

    iou = (
        intersection / union
        if union > EPSILON
        else 1.0
    )

    reference_atr = float(current["atr"])

    lower_change = curr_lower - prev_lower
    upper_change = curr_upper - prev_upper

    midpoint_change = curr_middle - prev_middle

    width_change = curr_width - prev_width

    return {

        "lower_change": lower_change,

        "upper_change": upper_change,

        "midpoint_change": midpoint_change,

        "midpoint_displacement_atr": (
            abs(midpoint_change) / reference_atr
        ),

        "signed_midpoint_change_atr": (
            midpoint_change / reference_atr
        ),

        "lower_displacement_atr": (
            abs(lower_change) / reference_atr
        ),

        "upper_displacement_atr": (
            abs(upper_change) / reference_atr
        ),

        "signed_lower_change_atr": (
            lower_change / reference_atr
        ),

        "signed_upper_change_atr": (
            upper_change / reference_atr
        ),

        "width_change": width_change,

        "width_change_atr": (
            width_change / reference_atr
        ),

        "absolute_width_change_atr": (
            abs(width_change) / reference_atr
        ),

        "previous_width_atr": (
            prev_width / float(previous["atr"])
        ),

        "current_width_atr": (
            curr_width / reference_atr
        ),

        "interval_iou": iou,

        "interval_intersection": intersection,

        "interval_union": union,

        "interval_gap": max(
            0.0,
            max(prev_lower, curr_lower)
            - min(prev_upper, curr_upper)
        ),

        "interval_gap_atr": (
            max(
                0.0,
                max(prev_lower, curr_lower)
                - min(prev_upper, curr_upper)
            )
            / reference_atr
        ),
    }


# ============================================================
# COMPOSITION METRICS
# ============================================================

def calculate_composition(previous, current):

    prev_zones = previous["zone_set"]
    curr_zones = current["zone_set"]

    shared = prev_zones & curr_zones

    union = prev_zones | curr_zones

    jaccard = (
        len(shared) / len(union)
        if union
        else 0.0
    )

    previous_coverage = (
        len(shared) / len(prev_zones)
        if prev_zones
        else 0.0
    )

    current_coverage = (
        len(shared) / len(curr_zones)
        if curr_zones
        else 0.0
    )

    if jaccard >= 1.0 - EPSILON:

        category = "Unchanged"

    elif jaccard >= MINOR_JACCARD_THRESHOLD:

        category = "Minor_Change"

    else:

        category = "Major_Change"

    return {

        "shared_zone_count": len(shared),

        "previous_zone_count": len(prev_zones),

        "current_zone_count": len(curr_zones),

        "zone_jaccard": jaccard,

        "previous_zone_coverage": previous_coverage,

        "current_zone_coverage": current_coverage,

        "added_zone_count": len(curr_zones - prev_zones),

        "removed_zone_count": len(prev_zones - curr_zones),

        "composition_category": category,

        "shared_zone_ids": ",".join(
            sorted(shared)
        ),

        "added_zone_ids": ",".join(
            sorted(curr_zones - prev_zones)
        ),

        "removed_zone_ids": ",".join(
            sorted(prev_zones - curr_zones)
        ),
    }


# ============================================================
# CANDLE PAIR PREPARATION
# ============================================================

def prepare_candle_pairs(df, lag):

    indices = set(
        df["index"].unique()
    )

    valid_indices = sorted(
        index
        for index in indices
        if (
            index - lag in indices
            and
            index // TIME_BLOCK_SIZE
            == (index - lag) // TIME_BLOCK_SIZE
        )
    )

    grouped = {

        index: group.to_dict("records")

        for index, group in df.groupby("index")

    }

    return valid_indices, grouped


# ============================================================
# V20.29A
# PARTIAL REPLACEMENT
# ============================================================

def analyze_partial_replacement(
    previous_records,
    current_records,
    threshold,
    lag,
    previous_index,
    current_index
):

    candidates = []

    previous_degrees = {

        str(row["region_id"]): 0

        for row in previous_records

    }

    current_degrees = {

        str(row["region_id"]): 0

        for row in current_records

    }

    # --------------------------------------------------------
    # Find all shared-identity relationships.
    # This intentionally preserves V20.28's many-to-many
    # transition graph.
    # --------------------------------------------------------

    for previous in previous_records:

        for current in current_records:

            composition = calculate_composition(
                previous,
                current
            )

            if composition["shared_zone_count"] == 0:
                continue

            previous_id = str(
                previous["region_id"]
            )

            current_id = str(
                current["region_id"]
            )

            previous_degrees[previous_id] += 1

            current_degrees[current_id] += 1

            candidates.append(
                (
                    previous,
                    current,
                    composition
                )
            )

    rows = []

    for previous, current, composition in candidates:

        previous_id = str(
            previous["region_id"]
        )

        current_id = str(
            current["region_id"]
        )

        previous_degree = previous_degrees[
            previous_id
        ]

        current_degree = current_degrees[
            current_id
        ]

        is_split = previous_degree > 1

        is_merge = current_degree > 1

        if is_split and is_merge:

            relationship = "Split_Merge"

        elif is_split:

            relationship = "Split"

        elif is_merge:

            relationship = "Merge"

        else:

            relationship = "One_To_One"

        geometry = calculate_geometry(
            previous,
            current
        )

        row = {

            "threshold": threshold,

            "lag_candles": lag,

            "previous_index": previous_index,

            "current_index": current_index,

            "previous_region_id": previous_id,

            "current_region_id": current_id,

            "previous_time": previous["time"],

            "current_time": current["time"],

            "time_block": (
                current_index // TIME_BLOCK_SIZE
            ),

            "relationship_type": relationship,

            "previous_region_degree": previous_degree,

            "current_region_degree": current_degree,

            "transition_basis": "Shared_Zone_Identity",

            **composition,

            **geometry,

        }

        rows.append(row)

    return rows


# ============================================================
# IDENTIFY IDENTITY-UNMATCHED REGIONS
# ============================================================

def identify_identity_unmatched(
    previous_records,
    current_records
):

    previous_matched = set()
    current_matched = set()

    for previous in previous_records:

        for current in current_records:

            if (
                previous["zone_set"]
                & current["zone_set"]
            ):

                previous_matched.add(
                    str(previous["region_id"])
                )

                current_matched.add(
                    str(current["region_id"])
                )

    unmatched_previous = [

        row

        for row in previous_records

        if str(row["region_id"]) not in previous_matched

    ]

    unmatched_current = [

        row

        for row in current_records

        if str(row["region_id"]) not in current_matched

    ]

    return unmatched_previous, unmatched_current


# ============================================================
# ONE-TO-ONE GEOMETRIC ASSIGNMENT
# ============================================================

def one_to_one_geometric_matching(
    previous_records,
    current_records,
    max_distance_atr
):

    n_previous = len(previous_records)
    n_current = len(current_records)

    if n_previous == 0 or n_current == 0:

        return [], list(range(n_previous)), list(range(n_current))

    # --------------------------------------------------------
    # Cost matrix with dummy assignments.
    #
    # Real matches are allowed only within the predefined
    # midpoint-distance threshold.
    #
    # Dummy assignments allow regions to remain unmatched.
    #
    # The penalty makes valid matches preferable to leaving
    # both regions unmatched.
    # --------------------------------------------------------

    size = n_previous + n_current

    penalty = max_distance_atr + 1.0

    invalid_cost = 1e9

    cost = np.full(
        (size, size),
        invalid_cost,
        dtype=float
    )

    distance_matrix = np.full(
        (n_previous, n_current),
        np.nan,
        dtype=float
    )

    # Real previous-to-current matches.
    for i, previous in enumerate(previous_records):

        for j, current in enumerate(current_records):

            distance = (
                abs(
                    float(current["middle"])
                    - float(previous["middle"])
                )
                / float(current["atr"])
            )

            distance_matrix[i, j] = distance

            if distance <= max_distance_atr + EPSILON:

                cost[i, j] = distance

    # Each previous region can choose its own unmatched dummy.
    for i in range(n_previous):

        cost[
            i,
            n_current + i
        ] = penalty

    # Each current region can choose its own unmatched dummy.
    for j in range(n_current):

        cost[
            n_previous + j,
            j
        ] = penalty

    # Dummy-to-dummy assignments.
    cost[
        n_previous:,
        n_current:
    ] = 0.0

    row_indices, col_indices = linear_sum_assignment(
        cost
    )

    matches = []

    matched_previous = set()
    matched_current = set()

    for row_index, col_index in zip(
        row_indices,
        col_indices
    ):

        if (
            row_index < n_previous
            and col_index < n_current
        ):

            distance = distance_matrix[
                row_index,
                col_index
            ]

            if (
                np.isfinite(distance)
                and distance <= max_distance_atr + EPSILON
            ):

                matches.append(
                    (
                        row_index,
                        col_index,
                        float(distance)
                    )
                )

                matched_previous.add(row_index)

                matched_current.add(col_index)

    unmatched_previous = [

        i

        for i in range(n_previous)

        if i not in matched_previous

    ]

    unmatched_current = [

        j

        for j in range(n_current)

        if j not in matched_current

    ]

    return (
        matches,
        unmatched_previous,
        unmatched_current
    )


# ============================================================
# V20.29B
# COMPLETE REPLACEMENT / GEOMETRIC PROXIMITY
# ============================================================

def analyze_complete_replacement(
    previous_records,
    current_records,
    threshold,
    lag,
    previous_index,
    current_index,
    max_distance_atr
):

    unmatched_previous, unmatched_current = (
        identify_identity_unmatched(
            previous_records,
            current_records
        )
    )

    matches, remaining_previous, remaining_current = (
        one_to_one_geometric_matching(
            unmatched_previous,
            unmatched_current,
            max_distance_atr
        )
    )

    rows = []

    for (
        previous_position,
        current_position,
        distance
    ) in matches:

        previous = unmatched_previous[
            previous_position
        ]

        current = unmatched_current[
            current_position
        ]

        composition = calculate_composition(
            previous,
            current
        )

        geometry = calculate_geometry(
            previous,
            current
        )

        # These pairs have no shared zone IDs by construction.
        if composition["shared_zone_count"] != 0:

            raise RuntimeError(
                "Complete replacement match unexpectedly "
                "contains shared zone identity."
            )

        row = {

            "threshold": threshold,

            "lag_candles": lag,

            "previous_index": previous_index,

            "current_index": current_index,

            "previous_region_id": str(
                previous["region_id"]
            ),

            "current_region_id": str(
                current["region_id"]
            ),

            "previous_time": previous["time"],

            "current_time": current["time"],

            "time_block": (
                current_index // TIME_BLOCK_SIZE
            ),

            "transition_basis": (
                "One_To_One_Geometric_Match"
            ),

            "matching_distance_threshold_atr": (
                max_distance_atr
            ),

            "matching_midpoint_distance_atr": distance,

            "identity_relationship": (
                "Complete_Zone_Disjoint"
            ),

            **composition,

            **geometry,

        }

        rows.append(row)

    audit = {

        "threshold": threshold,

        "lag_candles": lag,

        "previous_index": previous_index,

        "current_index": current_index,

        "time_block": (
            current_index // TIME_BLOCK_SIZE
        ),

        "geometric_match_threshold_atr": (
            max_distance_atr
        ),

        "identity_unmatched_previous": len(
            unmatched_previous
        ),

        "identity_unmatched_current": len(
            unmatched_current
        ),

        "geometric_matches": len(matches),

        "remaining_unmatched_previous": len(
            remaining_previous
        ),

        "remaining_unmatched_current": len(
            remaining_current
        ),

    }

    return rows, audit


# ============================================================
# SUMMARY HELPERS
# ============================================================

def summarize_geometry(
    df,
    grouping,
    count_column
):

    if df.empty:
        return pd.DataFrame()

    summary = (

        df

        .groupby(
            grouping,
            dropna=False
        )

        .agg(

            transition_count=(
                count_column,
                "size"
            ),

            mean_zone_jaccard=(
                "zone_jaccard",
                "mean"
            ),

            median_zone_jaccard=(
                "zone_jaccard",
                "median"
            ),

            mean_interval_iou=(
                "interval_iou",
                "mean"
            ),

            median_interval_iou=(
                "interval_iou",
                "median"
            ),

            mean_midpoint_displacement_atr=(
                "midpoint_displacement_atr",
                "mean"
            ),

            median_midpoint_displacement_atr=(
                "midpoint_displacement_atr",
                "median"
            ),

            mean_lower_displacement_atr=(
                "lower_displacement_atr",
                "mean"
            ),

            mean_upper_displacement_atr=(
                "upper_displacement_atr",
                "mean"
            ),

            mean_absolute_width_change_atr=(
                "absolute_width_change_atr",
                "mean"
            ),

            median_absolute_width_change_atr=(
                "absolute_width_change_atr",
                "median"
            ),

        )

        .reset_index()

    )

    return summary


def build_partial_summary(transitions):

    if transitions.empty:
        return pd.DataFrame()

    grouping = [

        "threshold",

        "lag_candles",

        "relationship_type",

        "composition_category",

    ]

    return summarize_geometry(
        transitions,
        grouping,
        "current_region_id"
    )


def build_complete_summary(matches):

    if matches.empty:
        return pd.DataFrame()

    grouping = [

        "threshold",

        "lag_candles",

        "matching_distance_threshold_atr",

    ]

    return summarize_geometry(
        matches,
        grouping,
        "current_region_id"
    )


def build_complete_audit_summary(audit):

    if audit.empty:
        return pd.DataFrame()

    grouping = [

        "threshold",

        "lag_candles",

        "geometric_match_threshold_atr",

    ]

    summary = (

        audit

        .groupby(grouping)

        .agg(

            candle_pairs=(
                "current_index",
                "size"
            ),

            identity_unmatched_previous=(
                "identity_unmatched_previous",
                "sum"
            ),

            identity_unmatched_current=(
                "identity_unmatched_current",
                "sum"
            ),

            geometric_matches=(
                "geometric_matches",
                "sum"
            ),

            remaining_unmatched_previous=(
                "remaining_unmatched_previous",
                "sum"
            ),

            remaining_unmatched_current=(
                "remaining_unmatched_current",
                "sum"
            ),

        )

        .reset_index()

    )

    summary["previous_match_rate_pct"] = (

        100
        * summary["geometric_matches"]
        / summary["identity_unmatched_previous"].replace(
            0,
            np.nan
        )

    )

    summary["current_match_rate_pct"] = (

        100
        * summary["geometric_matches"]
        / summary["identity_unmatched_current"].replace(
            0,
            np.nan
        )

    )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 90)

    print(
        "ATLAS V20.29 - GEOMETRIC CONTINUITY UNDER ZONE REPLACEMENT"
    )

    print("=" * 90)

    print("\nMETHODOLOGY")

    print("- Partial replacement uses shared zone identity.")

    print("- Partial replacement retains the V20.28 many-to-many graph.")

    print("- Complete replacement begins with identity-unmatched regions.")

    print("- Complete replacement requires zero shared zone IDs.")

    print("- Complete replacement uses one-to-one geometric assignment.")

    print("- Matching distance uses current ATR.")

    print("- Unmatched regions are not forcibly assigned.")

    print("- All comparisons remain inside 1,440-candle time blocks.")

    print("- No statistical significance testing is performed.")

    print("\nGeometric matching thresholds:")

    print(GEOMETRIC_MATCH_THRESHOLDS_ATR)

    print("\nOutput directory:")

    print(OUTPUT_DIR)

    all_partial = []

    all_complete = []

    all_complete_audits = []

    # ========================================================
    # THRESHOLD LOOP
    # ========================================================

    for threshold, filename in THRESHOLDS.items():

        print("\n" + "=" * 90)

        print(f"THRESHOLD: {threshold}")

        print("=" * 90)

        input_path = INPUT_DIR / filename

        df = load_regions(input_path)

        print(
            f"Region observations: {len(df):,}"
        )

        print(
            f"Unique validation candles: {df['index'].nunique():,}"
        )

        print(
            f"Time blocks: {df['time_block'].nunique():,}"
        )

        for lag in LAGS:

            print("\n" + "-" * 80)

            print(f"LAG: {lag}")

            print("-" * 80)

            valid_indices, grouped = prepare_candle_pairs(
                df,
                lag
            )

            partial_rows = []

            complete_rows_by_threshold = {

                distance: []

                for distance in GEOMETRIC_MATCH_THRESHOLDS_ATR

            }

            complete_audits_by_threshold = {

                distance: []

                for distance in GEOMETRIC_MATCH_THRESHOLDS_ATR

            }

            for current_index in valid_indices:

                previous_index = current_index - lag

                previous_records = grouped[
                    previous_index
                ]

                current_records = grouped[
                    current_index
                ]

                # --------------------------------------------
                # V20.29A: PARTIAL REPLACEMENT
                # --------------------------------------------

                partial = analyze_partial_replacement(

                    previous_records,

                    current_records,

                    threshold,

                    lag,

                    previous_index,

                    current_index,

                )

                partial_rows.extend(partial)

                # --------------------------------------------
                # V20.29B: COMPLETE REPLACEMENT
                # --------------------------------------------

                for distance in GEOMETRIC_MATCH_THRESHOLDS_ATR:

                    complete, audit = (
                        analyze_complete_replacement(

                            previous_records,

                            current_records,

                            threshold,

                            lag,

                            previous_index,

                            current_index,

                            distance,

                        )
                    )

                    complete_rows_by_threshold[
                        distance
                    ].extend(complete)

                    complete_audits_by_threshold[
                        distance
                    ].append(audit)

            partial_df = pd.DataFrame(
                partial_rows
            )

            partial_path = (

                OUTPUT_DIR /

                f"v20_29A_partial_{threshold:03d}_lag_{lag}.csv"

            )

            partial_df.to_csv(
                partial_path,
                index=False
            )

            print(
                f"Partial replacement transitions: "
                f"{len(partial_df):,}"
            )

            if not partial_df.empty:

                all_partial.append(partial_df)

            # -----------------------------------------------
            # WRITE COMPLETE REPLACEMENT OUTPUTS
            # -----------------------------------------------

            for distance in GEOMETRIC_MATCH_THRESHOLDS_ATR:

                complete_df = pd.DataFrame(
                    complete_rows_by_threshold[distance]
                )

                audit_df = pd.DataFrame(
                    complete_audits_by_threshold[distance]
                )

                distance_label = str(
                    distance
                ).replace(".", "")

                complete_path = (

                    OUTPUT_DIR /

                    f"v20_29B_complete_{threshold:03d}"
                    f"_lag_{lag}_distance_{distance_label}.csv"

                )

                audit_path = (

                    OUTPUT_DIR /

                    f"v20_29B_audit_{threshold:03d}"
                    f"_lag_{lag}_distance_{distance_label}.csv"

                )

                complete_df.to_csv(
                    complete_path,
                    index=False
                )

                audit_df.to_csv(
                    audit_path,
                    index=False
                )

                print(
                    f"  Complete replacements at "
                    f"{distance:.2f} ATR: "
                    f"{len(complete_df):,}"
                )

                if not complete_df.empty:

                    all_complete.append(
                        complete_df
                    )

                if not audit_df.empty:

                    all_complete_audits.append(
                        audit_df
                    )

    # ========================================================
    # COMBINED PARTIAL OUTPUTS
    # ========================================================

    print("\n" + "=" * 90)

    print("BUILDING COMBINED OUTPUTS")

    print("=" * 90)

    if all_partial:

        combined_partial = pd.concat(
            all_partial,
            ignore_index=True
        )

    else:

        combined_partial = pd.DataFrame()

    combined_partial.to_csv(

        OUTPUT_DIR /
        "v20_29A_combined_partial_replacement.csv",

        index=False

    )

    partial_summary = build_partial_summary(
        combined_partial
    )

    partial_summary.to_csv(

        OUTPUT_DIR /
        "v20_29A_partial_summary.csv",

        index=False

    )

    print(
        f"\nTotal partial identity transitions: "
        f"{len(combined_partial):,}"
    )

    # ========================================================
    # COMBINED COMPLETE OUTPUTS
    # ========================================================

    if all_complete:

        combined_complete = pd.concat(
            all_complete,
            ignore_index=True
        )

    else:

        combined_complete = pd.DataFrame()

    combined_complete.to_csv(

        OUTPUT_DIR /
        "v20_29B_combined_complete_replacement.csv",

        index=False

    )

    complete_summary = build_complete_summary(
        combined_complete
    )

    complete_summary.to_csv(

        OUTPUT_DIR /
        "v20_29B_complete_summary.csv",

        index=False

    )

    print(
        f"\nTotal complete-replacement geometric matches: "
        f"{len(combined_complete):,}"
    )

    # ========================================================
    # COMPLETE MATCHING AUDIT
    # ========================================================

    if all_complete_audits:

        combined_audit = pd.concat(

            all_complete_audits,

            ignore_index=True

        )

    else:

        combined_audit = pd.DataFrame()

    combined_audit.to_csv(

        OUTPUT_DIR /
        "v20_29B_combined_audit.csv",

        index=False

    )

    audit_summary = build_complete_audit_summary(
        combined_audit
    )

    audit_summary.to_csv(

        OUTPUT_DIR /
        "v20_29B_audit_summary.csv",

        index=False

    )

    # ========================================================
    # MANIFEST
    # ========================================================

    manifest = {

        "version": "V20.29",

        "description": (
            "Geometric continuity under zone composition replacement"
        ),

        "input_directory": str(INPUT_DIR),

        "thresholds": list(THRESHOLDS.keys()),

        "lags": LAGS,

        "time_block_size": TIME_BLOCK_SIZE,

        "minor_jaccard_threshold": (
            MINOR_JACCARD_THRESHOLD
        ),

        "partial_replacement": {

            "method": (
                "V20.28 shared zone identity transition graph"
            ),

            "matching_basis": "Shared_Zone_Identity",

            "one_to_one": False,

            "geometry_used_for_matching": False,

        },

        "complete_replacement": {

            "method": (
                "One-to-one geometric matching of "
                "identity-unmatched regions"
            ),

            "matching_basis": (
                "Midpoint displacement normalized by current ATR"
            ),

            "matching_thresholds_atr": (
                GEOMETRIC_MATCH_THRESHOLDS_ATR
            ),

            "one_to_one": True,

            "shared_zone_identity_required": False,

            "shared_zone_count_required": 0,

            "unmatched_regions_forced_to_match": False,

        },

        "interpretation": {

            "partial_replacement": (
                "Descriptive geometry of identity-linked "
                "composition changes."
            ),

            "complete_replacement": (
                "Geometric proximity between regions with "
                "no shared zone identity, conditional on "
                "the predefined midpoint-distance matching rule."
            ),

            "continuity_claim": (
                "Geometric proximity does not establish "
                "independent region continuity."
            ),

        },

        "statistical_testing": False,

        "serial_dependence_adjustment": False,

    }

    with open(

        OUTPUT_DIR / "v20_29_manifest.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            manifest,
            file,
            indent=4
        )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n" + "=" * 90)

    print("V20.29 COMPLETE")

    print("=" * 90)

    print("\nPARTIAL REPLACEMENT SUMMARY")

    if not partial_summary.empty:

        print(
            partial_summary.to_string(index=False)
        )

    print("\nCOMPLETE REPLACEMENT SUMMARY")

    if not complete_summary.empty:

        print(
            complete_summary.to_string(index=False)
        )

    print("\nCOMPLETE REPLACEMENT MATCHING AUDIT")

    if not audit_summary.empty:

        print(
            audit_summary.to_string(index=False)
        )

    print("\nOutputs saved to:")

    print(OUTPUT_DIR)


if __name__ == "__main__":

    main()