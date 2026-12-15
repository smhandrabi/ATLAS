from pathlib import Path
import json
import numpy as np
import pandas as pd


# ============================================================
# ATLAS V20.28
# REGION GEOMETRY UNDER COMPOSITION CHANGES
# ============================================================

BASE_DIR = Path("data/processed/v19")

INPUT_DIR = BASE_DIR / "v20_11" / "regions"

OUTPUT_DIR = (
    BASE_DIR /
    "v20_28_region_geometry_composition_transitions"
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

EPSILON = 1e-12


# ============================================================
# DATA LOADING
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
        raise ValueError("Non-positive ATR detected.")

    if (df["upper"] < df["lower"]).any():
        raise ValueError("Invalid region boundaries detected.")

    if df["zone_count_parsed"].eq(0).any():
        raise ValueError("Region with empty zone composition detected.")

    if df.duplicated(["index", "region_id"]).any():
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

    prev_lower = previous["lower"]
    prev_upper = previous["upper"]

    curr_lower = current["lower"]
    curr_upper = current["upper"]

    prev_middle = previous["middle"]
    curr_middle = current["middle"]

    prev_width = previous["width"]
    curr_width = current["width"]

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

    reference_atr = current["atr"]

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

        "lower_displacement_atr": (
            abs(lower_change) / reference_atr
        ),

        "upper_displacement_atr": (
            abs(upper_change) / reference_atr
        ),

        "width_change": width_change,

        "width_change_atr": (
            width_change / reference_atr
        ),

        "absolute_width_change_atr": (
            abs(width_change) / reference_atr
        ),

        "previous_width_atr": (
            prev_width / previous["atr"]
        ),

        "current_width_atr": (
            curr_width / current["atr"]
        ),

        "interval_iou": iou,

        "interval_intersection": intersection,

        "interval_union": union,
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
    }


# ============================================================
# TRANSITION ANALYSIS
# ============================================================

def analyze_lag(df, threshold, lag):

    transition_rows = []

    audit_rows = []

    indices = set(df["index"].unique())

    valid_indices = sorted(
        index
        for index in indices
        if index - lag in indices
        and (
            index // TIME_BLOCK_SIZE
            == (index - lag) // TIME_BLOCK_SIZE
        )
    )

    grouped = {
        index: group
        for index, group in df.groupby("index")
    }

    for current_index in valid_indices:

        previous_index = current_index - lag

        previous_regions = grouped[previous_index]

        current_regions = grouped[current_index]

        previous_records = (
            previous_regions.to_dict("records")
        )

        current_records = (
            current_regions.to_dict("records")
        )

        previous_degrees = {
            str(row["region_id"]): 0
            for row in previous_records
        }

        current_degrees = {
            str(row["region_id"]): 0
            for row in current_records
        }

        candidates = []

        # ----------------------------------------------------
        # IDENTIFY TRANSITIONS BY SHARED ZONE IDENTITY
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # CLASSIFY GRAPH RELATIONSHIPS
        # ----------------------------------------------------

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

                **composition,

                **geometry,
            }

            transition_rows.append(row)

        # ----------------------------------------------------
        # UNMATCHED REGIONS
        # ----------------------------------------------------

        matched_previous = {
            str(previous["region_id"])
            for previous, _, _ in candidates
        }

        matched_current = {
            str(current["region_id"])
            for _, current, _ in candidates
        }

        unmatched_previous = [
            str(row["region_id"])
            for row in previous_records
            if str(row["region_id"]) not in matched_previous
        ]

        unmatched_current = [
            str(row["region_id"])
            for row in current_records
            if str(row["region_id"]) not in matched_current
        ]

        audit_rows.append({

            "threshold": threshold,

            "lag_candles": lag,

            "previous_index": previous_index,

            "current_index": current_index,

            "previous_region_count": len(previous_records),

            "current_region_count": len(current_records),

            "shared_identity_transition_count": len(candidates),

            "unmatched_previous_count": len(unmatched_previous),

            "unmatched_current_count": len(unmatched_current),

            "unmatched_previous_region_ids": ",".join(
                unmatched_previous
            ),

            "unmatched_current_region_ids": ",".join(
                unmatched_current
            ),

        })

    transitions = pd.DataFrame(transition_rows)

    audit = pd.DataFrame(audit_rows)

    return transitions, audit


# ============================================================
# SUMMARY GENERATION
# ============================================================

def build_summary(transitions):

    if transitions.empty:
        return pd.DataFrame()

    grouping = [
        "threshold",
        "lag_candles",
        "relationship_type",
        "composition_category",
    ]

    summary = (
        transitions
        .groupby(grouping, dropna=False)
        .agg(

            transition_count=(
                "current_region_id",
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

        )
        .reset_index()
    )

    return summary


def build_audit_summary(audit):

    if audit.empty:
        return pd.DataFrame()

    summary = (
        audit
        .groupby(
            ["threshold", "lag_candles"]
        )
        .agg(

            candle_pairs=(
                "current_index",
                "size"
            ),

            previous_region_count=(
                "previous_region_count",
                "sum"
            ),

            current_region_count=(
                "current_region_count",
                "sum"
            ),

            shared_identity_transitions=(
                "shared_identity_transition_count",
                "sum"
            ),

            unmatched_previous=(
                "unmatched_previous_count",
                "sum"
            ),

            unmatched_current=(
                "unmatched_current_count",
                "sum"
            ),

        )
        .reset_index()
    )

    summary["previous_unmatched_pct"] = (
        100 * summary["unmatched_previous"]
        / summary["previous_region_count"].replace(0, np.nan)
    )

    summary["current_unmatched_pct"] = (
        100 * summary["unmatched_current"]
        / summary["current_region_count"].replace(0, np.nan)
    )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 90)

    print(
        "ATLAS V20.28 - REGION GEOMETRY UNDER COMPOSITION CHANGES"
    )

    print("=" * 90)

    print("\nMethodology:")

    print("- Zone identity determines transition relationships.")

    print("- Geometry is measured only after relationships are identified.")

    print("- Splits and merges are represented as graph relationships.")

    print("- Unmatched regions are not automatically called replacements.")

    print("- Comparisons remain inside 1,440-candle time blocks.")

    print("- No statistical significance testing is performed.")

    print("\nOutput directory:")

    print(OUTPUT_DIR)

    all_transitions = []

    all_audits = []

    for threshold, filename in THRESHOLDS.items():

        print("\n" + "-" * 80)

        print(f"THRESHOLD: {threshold}")

        print("-" * 80)

        input_path = INPUT_DIR / filename

        df = load_regions(input_path)

        print(
            f"Region observations: {len(df):,}"
        )

        print(
            f"Unique validation candles: {df['index'].nunique():,}"
        )

        print(
            f"Unique region IDs: {df['region_id'].nunique():,}"
        )

        print(
            f"Time blocks: {df['time_block'].nunique():,}"
        )

        for lag in LAGS:

            print(f"\nAnalyzing lag {lag}...")

            transitions, audit = analyze_lag(
                df,
                threshold,
                lag
            )

            print(
                f"  Identity transitions: {len(transitions):,}"
            )

            print(
                f"  Candle-pair audits: {len(audit):,}"
            )

            transition_path = (
                OUTPUT_DIR /
                f"v20_28_transitions_{threshold:03d}_lag_{lag}.csv"
            )

            audit_path = (
                OUTPUT_DIR /
                f"v20_28_audit_{threshold:03d}_lag_{lag}.csv"
            )

            transitions.to_csv(
                transition_path,
                index=False
            )

            audit.to_csv(
                audit_path,
                index=False
            )

            if not transitions.empty:

                all_transitions.append(transitions)

            if not audit.empty:

                all_audits.append(audit)

    # --------------------------------------------------------
    # COMBINED OUTPUTS
    # --------------------------------------------------------

    print("\n" + "=" * 90)

    print("BUILDING COMBINED OUTPUTS")

    print("=" * 90)

    if all_transitions:

        combined = pd.concat(
            all_transitions,
            ignore_index=True
        )

        combined.to_csv(
            OUTPUT_DIR / "v20_28_combined_transitions.csv",
            index=False
        )

        summary = build_summary(combined)

        summary.to_csv(
            OUTPUT_DIR / "v20_28_summary.csv",
            index=False
        )

        print(
            f"Total transitions: {len(combined):,}"
        )

        print("\nComposition and geometry summary:")

        print(
            summary.to_string(index=False)
        )

    else:

        combined = pd.DataFrame()

        summary = pd.DataFrame()

        print("No identity transitions found.")

    if all_audits:

        combined_audit = pd.concat(
            all_audits,
            ignore_index=True
        )

        combined_audit.to_csv(
            OUTPUT_DIR / "v20_28_combined_audit.csv",
            index=False
        )

        audit_summary = build_audit_summary(
            combined_audit
        )

        audit_summary.to_csv(
            OUTPUT_DIR / "v20_28_audit_summary.csv",
            index=False
        )

        print("\nUnmatched-region audit:")

        print(
            audit_summary.to_string(index=False)
        )

    manifest = {

        "version": "V20.28",

        "description": (
            "Region geometry under zone composition changes"
        ),

        "thresholds": list(THRESHOLDS.keys()),

        "lags": LAGS,

        "time_block_size": TIME_BLOCK_SIZE,

        "minor_jaccard_threshold": MINOR_JACCARD_THRESHOLD,

        "transition_basis": "Shared zone identity",

        "geometry_used_for_matching": False,

        "statistical_testing": False,

        "complete_replacement_identification": False,

        "unmatched_regions_interpretation": (
            "Unmatched appearance or disappearance; "
            "not automatically a replacement"
        ),

    }

    with open(
        OUTPUT_DIR / "v20_28_manifest.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4
        )

    print("\n" + "=" * 90)

    print("V20.28 COMPLETE")

    print("=" * 90)

    print(f"\nOutputs saved to:\n{OUTPUT_DIR}")


if __name__ == "__main__":

    main()