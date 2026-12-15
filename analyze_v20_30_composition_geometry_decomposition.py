from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V20.30
# COMPOSITION AND GEOMETRY DECOMPOSITION
# ============================================================

BASE_DIR = Path("data/processed/v19")

REGION_DIR = BASE_DIR / "v20_11" / "regions"

ZONE_HISTORY_FILE = Path(
    "data/processed/zone_history.csv"
)

OUTPUT_DIR = (
    BASE_DIR /
    "v20_30_composition_geometry_decomposition"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


THRESHOLDS = {
    15: "validation_regions_015.csv",
    25: "validation_regions_025.csv",
    35: "validation_regions_035.csv",
}

LAGS = [1, 3, 6, 12]

TIME_BLOCK_SIZE = 1440

EPSILON = 1e-10


REGION_REQUIRED_COLUMNS = [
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


ZONE_REQUIRED_COLUMNS = [
    "index",
    "zone_id",
    "zone_type",
    "status",
    "lower",
    "upper",
]


METRICS = [
    "lower",
    "upper",
    "middle",
    "width",
]


# ============================================================
# ID NORMALIZATION
# ============================================================

def normalize_id(value):

    if pd.isna(value):
        return None

    try:
        numeric = float(value)

        if numeric.is_integer():
            return str(int(numeric))

    except (TypeError, ValueError):
        pass

    return str(value).strip()


def parse_zone_ids(value):

    if pd.isna(value):
        return set()

    result = set()

    for item in str(value).split(","):

        normalized = normalize_id(item)

        if normalized is not None:
            result.add(normalized)

    return result


# ============================================================
# REGION LOADING
# ============================================================

def load_regions(path):

    print(f"\nLoading regions: {path}")

    df = pd.read_csv(path)

    missing = (
        set(REGION_REQUIRED_COLUMNS)
        - set(df.columns)
    )

    if missing:
        raise ValueError(
            f"Missing region columns: {sorted(missing)}"
        )

    numeric_columns = [
        "index",
        "lower",
        "upper",
        "middle",
        "width",
        "atr",
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=numeric_columns
    ).copy()

    df["index"] = df["index"].astype(int)

    df["region_id"] = df["region_id"].apply(
        normalize_id
    )

    df["zone_set"] = df["zone_ids"].apply(
        parse_zone_ids
    )

    df["zone_count_parsed"] = (
        df["zone_set"].apply(len)
    )

    if df["zone_count_parsed"].eq(0).any():

        raise ValueError(
            "Empty region composition detected."
        )

    if df["atr"].le(0).any():

        raise ValueError(
            "Non-positive ATR detected."
        )

    if df["upper"].lt(df["lower"]).any():

        raise ValueError(
            "Invalid region boundaries detected."
        )

    if df.duplicated(
        ["index", "region_id"]
    ).any():

        raise ValueError(
            "Duplicate region ID within candle."
        )

    df["time_block"] = (
        df["index"] // TIME_BLOCK_SIZE
    )

    df = df.sort_values(
        ["index", "region_id"]
    ).reset_index(drop=True)

    return df


# ============================================================
# ZONE HISTORY LOADING
# ============================================================

def load_required_zone_geometry(
    regions,
    required_indices
):

    print("\nPreparing zone membership lookup...")

    membership_rows = []

    for row in regions.itertuples():

        for zone_id in row.zone_set:

            membership_rows.append(
                {
                    "index": int(row.index),
                    "zone_id": zone_id,
                }
            )

    membership = pd.DataFrame(
        membership_rows
    ).drop_duplicates()

    membership["index"] = (
        membership["index"].astype(int)
    )

    print(
        f"Unique region-zone membership keys: "
        f"{len(membership):,}"
    )

    print("\nLoading zone history...")

    zones = pd.read_csv(
        ZONE_HISTORY_FILE,
        usecols=ZONE_REQUIRED_COLUMNS,
        low_memory=False
    )

    zones["index"] = pd.to_numeric(
        zones["index"],
        errors="coerce"
    )

    zones["lower"] = pd.to_numeric(
        zones["lower"],
        errors="coerce"
    )

    zones["upper"] = pd.to_numeric(
        zones["upper"],
        errors="coerce"
    )

    zones = zones.dropna(
        subset=[
            "index",
            "lower",
            "upper",
        ]
    ).copy()

    zones["index"] = (
        zones["index"].astype(int)
    )

    zones["zone_id"] = zones["zone_id"].apply(
        normalize_id
    )

    zones = zones[
        zones["index"].isin(required_indices)
    ].copy()

    print(
        f"Zone snapshots in required indices: "
        f"{len(zones):,}"
    )

    duplicates = zones.duplicated(
        ["index", "zone_id"]
    ).sum()

    if duplicates:

        raise ValueError(
            f"Duplicate zone snapshots: {duplicates:,}"
        )

    matched = membership.merge(
        zones,
        on=["index", "zone_id"],
        how="left",
        validate="one_to_one"
    )

    missing = matched["lower"].isna().sum()

    if missing:

        examples = matched.loc[
            matched["lower"].isna(),
            ["index", "zone_id"]
        ].head(10)

        raise ValueError(
            "Missing zone geometry for region members.\n"
            f"Missing keys: {missing:,}\n"
            f"Examples:\n{examples}"
        )

    inactive = matched[
        matched["status"].astype(str).str.lower()
        != "active"
    ]

    if len(inactive):

        raise ValueError(
            f"Inactive region members detected: "
            f"{len(inactive):,}"
        )

    if matched["upper"].lt(
        matched["lower"]
    ).any():

        raise ValueError(
            "Invalid zone geometry detected."
        )

    geometry = {}

    for row in matched.itertuples():

        key = (
            int(row.index),
            str(row.zone_id)
        )

        geometry[key] = {
            "lower": float(row.lower),
            "upper": float(row.upper),
        }

    print(
        f"Validated zone geometry keys: "
        f"{len(geometry):,}"
    )

    print("All region members found and active.")

    return geometry


# ============================================================
# GEOMETRY RECONSTRUCTION
# ============================================================

def calculate_geometry(
    zone_ids,
    index,
    zone_geometry
):

    if not zone_ids:

        raise ValueError(
            "Cannot calculate empty composition geometry."
        )

    lowers = []
    uppers = []

    for zone_id in zone_ids:

        key = (
            int(index),
            str(zone_id)
        )

        if key not in zone_geometry:

            raise KeyError(
                f"Missing zone geometry: {key}"
            )

        zone = zone_geometry[key]

        lowers.append(zone["lower"])
        uppers.append(zone["upper"])

    lower = min(lowers)
    upper = max(uppers)

    return {
        "lower": lower,
        "upper": upper,
        "middle": (lower + upper) / 2.0,
        "width": upper - lower,
    }


def identify_boundary_controllers(
    zone_ids,
    index,
    zone_geometry
):

    geometry = calculate_geometry(
        zone_ids,
        index,
        zone_geometry
    )

    lower = geometry["lower"]
    upper = geometry["upper"]

    lower_controllers = []
    upper_controllers = []

    for zone_id in sorted(zone_ids):

        zone = zone_geometry[
            (int(index), str(zone_id))
        ]

        if abs(zone["lower"] - lower) <= EPSILON:

            lower_controllers.append(zone_id)

        if abs(zone["upper"] - upper) <= EPSILON:

            upper_controllers.append(zone_id)

    return {
        "lower_controllers": lower_controllers,
        "upper_controllers": upper_controllers,
    }


# ============================================================
# COMPOSITION CLASSIFICATION
# ============================================================

def calculate_composition(
    previous,
    current
):

    previous_set = previous["zone_set"]
    current_set = current["zone_set"]

    shared = previous_set & current_set

    removed = previous_set - current_set

    added = current_set - previous_set

    union = previous_set | current_set

    jaccard = (
        len(shared) / len(union)
        if union else 0.0
    )

    if not removed and not added:

        composition_type = "Unchanged"

    elif shared and removed and added:

        composition_type = "Changed_Both"

    elif shared and removed:

        composition_type = "Removed_Only"

    elif shared and added:

        composition_type = "Added_Only"

    elif shared:

        composition_type = "Shared"

    else:

        composition_type = "No_Shared"

    return {
        "shared": shared,
        "removed": removed,
        "added": added,

        "shared_zone_count": len(shared),

        "removed_zone_count": len(removed),

        "added_zone_count": len(added),

        "previous_zone_count": len(previous_set),

        "current_zone_count": len(current_set),

        "jaccard": jaccard,

        "composition_type": composition_type,
    }


# ============================================================
# SEQUENTIAL GEOMETRY DECOMPOSITION
# ============================================================

def decompose_transition(
    previous,
    current,
    composition,
    zone_geometry
):

    previous_index = int(previous["index"])
    current_index = int(current["index"])

    shared = composition["shared"]
    removed = composition["removed"]
    added = composition["added"]

    previous_set = previous["zone_set"]
    current_set = current["zone_set"]

    # --------------------------------------------------------
    # STATE A:
    # ALL PREVIOUS MEMBERS AT PREVIOUS GEOMETRY
    # --------------------------------------------------------

    state_a = calculate_geometry(
        previous_set,
        previous_index,
        zone_geometry
    )

    # --------------------------------------------------------
    # STATE B:
    # SHARED MEMBERS ONLY AT PREVIOUS GEOMETRY
    # EXITING ZONES HAVE BEEN REMOVED
    # --------------------------------------------------------

    state_b = calculate_geometry(
        shared,
        previous_index,
        zone_geometry
    )

    # --------------------------------------------------------
    # STATE C:
    # SHARED MEMBERS ONLY AT CURRENT GEOMETRY
    # SHARED ZONES HAVE MOVED
    # --------------------------------------------------------

    state_c = calculate_geometry(
        shared,
        current_index,
        zone_geometry
    )

    # --------------------------------------------------------
    # STATE D:
    # ALL CURRENT MEMBERS AT CURRENT GEOMETRY
    # ENTERING ZONES HAVE BEEN ADDED
    # --------------------------------------------------------

    state_d = calculate_geometry(
        current_set,
        current_index,
        zone_geometry
    )

    result = {}

    for metric in METRICS:

        exit_effect = (
            state_b[metric] - state_a[metric]
        )

        movement_effect = (
            state_c[metric] - state_b[metric]
        )

        entry_effect = (
            state_d[metric] - state_c[metric]
        )

        total_change = (
            state_d[metric] - state_a[metric]
        )

        reconstructed_change = (
            exit_effect
            + movement_effect
            + entry_effect
        )

        residual = (
            reconstructed_change - total_change
        )

        result[f"{metric}_previous"] = state_a[metric]

        result[f"{metric}_after_exit"] = state_b[metric]

        result[f"{metric}_after_movement"] = state_c[metric]

        result[f"{metric}_current"] = state_d[metric]

        result[f"{metric}_exit_effect"] = exit_effect

        result[f"{metric}_shared_movement_effect"] = (
            movement_effect
        )

        result[f"{metric}_entry_effect"] = entry_effect

        result[f"{metric}_total_change"] = total_change

        result[f"{metric}_reconstructed_change"] = (
            reconstructed_change
        )

        result[f"{metric}_accounting_residual"] = residual

    # --------------------------------------------------------
    # BOUNDARY CONTROLLER ATTRIBUTION
    # --------------------------------------------------------

    previous_controllers = (
        identify_boundary_controllers(
            previous_set,
            previous_index,
            zone_geometry
        )
    )

    current_controllers = (
        identify_boundary_controllers(
            current_set,
            current_index,
            zone_geometry
        )
    )

    removed_lower_controllers = (
        set(previous_controllers["lower_controllers"])
        & removed
    )

    removed_upper_controllers = (
        set(previous_controllers["upper_controllers"])
        & removed
    )

    added_lower_controllers = (
        set(current_controllers["lower_controllers"])
        & added
    )

    added_upper_controllers = (
        set(current_controllers["upper_controllers"])
        & added
    )

    result.update({

        "removed_previous_lower_controllers": (
            len(removed_lower_controllers)
        ),

        "removed_previous_upper_controllers": (
            len(removed_upper_controllers)
        ),

        "added_current_lower_controllers": (
            len(added_lower_controllers)
        ),

        "added_current_upper_controllers": (
            len(added_upper_controllers)
        ),

        "previous_lower_controller_count": (
            len(previous_controllers["lower_controllers"])
        ),

        "previous_upper_controller_count": (
            len(previous_controllers["upper_controllers"])
        ),

        "current_lower_controller_count": (
            len(current_controllers["lower_controllers"])
        ),

        "current_upper_controller_count": (
            len(current_controllers["upper_controllers"])
        ),

    })

    # --------------------------------------------------------
    # SHARED ZONE MOVEMENT
    # --------------------------------------------------------

    shared_lower_movements = []
    shared_upper_movements = []

    for zone_id in shared:

        previous_zone = zone_geometry[
            (previous_index, zone_id)
        ]

        current_zone = zone_geometry[
            (current_index, zone_id)
        ]

        shared_lower_movements.append(
            current_zone["lower"]
            - previous_zone["lower"]
        )

        shared_upper_movements.append(
            current_zone["upper"]
            - previous_zone["upper"]
        )

    result.update({

        "shared_zone_mean_lower_movement": (
            float(np.mean(shared_lower_movements))
            if shared_lower_movements else np.nan
        ),

        "shared_zone_mean_upper_movement": (
            float(np.mean(shared_upper_movements))
            if shared_upper_movements else np.nan
        ),

        "shared_zone_max_absolute_lower_movement": (
            float(np.max(np.abs(shared_lower_movements)))
            if shared_lower_movements else np.nan
        ),

        "shared_zone_max_absolute_upper_movement": (
            float(np.max(np.abs(shared_upper_movements)))
            if shared_upper_movements else np.nan
        ),

    })

    # --------------------------------------------------------
    # COMPOSITION / GEOMETRY FLAGS
    # --------------------------------------------------------

    geometry_unchanged = all(
        abs(result[f"{metric}_total_change"]) <= EPSILON
        for metric in METRICS
    )

    composition_changed = (
        len(removed) > 0 or len(added) > 0
    )

    result.update({

        "composition_changed": composition_changed,

        "geometry_unchanged": geometry_unchanged,

        "composition_changed_without_geometry_change": (
            composition_changed and geometry_unchanged
        ),

        "geometry_changed_under_unchanged_composition": (
            not composition_changed and not geometry_unchanged
        ),

    })

    return result


# ============================================================
# TRANSITION ANALYSIS
# ============================================================

def analyze_lag(
    df,
    threshold,
    lag,
    zone_geometry
):

    transition_rows = []

    indices = set(
        df["index"].unique()
    )

    valid_indices = sorted(
        index
        for index in indices
        if (
            index - lag in indices
            and (
                index // TIME_BLOCK_SIZE
                == (index - lag) // TIME_BLOCK_SIZE
            )
        )
    )

    grouped = {
        index: group.to_dict("records")
        for index, group in df.groupby("index")
    }

    for current_index in valid_indices:

        previous_index = current_index - lag

        previous_regions = grouped[previous_index]

        current_regions = grouped[current_index]

        candidates = []

        previous_degrees = {
            str(row["region_id"]): 0
            for row in previous_regions
        }

        current_degrees = {
            str(row["region_id"]): 0
            for row in current_regions
        }

        # ----------------------------------------------------
        # SHARED-IDENTITY TRANSITION PAIRS
        # ----------------------------------------------------

        for previous in previous_regions:

            for current in current_regions:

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
        # GRAPH RELATIONSHIP CLASSIFICATION
        # ----------------------------------------------------

        for previous, current, composition in candidates:

            previous_id = str(
                previous["region_id"]
            )

            current_id = str(
                current["region_id"]
            )

            previous_degree = (
                previous_degrees[previous_id]
            )

            current_degree = (
                current_degrees[current_id]
            )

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

            decomposition = decompose_transition(
                previous,
                current,
                composition,
                zone_geometry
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

                "shared_zone_ids": ",".join(
                    sorted(composition["shared"])
                ),

                "removed_zone_ids": ",".join(
                    sorted(composition["removed"])
                ),

                "added_zone_ids": ",".join(
                    sorted(composition["added"])
                ),

                "composition_type": (
                    composition["composition_type"]
                ),

                "shared_zone_count": (
                    composition["shared_zone_count"]
                ),

                "removed_zone_count": (
                    composition["removed_zone_count"]
                ),

                "added_zone_count": (
                    composition["added_zone_count"]
                ),

                "previous_zone_count": (
                    composition["previous_zone_count"]
                ),

                "current_zone_count": (
                    composition["current_zone_count"]
                ),

                "zone_jaccard": composition["jaccard"],

                "previous_atr": previous["atr"],

                "current_atr": current["atr"],

                **decomposition,

            }

            transition_rows.append(row)

    return pd.DataFrame(transition_rows)


# ============================================================
# ACCOUNTING AUDIT
# ============================================================

def build_accounting_audit(transitions):

    rows = []

    for metric in METRICS:

        residual_column = (
            f"{metric}_accounting_residual"
        )

        residuals = transitions[
            residual_column
        ].abs()

        rows.append({

            "metric": metric,

            "transition_count": len(transitions),

            "maximum_absolute_residual": (
                residuals.max()
                if len(residuals) else 0.0
            ),

            "mean_absolute_residual": (
                residuals.mean()
                if len(residuals) else 0.0
            ),

            "residuals_within_tolerance": (
                bool((residuals <= EPSILON).all())
            ),

        })

    return pd.DataFrame(rows)


# ============================================================
# SUMMARY
# ============================================================

def build_summary(transitions):

    if transitions.empty:
        return pd.DataFrame()

    grouping = [
        "threshold",
        "lag_candles",
        "relationship_type",
        "composition_type",
    ]

    numeric_columns = [

        "shared_zone_count",
        "removed_zone_count",
        "added_zone_count",

        "lower_exit_effect",
        "lower_shared_movement_effect",
        "lower_entry_effect",
        "lower_total_change",

        "upper_exit_effect",
        "upper_shared_movement_effect",
        "upper_entry_effect",
        "upper_total_change",

        "middle_exit_effect",
        "middle_shared_movement_effect",
        "middle_entry_effect",
        "middle_total_change",

        "width_exit_effect",
        "width_shared_movement_effect",
        "width_entry_effect",
        "width_total_change",

        "shared_zone_mean_lower_movement",
        "shared_zone_mean_upper_movement",

    ]

    summary = (
        transitions
        .groupby(
            grouping,
            dropna=False
        )[numeric_columns]
        .agg(
            [
                "count",
                "mean",
                "median",
                "std",
            ]
        )
    )

    summary.columns = [
        f"{column}_{stat}"
        for column, stat in summary.columns
    ]

    summary = summary.reset_index()

    return summary


def build_flag_summary(transitions):

    rows = []

    grouping = [
        "threshold",
        "lag_candles",
    ]

    for keys, group in transitions.groupby(grouping):

        threshold, lag = keys

        rows.append({

            "threshold": threshold,

            "lag_candles": lag,

            "transition_count": len(group),

            "composition_changed_count": int(
                group["composition_changed"].sum()
            ),

            "geometry_unchanged_count": int(
                group["geometry_unchanged"].sum()
            ),

            "composition_changed_without_geometry_change": int(
                group[
                    "composition_changed_without_geometry_change"
                ].sum()
            ),

            "geometry_changed_under_unchanged_composition": int(
                group[
                    "geometry_changed_under_unchanged_composition"
                ].sum()
            ),

        })

    return pd.DataFrame(rows)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 90)
    print("ATLAS V20.30 - COMPOSITION AND GEOMETRY DECOMPOSITION")
    print("=" * 90)

    all_transitions = []
    all_audits = []

    for threshold, filename in THRESHOLDS.items():

        print("\n" + "-" * 90)
        print(f"THRESHOLD: {threshold:03d}")
        print("-" * 90)

        region_path = REGION_DIR / filename

        regions = load_regions(region_path)

        print(
            f"Region observations: {len(regions):,}"
        )

        print(
            f"Unique candles: {regions['index'].nunique():,}"
        )

        print(
            f"Time blocks: {regions['time_block'].nunique():,}"
        )

        # ----------------------------------------------------
        # REQUIRED CANDLE INDICES
        # ----------------------------------------------------

        available_indices = set(
            regions["index"].unique()
        )

        required_indices = set(
            available_indices
        )

        for lag in LAGS:

            for index in available_indices:

                previous_index = index - lag

                if (
                    previous_index in available_indices
                    and (
                        index // TIME_BLOCK_SIZE
                        == previous_index // TIME_BLOCK_SIZE
                    )
                ):

                    required_indices.add(
                        previous_index
                    )

        zone_geometry = load_required_zone_geometry(
            regions,
            required_indices
        )

        # ----------------------------------------------------
        # RECONSTRUCTION VALIDATION
        # ----------------------------------------------------

        print("\nValidating original region geometry...")

        reconstruction_errors = []

        for row in regions.to_dict("records"):

            reconstructed = calculate_geometry(
                row["zone_set"],
                row["index"],
                zone_geometry
            )

            errors = {

                "lower": abs(
                    reconstructed["lower"] - row["lower"]
                ),

                "upper": abs(
                    reconstructed["upper"] - row["upper"]
                ),

                "middle": abs(
                    reconstructed["middle"] - row["middle"]
                ),

                "width": abs(
                    reconstructed["width"] - row["width"]
                ),

            }

            reconstruction_errors.append(errors)

        reconstruction = pd.DataFrame(
            reconstruction_errors
        )

        for metric in METRICS:

            maximum_error = reconstruction[
                metric
            ].max()

            print(
                f"{metric.capitalize()} maximum error: "
                f"{maximum_error:.12f}"
            )

            if maximum_error > EPSILON:

                raise ValueError(
                    f"Region reconstruction failed: {metric}"
                )

        print("Region reconstruction successful.")

        # ----------------------------------------------------
        # LAG ANALYSIS
        # ----------------------------------------------------

        for lag in LAGS:

            print(
                f"\nAnalyzing lag {lag}..."
            )

            transitions = analyze_lag(
                regions,
                threshold,
                lag,
                zone_geometry
            )

            print(
                f"Shared-identity transition pairs: "
                f"{len(transitions):,}"
            )

            if transitions.empty:
                continue

            transitions["threshold"] = threshold

            audit = build_accounting_audit(
                transitions
            )

            audit.insert(
                0,
                "lag_candles",
                lag
            )

            audit.insert(
                0,
                "threshold",
                threshold
            )

            print("\nAccounting audit:")

            print(
                audit.to_string(index=False)
            )

            if not audit[
                "residuals_within_tolerance"
            ].all():

                raise ValueError(
                    "Composition decomposition accounting audit failed."
                )

            all_transitions.append(
                transitions
            )

            all_audits.append(
                audit
            )

    # ========================================================
    # COMBINE RESULTS
    # ========================================================

    if not all_transitions:

        raise ValueError(
            "No shared-identity transitions were generated."
        )

    combined = pd.concat(
        all_transitions,
        ignore_index=True
    )

    combined_audit = pd.concat(
        all_audits,
        ignore_index=True
    )

    # ========================================================
    # OUTPUT FILES
    # ========================================================

    transition_path = (
        OUTPUT_DIR /
        "v20_30_composition_geometry_transitions.csv"
    )

    combined.to_csv(
        transition_path,
        index=False
    )

    summary = build_summary(
        combined
    )

    summary.to_csv(
        OUTPUT_DIR /
        "v20_30_composition_geometry_summary.csv",
        index=False
    )

    flag_summary = build_flag_summary(
        combined
    )

    flag_summary.to_csv(
        OUTPUT_DIR /
        "v20_30_composition_geometry_flags.csv",
        index=False
    )

    combined_audit.to_csv(
        OUTPUT_DIR /
        "v20_30_accounting_audit.csv",
        index=False
    )

    # ========================================================
    # MANIFEST
    # ========================================================

    manifest = {

        "version": "V20.30",

        "description": (
            "Sequential composition and geometry decomposition "
            "of regions under shared zone identity transitions."
        ),

        "region_source": str(REGION_DIR),

        "zone_history_source": str(
            ZONE_HISTORY_FILE
        ),

        "thresholds": list(THRESHOLDS.keys()),

        "lags": LAGS,

        "time_block_size": TIME_BLOCK_SIZE,

        "time_block_definition": (
            "global index // 1440"
        ),

        "transition_basis": (
            "All previous/current region pairs with at least "
            "one shared constituent zone ID."
        ),

        "relationship_classification": (
            "One_To_One, Split, Merge, Split_Merge"
        ),

        "decomposition_order": [

            "Remove exiting zones",

            "Move shared zones to current geometry",

            "Add entering zones",

        ],

        "decomposition_components": {

            "exit_effect": (
                "Geometry after removing exiting zones "
                "minus previous geometry."
            ),

            "shared_movement_effect": (
                "Geometry after moving shared zones "
                "minus geometry after removing exiting zones."
            ),

            "entry_effect": (
                "Current geometry minus geometry after "
                "moving shared zones."
            ),

        },

        "metrics": METRICS,

        "accounting_identity": (
            "Exit effect + shared movement effect + entry effect "
            "= total observed geometry change."
        ),

        "accounting_tolerance": EPSILON,

        "causal_interpretation": False,

        "path_dependence_warning": (
            "Sequential decomposition is order-dependent because "
            "region geometry is defined by minimum lower boundary "
            "and maximum upper boundary."
        ),

        "complete_replacement_identification": False,

        "complete_replacement_note": (
            "Transitions without shared zone IDs are excluded. "
            "They were examined separately in V20.29."
        ),

        "statistical_testing": False,

        "outputs": [

            str(transition_path),

            str(
                OUTPUT_DIR /
                "v20_30_composition_geometry_summary.csv"
            ),

            str(
                OUTPUT_DIR /
                "v20_30_composition_geometry_flags.csv"
            ),

            str(
                OUTPUT_DIR /
                "v20_30_accounting_audit.csv"
            ),

        ],

    }

    with open(
        OUTPUT_DIR / "v20_30_manifest.json",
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
    print("V20.30 COMPLETE")
    print("=" * 90)

    print(
        f"\nTotal transition pairs: "
        f"{len(combined):,}"
    )

    print(
        f"Thresholds: {len(THRESHOLDS)}"
    )

    print(
        f"Lags: {LAGS}"
    )

    print("\nComposition types:")

    print(
        combined["composition_type"]
        .value_counts()
        .to_string()
    )

    print("\nRelationship types:")

    print(
        combined["relationship_type"]
        .value_counts()
        .to_string()
    )

    print("\nAccounting audit:")

    print(
        combined_audit.to_string(index=False)
    )

    print(
        f"\nOutputs saved to:\n{OUTPUT_DIR}"
    )


if __name__ == "__main__":

    main()