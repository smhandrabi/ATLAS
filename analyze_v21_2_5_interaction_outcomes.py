
from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V21.2.5
# CORRECTED INTERACTION OUTCOME ANALYSIS
# ============================================================

BASE_DIR = Path("data/processed/v21/v21_2")

INPUT_DIR = BASE_DIR / "forward_outcomes"

OUTPUT_DIR = BASE_DIR / "analysis"
AUDIT_DIR = BASE_DIR / "audits"
MANIFEST_DIR = BASE_DIR / "manifests"

THRESHOLDS = ["015", "025", "035"]

HORIZONS = [3, 6, 12, 24]

TIME_BLOCK_SIZE = 1440

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# EVENT DEFINITIONS
# ============================================================

APPROACH_EVENTS = [
    {
        "event_type": "APPROACH_025",
        "below": "approach_025_from_below",
        "above": "approach_025_from_above",
    },
    {
        "event_type": "APPROACH_050",
        "below": "approach_050_from_below",
        "above": "approach_050_from_above",
    },
    {
        "event_type": "APPROACH_100",
        "below": "approach_100_from_below",
        "above": "approach_100_from_above",
    },
]


DIRECTIONAL_EVENTS = [
    {
        "event_type": "ENTRY",
        "below": "entry_from_below",
        "above": "entry_from_above",
    },
    {
        "event_type": "REJECTION",
        "below": "rejection_from_below",
        "above": "rejection_from_above",
    },
    {
        "event_type": "FAR_BOUNDARY_REACHED",
        "below": "reaches_far_boundary_from_below",
        "above": "reaches_far_boundary_from_above",
    },
    {
        "event_type": "FULL_REGION_SPAN",
        "below": "spans_entire_region_from_below",
        "above": "spans_entire_region_from_above",
    },
    {
        "event_type": "CLOSE_THROUGH",
        "below": "close_through_from_below",
        "above": "close_through_from_above",
    },
]


# ============================================================
# REQUIRED COLUMNS
# ============================================================

REQUIRED_COLUMNS = [
    "target_index",
    "interaction_time",
    "region_id",
    "proximity_threshold_atr",
    "composition",
    "zone_count",
    "width_atr",
    "atr",
    "interaction_close",
    "interaction_segment_id",

    "horizon_candles",
    "outcome_valid",
    "forward_return_atr",
    "forward_direction",

    "long_mfe_atr",
    "long_mae_atr",
    "short_mfe_atr",
    "short_mae_atr",

    "touch",
    "previous_close_below",
    "previous_close_above",
    "previous_close_inside",
]

for definition in APPROACH_EVENTS + DIRECTIONAL_EVENTS:
    REQUIRED_COLUMNS.extend([
        definition["below"],
        definition["above"],
    ])


# ============================================================
# BOOLEAN CONVERSION
# ============================================================

def parse_boolean(series):

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )


# ============================================================
# EVENT ROW CONSTRUCTION
# ============================================================

def append_event(
    frames,
    df,
    mask,
    event_type,
    event_side,
):

    mask = mask.fillna(False)

    if not mask.any():
        return

    subset = df.loc[mask].copy()

    subset["event_type"] = event_type
    subset["event_side"] = event_side

    frames.append(subset)


def add_event_rows(df, threshold):

    frames = []

    # --------------------------------------------------------
    # APPROACH
    # --------------------------------------------------------

    for definition in APPROACH_EVENTS:

        append_event(
            frames,
            df,
            df[definition["below"]],
            definition["event_type"],
            "FROM_BELOW",
        )

        append_event(
            frames,
            df,
            df[definition["above"]],
            definition["event_type"],
            "FROM_ABOVE",
        )

    # --------------------------------------------------------
    # TOUCH
    # --------------------------------------------------------

    touch_mask = df["touch"]

    append_event(
        frames,
        df,
        touch_mask & df["previous_close_below"],
        "TOUCH",
        "FROM_BELOW",
    )

    append_event(
        frames,
        df,
        touch_mask & df["previous_close_above"],
        "TOUCH",
        "FROM_ABOVE",
    )

    append_event(
        frames,
        df,
        touch_mask & df["previous_close_inside"],
        "TOUCH",
        "FROM_INSIDE",
    )

    # --------------------------------------------------------
    # DIRECTIONAL EVENTS
    # --------------------------------------------------------

    for definition in DIRECTIONAL_EVENTS:

        append_event(
            frames,
            df,
            df[definition["below"]],
            definition["event_type"],
            "FROM_BELOW",
        )

        append_event(
            frames,
            df,
            df[definition["above"]],
            definition["event_type"],
            "FROM_ABOVE",
        )

    if not frames:
        return pd.DataFrame()

    result = pd.concat(
        frames,
        ignore_index=True,
    )

    result["threshold"] = threshold

    return result


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(group):

    valid = group.loc[
        group["outcome_valid"]
    ].copy()

    if valid.empty:

        return {
            "valid_observations": 0,
            "mean_forward_return_atr": np.nan,
            "median_forward_return_atr": np.nan,
            "std_forward_return_atr": np.nan,
            "q25_forward_return_atr": np.nan,
            "q75_forward_return_atr": np.nan,
            "positive_return_rate": np.nan,
            "negative_return_rate": np.nan,
            "flat_return_rate": np.nan,
            "mean_long_mfe_atr": np.nan,
            "mean_long_mae_atr": np.nan,
            "mean_short_mfe_atr": np.nan,
            "mean_short_mae_atr": np.nan,
        }

    returns = valid["forward_return_atr"]

    return {
        "valid_observations": len(valid),

        "mean_forward_return_atr": returns.mean(),

        "median_forward_return_atr": returns.median(),

        "std_forward_return_atr": returns.std(),

        "q25_forward_return_atr": returns.quantile(0.25),

        "q75_forward_return_atr": returns.quantile(0.75),

        "positive_return_rate": (
            returns > 0
        ).mean(),

        "negative_return_rate": (
            returns < 0
        ).mean(),

        "flat_return_rate": (
            returns == 0
        ).mean(),

        "mean_long_mfe_atr": (
            valid["long_mfe_atr"].mean()
        ),

        "mean_long_mae_atr": (
            valid["long_mae_atr"].mean()
        ),

        "mean_short_mfe_atr": (
            valid["short_mfe_atr"].mean()
        ),

        "mean_short_mae_atr": (
            valid["short_mae_atr"].mean()
        ),
    }


# ============================================================
# CANDLE-LEVEL DEDUPLICATION
# ============================================================

def build_candle_level_events(event_df):

    keys = [
        "threshold",
        "target_index",
        "event_type",
        "event_side",
        "horizon_candles",
    ]

    ordered = event_df.sort_values(
        [
            "target_index",
            "region_id",
        ]
    )

    return ordered.drop_duplicates(
        subset=keys,
        keep="first",
    ).copy()


# ============================================================
# SUMMARY GENERATION
# ============================================================

def summarize_events(df, observation_level):

    records = []

    grouping_columns = [
        "threshold",
        "event_type",
        "event_side",
        "horizon_candles",
    ]

    for keys, group in df.groupby(
        grouping_columns,
        dropna=False,
        sort=True,
    ):

        threshold, event_type, event_side, horizon = keys

        record = {
            "threshold": threshold,

            "event_type": event_type,

            "event_side": event_side,

            "horizon_candles": int(horizon),

            "horizon_minutes": int(horizon) * 5,

            "observation_level": observation_level,

            "total_observations": len(group),

            "valid_observations": int(
                group["outcome_valid"].sum()
            ),

            "invalid_observations": int(
                (~group["outcome_valid"]).sum()
            ),

            "unique_interaction_candles": (
                group["target_index"].nunique()
            ),

            "unique_time_blocks": (
                group["time_block"].nunique()
            ),
        }

        record.update(
            calculate_metrics(group)
        )

        records.append(record)

    return pd.DataFrame(records)


# ============================================================
# EVENT COUNT AUDIT
# ============================================================

def build_event_counts(region_events):

    result = (
        region_events.groupby(
            [
                "threshold",
                "event_type",
                "event_side",
            ],
            dropna=False,
        )
        .agg(
            region_observations=(
                "target_index",
                "size",
            ),

            unique_interaction_candles=(
                "target_index",
                "nunique",
            ),

            unique_regions=(
                "region_id",
                "nunique",
            ),

            unique_time_blocks=(
                "time_block",
                "nunique",
            ),
        )
        .reset_index()
    )

    result["region_observations_per_candle"] = (
        result["region_observations"]
        / result["unique_interaction_candles"]
    )

    return result


# ============================================================
# UNIQUE TOUCH INTERACTION EXTRACTION
# ============================================================

def build_unique_touch_interactions(df):

    """
    Build one row per underlying touch interaction.

    Unique interaction key:

        target_index
        region_id

    The four forward-outcome horizons are not separate
    interactions. They are repeated outcome measurements
    for the same underlying region/candle event.
    """

    touch_rows = df.loc[
        df["touch"]
    ].copy()

    if touch_rows.empty:
        return touch_rows

    interaction_keys = [
        "target_index",
        "region_id",
    ]

    # --------------------------------------------------------
    # VERIFY TOUCH CLASSIFICATION IS STABLE ACROSS HORIZONS
    # --------------------------------------------------------

    classification_columns = [
        "previous_close_below",
        "previous_close_above",
        "previous_close_inside",
    ]

    classification_counts = (
        touch_rows.groupby(
            interaction_keys,
            dropna=False,
        )[classification_columns]
        .nunique(dropna=False)
    )

    inconsistent_classification = (
        classification_counts > 1
    ).any(axis=1)

    if inconsistent_classification.any():

        raise ValueError(
            "Touch side classification changes across "
            "horizons for one or more unique interactions."
        )

    # --------------------------------------------------------
    # VERIFY EXPECTED HORIZON COVERAGE
    # --------------------------------------------------------

    horizon_counts = (
        touch_rows.groupby(
            interaction_keys,
            dropna=False,
        )["horizon_candles"]
        .agg(
            row_count="size",
            unique_horizons="nunique",
        )
    )

    invalid_horizon_coverage = (
        (horizon_counts["row_count"] != len(HORIZONS))
        |
        (horizon_counts["unique_horizons"] != len(HORIZONS))
    )

    if invalid_horizon_coverage.any():

        raise ValueError(
            "Some unique touch interactions do not contain "
            "exactly one row for each expected horizon."
        )

    # --------------------------------------------------------
    # DEDUPLICATE
    # --------------------------------------------------------

    unique_touches = (
        touch_rows.sort_values(
            [
                "target_index",
                "region_id",
                "horizon_candles",
            ]
        )
        .drop_duplicates(
            subset=interaction_keys,
            keep="first",
        )
        .copy()
    )

    return unique_touches


# ============================================================
# TOUCH INTEGRITY AUDIT
# ============================================================

def validate_touch_logic(df, threshold):

    touch = df["touch"]

    below = df["previous_close_below"]
    above = df["previous_close_above"]
    inside = df["previous_close_inside"]

    side_count = (
        below.astype(int)
        + above.astype(int)
        + inside.astype(int)
    )

    invalid_side_classification = (
        touch & (side_count != 1)
    )

    touch_side_masks = (
        (touch & below)
        | (touch & above)
        | (touch & inside)
    )

    missing_touch_classification = (
        touch & ~touch_side_masks
    )

    non_touch_classification = (
        ~touch & touch_side_masks
    )

    # --------------------------------------------------------
    # HORIZON-EXPANDED ROW COUNTS
    # --------------------------------------------------------

    touch_horizon_rows = int(
        touch.sum()
    )

    touch_from_below_horizon_rows = int(
        (touch & below).sum()
    )

    touch_from_above_horizon_rows = int(
        (touch & above).sum()
    )

    touch_from_inside_horizon_rows = int(
        (touch & inside).sum()
    )

    # --------------------------------------------------------
    # UNIQUE REGION/CANDLE INTERACTION COUNTS
    # --------------------------------------------------------

    unique_touches = build_unique_touch_interactions(
        df
    )

    unique_touch_interactions = len(
        unique_touches
    )

    unique_touch_from_below = int(
        unique_touches["previous_close_below"].sum()
    )

    unique_touch_from_above = int(
        unique_touches["previous_close_above"].sum()
    )

    unique_touch_from_inside = int(
        unique_touches["previous_close_inside"].sum()
    )

    unique_side_total = (
        unique_touch_from_below
        + unique_touch_from_above
        + unique_touch_from_inside
    )

    unique_touch_side_integrity = (
        unique_side_total == unique_touch_interactions
    )

    # --------------------------------------------------------
    # HORIZON EXPANSION CONSISTENCY
    # --------------------------------------------------------

    expected_horizon_rows = (
        unique_touch_interactions * len(HORIZONS)
    )

    horizon_expansion_integrity = (
        touch_horizon_rows == expected_horizon_rows
    )

    # --------------------------------------------------------
    # RETURN AUDIT
    # --------------------------------------------------------

    return {
        "threshold": threshold,

        "total_input_rows": len(df),

        "touch_horizon_rows": touch_horizon_rows,

        "touch_from_below_horizon_rows": (
            touch_from_below_horizon_rows
        ),

        "touch_from_above_horizon_rows": (
            touch_from_above_horizon_rows
        ),

        "touch_from_inside_horizon_rows": (
            touch_from_inside_horizon_rows
        ),

        "unique_touch_interactions": (
            unique_touch_interactions
        ),

        "unique_touch_from_below": (
            unique_touch_from_below
        ),

        "unique_touch_from_above": (
            unique_touch_from_above
        ),

        "unique_touch_from_inside": (
            unique_touch_from_inside
        ),

        "expected_horizon_rows": (
            expected_horizon_rows
        ),

        "horizon_expansion_integrity": bool(
            horizon_expansion_integrity
        ),

        "unique_touch_side_integrity": bool(
            unique_touch_side_integrity
        ),

        "invalid_touch_side_classification": int(
            invalid_side_classification.sum()
        ),

        "missing_touch_classification": int(
            missing_touch_classification.sum()
        ),

        "non_touch_classification": int(
            non_touch_classification.sum()
        ),

        "touch_integrity_pass": bool(
            invalid_side_classification.sum() == 0
            and missing_touch_classification.sum() == 0
            and non_touch_classification.sum() == 0
            and horizon_expansion_integrity
            and unique_touch_side_integrity
        ),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 76)
    print("ATLAS V21.2.5 - CORRECTED INTERACTION OUTCOME ANALYSIS")
    print("=" * 76)

    all_region_events = []

    input_audit = []

    touch_audit = []

    for threshold in THRESHOLDS:

        print()
        print("=" * 76)
        print(f"PROCESSING THRESHOLD {threshold}")
        print("=" * 76)

        input_path = (
            INPUT_DIR
            / f"v21_2_3_forward_outcomes_{threshold}.csv"
        )

        if not input_path.exists():
            raise FileNotFoundError(input_path)

        df = pd.read_csv(input_path)

        missing = [
            column
            for column in REQUIRED_COLUMNS
            if column not in df.columns
        ]

        if missing:

            raise ValueError(
                f"Missing required columns for {threshold}: "
                f"{missing}"
            )

        print(
            f"Loaded outcome rows: {len(df):,}"
        )

        # ----------------------------------------------------
        # TYPE NORMALIZATION
        # ----------------------------------------------------

        boolean_columns = [
            "outcome_valid",
            "touch",
            "previous_close_below",
            "previous_close_above",
            "previous_close_inside",
        ]

        for definition in APPROACH_EVENTS + DIRECTIONAL_EVENTS:

            boolean_columns.extend([
                definition["below"],
                definition["above"],
            ])

        for column in boolean_columns:

            df[column] = parse_boolean(
                df[column]
            )

        df["target_index"] = pd.to_numeric(
            df["target_index"],
            errors="raise",
        ).astype("int64")

        df["horizon_candles"] = pd.to_numeric(
            df["horizon_candles"],
            errors="raise",
        ).astype("int64")

        df["interaction_time"] = pd.to_datetime(
            df["interaction_time"],
            utc=True,
            errors="raise",
        )

        df["time_block"] = (
            df["target_index"] // TIME_BLOCK_SIZE
        )

        if not set(
            df["horizon_candles"].unique()
        ).issubset(set(HORIZONS)):

            raise ValueError(
                f"Unexpected horizons in {threshold}"
            )

        # ----------------------------------------------------
        # TOUCH VALIDATION
        # ----------------------------------------------------

        touch_result = validate_touch_logic(
            df,
            threshold,
        )

        touch_audit.append(
            touch_result
        )

        if not touch_result["touch_integrity_pass"]:

            raise ValueError(
                f"Touch classification failed for {threshold}: "
                f"{touch_result}"
            )

        print(
            "Touch classification: PASS"
        )

        print()
        print("Horizon-expanded touch rows:")

        print(
            f"  Total: "
            f"{touch_result['touch_horizon_rows']:,}"
        )

        print(
            f"  From below: "
            f"{touch_result['touch_from_below_horizon_rows']:,}"
        )

        print(
            f"  From above: "
            f"{touch_result['touch_from_above_horizon_rows']:,}"
        )

        print(
            f"  From inside: "
            f"{touch_result['touch_from_inside_horizon_rows']:,}"
        )

        print()
        print("Unique touch interactions:")

        print(
            f"  Total: "
            f"{touch_result['unique_touch_interactions']:,}"
        )

        print(
            f"  From below: "
            f"{touch_result['unique_touch_from_below']:,}"
        )

        print(
            f"  From above: "
            f"{touch_result['unique_touch_from_above']:,}"
        )

        print(
            f"  From inside: "
            f"{touch_result['unique_touch_from_inside']:,}"
        )

        print(
            "  Horizon expansion integrity: PASS"
        )

        # ----------------------------------------------------
        # EVENT GENERATION
        # ----------------------------------------------------

        event_df = add_event_rows(
            df,
            threshold,
        )

        if event_df.empty:

            raise ValueError(
                f"No events generated for {threshold}"
            )

        print(
            f"Generated region-event observations: "
            f"{len(event_df):,}"
        )

        candle_df = build_candle_level_events(
            event_df
        )

        print(
            f"Unique candle-event observations: "
            f"{len(candle_df):,}"
        )

        repeated = (
            len(event_df) - len(candle_df)
        )

        print(
            f"Repeated region-event observations: "
            f"{repeated:,}"
        )

        input_audit.append({
            "threshold": threshold,

            "input_outcome_rows": len(df),

            "input_interaction_candles": (
                df["target_index"].nunique()
            ),

            "generated_region_event_rows": (
                len(event_df)
            ),

            "generated_candle_event_rows": (
                len(candle_df)
            ),

            "repeated_region_event_rows": repeated,

            "valid_outcome_rows": int(
                df["outcome_valid"].sum()
            ),

            "invalid_outcome_rows": int(
                (~df["outcome_valid"]).sum()
            ),
        })

        all_region_events.append(
            event_df
        )

    # ========================================================
    # COMBINE THRESHOLDS
    # ========================================================

    region_events = pd.concat(
        all_region_events,
        ignore_index=True,
    )

    candle_events = build_candle_level_events(
        region_events
    )

    print()
    print("=" * 76)
    print("GENERATING SUMMARIES")
    print("=" * 76)

    # ========================================================
    # REGION-LEVEL SUMMARY
    # ========================================================

    region_summary = summarize_events(
        region_events,
        "REGION",
    )

    region_summary_path = (
        OUTPUT_DIR
        / "v21_2_5_region_level_summary.csv"
    )

    region_summary.to_csv(
        region_summary_path,
        index=False,
    )

    # ========================================================
    # CANDLE-LEVEL SUMMARY
    # ========================================================

    candle_summary = summarize_events(
        candle_events,
        "CANDLE",
    )

    candle_summary_path = (
        OUTPUT_DIR
        / "v21_2_5_candle_level_summary.csv"
    )

    candle_summary.to_csv(
        candle_summary_path,
        index=False,
    )

    # ========================================================
    # EVENT COUNTS
    # ========================================================

    event_counts = build_event_counts(
        region_events
    )

    event_counts_path = (
        AUDIT_DIR
        / "v21_2_5_event_counts.csv"
    )

    event_counts.to_csv(
        event_counts_path,
        index=False,
    )

    # ========================================================
    # AUDITS
    # ========================================================

    input_audit_df = pd.DataFrame(
        input_audit
    )

    input_audit_path = (
        AUDIT_DIR
        / "v21_2_5_input_audit.csv"
    )

    input_audit_df.to_csv(
        input_audit_path,
        index=False,
    )

    touch_audit_df = pd.DataFrame(
        touch_audit
    )

    touch_audit_path = (
        AUDIT_DIR
        / "v21_2_5_touch_integrity_audit.csv"
    )

    touch_audit_df.to_csv(
        touch_audit_path,
        index=False,
    )

    # ========================================================
    # DISPLAY
    # ========================================================

    display_columns = [
        "threshold",
        "event_type",
        "event_side",
        "horizon_candles",
        "total_observations",
        "unique_interaction_candles",
        "valid_observations",
        "mean_forward_return_atr",
        "median_forward_return_atr",
        "positive_return_rate",
        "mean_long_mfe_atr",
        "mean_long_mae_atr",
    ]

    print()
    print("=" * 76)
    print("REGION-LEVEL SUMMARY")
    print("=" * 76)

    print(
        region_summary[display_columns]
        .to_string(index=False)
    )

    print()
    print("=" * 76)
    print("CANDLE-LEVEL SUMMARY")
    print("=" * 76)

    print(
        candle_summary[display_columns]
        .to_string(index=False)
    )

    # ========================================================
    # MANIFEST
    # ========================================================

    manifest = {
        "project": "ATLAS",

        "version": "V21.2.5",

        "description": (
            "Corrected descriptive analysis of "
            "forward outcomes conditioned on "
            "region interaction events, with "
            "separate horizon-expanded and unique "
            "touch interaction counts."
        ),

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "market": "XAUUSD",

        "timeframe": "M5",

        "thresholds": THRESHOLDS,

        "horizons": HORIZONS,

        "time_block_size": TIME_BLOCK_SIZE,

        "event_definitions": {
            "APPROACH": (
                "Price moves closer to a region without "
                "touching it, using nested ATR distances."
            ),

            "TOUCH": (
                "Original touch flag. Includes entries "
                "from outside and touches starting inside. "
                "Side is determined by the previous close."
            ),

            "ENTRY": (
                "Previous close outside the region and "
                "current candle enters the region."
            ),

            "REJECTION": (
                "Entry followed by a close remaining on "
                "the original side of the region."
            ),

            "FAR_BOUNDARY_REACHED": (
                "Entry followed by reaching the opposite "
                "region boundary."
            ),

            "FULL_REGION_SPAN": (
                "Candle range spans the entire region."
            ),

            "CLOSE_THROUGH": (
                "Entry followed by a close beyond the "
                "opposite region boundary."
            ),
        },

        "touch_side_definitions": {
            "FROM_BELOW": (
                "Previous close was below the region."
            ),

            "FROM_ABOVE": (
                "Previous close was above the region."
            ),

            "FROM_INSIDE": (
                "Previous close was inside the region."
            ),
        },

        "touch_counting_policy": {
            "horizon_expanded_rows": (
                "Counts every touch row in the forward "
                "outcome dataset. Each underlying touch "
                "normally appears once for each of the "
                "four outcome horizons."
            ),

            "unique_touch_interactions": (
                "Counts each underlying region/candle "
                "touch once using target_index and region_id."
            ),

            "directional_unique_counts": (
                "Counts unique touch interactions separately "
                "for FROM_BELOW, FROM_ABOVE and FROM_INSIDE."
            ),

            "horizon_integrity": (
                "Each unique touch must have exactly one row "
                "for every expected horizon."
            ),
        },

        "overlap_policy": (
            "Event categories are not mutually exclusive. "
            "For example, entry can also be a touch, and "
            "full-region span can also reach the far boundary."
        ),

        "observation_levels": {
            "REGION": (
                "All qualifying region-event observations."
            ),

            "CANDLE": (
                "One observation per threshold, target candle, "
                "event type, side and horizon."
            ),
        },

        "statistical_scope": (
            "Descriptive analysis only. No significance "
            "tests or causal claims."
        ),

        "limitations": [
            "Multiple regions can generate events on one candle.",
            "Forward outcome windows can overlap.",
            "Threshold datasets overlap.",
            "Candle-level deduplication does not eliminate "
            "temporal dependence.",
            "Existing validation-period data has already "
            "been used in earlier research.",
            "Transaction costs are not deducted.",
            "MFE and MAE are not realized trade outcomes.",
        ],

        "input_audit": input_audit,

        "touch_integrity_audit": touch_audit,

        "outputs": {
            "region_level_summary": str(
                region_summary_path
            ),

            "candle_level_summary": str(
                candle_summary_path
            ),

            "event_counts": str(
                event_counts_path
            ),

            "input_audit": str(
                input_audit_path
            ),

            "touch_integrity_audit": str(
                touch_audit_path
            ),
        },
    }

    manifest_path = (
        MANIFEST_DIR
        / "v21_2_5_manifest.json"
    )

    with open(
        manifest_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
        )

    # ========================================================
    # FINAL STATUS
    # ========================================================

    print()
    print("=" * 76)
    print("V21.2.5 COMPLETE")
    print("=" * 76)

    print(
        f"Region-event observations: "
        f"{len(region_events):,}"
    )

    print(
        f"Candle-event observations: "
        f"{len(candle_events):,}"
    )

    print(
        f"Event categories: "
        f"{region_events['event_type'].nunique()}"
    )

    print(
        f"Region-level summary: "
        f"{region_summary_path}"
    )

    print(
        f"Candle-level summary: "
        f"{candle_summary_path}"
    )

    print(
        f"Event counts: "
        f"{event_counts_path}"
    )

    print(
        f"Touch audit: "
        f"{touch_audit_path}"
    )

    print(
        f"Manifest: "
        f"{manifest_path}"
    )

    print("=" * 76)


if __name__ == "__main__":
    main()
