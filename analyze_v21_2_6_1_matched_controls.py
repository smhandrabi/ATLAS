from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment


# ============================================================
# ATLAS V21.2.6.1
# IMPROVED MATCHED-CONTROL ANALYSIS
# CORRECTED ALIGNMENT AND COMMON SCALING
# ============================================================

ROOT = Path("data/processed")

FEATURE_FILE = (
    ROOT
    / "v21/v21_1/features/XAUUSD_M5_candlestick_features.csv"
)

EVENT_DIR = ROOT / "v21/v21_2/interaction_events"

OUTCOME_DIR = ROOT / "v21/v21_2/forward_outcomes"

OUTPUT_DIR = ROOT / "v21/v21_2/matched_controls_v21_2_6_1"

AUDIT_DIR = OUTPUT_DIR / "audits"
RESULT_DIR = OUTPUT_DIR / "results"
MANIFEST_DIR = OUTPUT_DIR / "manifests"

THRESHOLDS = [15, 25, 35]

HORIZONS = [3, 6, 12, 24]

TIME_BLOCK_SIZE = 1440

MAX_TEMPORAL_SEPARATION = 288

MAX_MATCH_DISTANCE = 3.5

BOOTSTRAP_REPEATS = 2000

RANDOM_SEED = 216261

MIN_VALID_MATCHES = 5

MIN_BOOTSTRAP_BLOCKS = 10

SMD_WARNING_THRESHOLD = 0.10


# ============================================================
# EVENT DEFINITIONS
# ============================================================

EVENT_DEFINITIONS = {
    "APPROACH_025": {
        "FROM_BELOW": "approach_025_from_below",
        "FROM_ABOVE": "approach_025_from_above",
    },
    "APPROACH_050": {
        "FROM_BELOW": "approach_050_from_below",
        "FROM_ABOVE": "approach_050_from_above",
    },
    "APPROACH_100": {
        "FROM_BELOW": "approach_100_from_below",
        "FROM_ABOVE": "approach_100_from_above",
    },
    "TOUCH": {
        "FROM_BELOW": None,
        "FROM_ABOVE": None,
        "FROM_INSIDE": None,
    },
    "ENTRY": {
        "FROM_BELOW": "entry_from_below",
        "FROM_ABOVE": "entry_from_above",
    },
    "REJECTION": {
        "FROM_BELOW": "rejection_from_below",
        "FROM_ABOVE": "rejection_from_above",
    },
    "FAR_BOUNDARY_REACHED": {
        "FROM_BELOW": "reaches_far_boundary_from_below",
        "FROM_ABOVE": "reaches_far_boundary_from_above",
    },
    "FULL_REGION_SPAN": {
        "FROM_BELOW": "spans_entire_region_from_below",
        "FROM_ABOVE": "spans_entire_region_from_above",
    },
    "CLOSE_THROUGH": {
        "FROM_BELOW": "close_through_from_below",
        "FROM_ABOVE": "close_through_from_above",
    },
}


EVENT_FLAG_COLUMNS = [
    "approach_025_from_below",
    "approach_025_from_above",
    "approach_050_from_below",
    "approach_050_from_above",
    "approach_100_from_below",
    "approach_100_from_above",
    "touch",
    "entry_from_below",
    "entry_from_above",
    "rejection_from_below",
    "rejection_from_above",
    "reaches_far_boundary_from_below",
    "reaches_far_boundary_from_above",
    "spans_entire_region_from_below",
    "spans_entire_region_from_above",
    "close_through_from_below",
    "close_through_from_above",
]


# ============================================================
# OUTCOMES
# ============================================================

OUTCOME_COLUMNS = [
    "forward_return_atr",
    "long_mfe_atr",
    "long_mae_atr",
    "short_mfe_atr",
    "short_mae_atr",
]


# ============================================================
# MATCHING FEATURES
# ============================================================

BASE_MATCHING_FEATURES = [
    "pre_atr14",
    "pre_return_2",
    "pre_return_3",
    "pre_return_5",
    "pre_body_ratio",
    "pre_range_atr",
    "pre_relative_tick_volume",
    "pre_direction_bullish",
    "pre_direction_bearish",
    "pre_direction_neutral",
    "time_sin",
    "time_cos",
]

INCREMENTAL_MATCHING_FEATURES = [
    "interaction_body_ratio",
    "interaction_range_atr",
    "interaction_upper_wick_ratio",
    "interaction_lower_wick_ratio",
    "interaction_closing_position",
    "interaction_relative_tick_volume",
    "current_direction_bullish",
    "current_direction_bearish",
    "current_direction_neutral",
]


# ============================================================
# GENERAL UTILITIES
# ============================================================

def make_directories():

    for directory in [
        AUDIT_DIR,
        RESULT_DIR,
        MANIFEST_DIR,
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )


def boolean_series(series):

    if series.dtype == bool:
        return series.fillna(False)

    return (
        series.fillna(False)
        .astype(str)
        .str.lower()
        .isin(["true", "1"])
    )


def write_csv(df, path):

    df.to_csv(
        path,
        index=False
    )

    print(f"Saved: {path}")


def safe_mean(values):

    values = np.asarray(
        values,
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return np.nan

    return float(values.mean())


def safe_median(values):

    values = np.asarray(
        values,
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return np.nan

    return float(np.median(values))


def numeric_segment_equal(left, right):

    left_numeric = pd.to_numeric(
        left,
        errors="coerce"
    )

    right_numeric = pd.to_numeric(
        right,
        errors="coerce"
    )

    return (
        left_numeric.notna()
        & right_numeric.notna()
        & left_numeric.eq(right_numeric)
    )


# ============================================================
# LOAD FEATURE DATA
# ============================================================

def load_features():

    print("\nLoading M5 features...")

    df = pd.read_csv(FEATURE_FILE)

    df["time"] = pd.to_datetime(
        df["time"],
        utc=True
    )

    df = df.reset_index(drop=True)

    df["index"] = np.arange(
        len(df),
        dtype=np.int64
    )

    required = [
        "atr14_previous",
        "directional_return_atr_2",
        "directional_return_atr_3",
        "directional_return_atr_5",
        "body_ratio",
        "range_atr",
        "relative_tick_volume",
        "candle_direction",
        "segment_id",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing feature columns: {missing}"
        )

    # ATR ALIGNMENT:
    #
    # atr14_previous at row t represents ATR calculated
    # through the preceding completed candle.
    #
    # Therefore, do not shift it again.
    #
    # Other preceding-candle features come from row t-1.

    prior = pd.DataFrame({

        "target_index": df["index"],

        "pre_atr14": df["atr14_previous"],

    })

    shifted_columns = {

        "directional_return_atr_2": "pre_return_2",

        "directional_return_atr_3": "pre_return_3",

        "directional_return_atr_5": "pre_return_5",

        "body_ratio": "pre_body_ratio",

        "range_atr": "pre_range_atr",

        "relative_tick_volume": "pre_relative_tick_volume",

        "candle_direction": "pre_candle_direction",

        "segment_id": "pre_segment_id",

    }

    for source, destination in shifted_columns.items():

        prior[destination] = df[source].shift(1)

    prior["pre_feature_index"] = (
        prior["target_index"] - 1
    )

    prior.loc[
        prior["target_index"] == 0,
        "pre_feature_index"
    ] = np.nan

    print(
        f"Feature rows: {len(df):,}"
    )

    print(
        f"Feature time range: "
        f"{df['time'].min()} to {df['time'].max()}"
    )

    print(
        "ATR alignment: atr14_previous from target row."
    )

    print(
        "Other pre-event features: previous candle row."
    )

    return df, prior


# ============================================================
# LOAD EVENT UNIVERSE
# ============================================================

def load_event_universe(threshold):

    path = (
        EVENT_DIR
        / f"v21_2_1_interaction_events_{threshold:03d}.csv"
    )

    print(
        f"\nLoading event universe: {path}"
    )

    df = pd.read_csv(path)

    df["interaction_time"] = pd.to_datetime(
        df["interaction_time"],
        utc=True
    )

    required = (
        EVENT_FLAG_COLUMNS
        + [
            "target_index",
            "interaction_segment_id",
            "interaction_atr14",
            "interaction_open",
            "interaction_high",
            "interaction_low",
            "interaction_close",
            "interaction_candle_direction",
            "interaction_body_ratio",
            "interaction_range_atr",
            "interaction_upper_wick_ratio",
            "interaction_lower_wick_ratio",
            "interaction_closing_position",
            "interaction_relative_tick_volume",
            "interaction_spread_anomaly",
            "previous_close_below",
            "previous_close_above",
            "previous_close_inside",
        ]
    )

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing event columns: {missing}"
        )

    for column in EVENT_FLAG_COLUMNS:

        df[column] = boolean_series(
            df[column]
        )

    for column in [
        "previous_close_below",
        "previous_close_above",
        "previous_close_inside",
    ]:

        df[column] = boolean_series(
            df[column]
        )

    df["target_index"] = pd.to_numeric(
        df["target_index"],
        errors="raise"
    ).astype(np.int64)

    df["interaction_segment_id"] = pd.to_numeric(
        df["interaction_segment_id"],
        errors="raise"
    )

    if df["interaction_segment_id"].isna().any():

        raise ValueError(
            "Missing interaction segment identifiers."
        )

    df["time_block"] = (
        df["target_index"] // TIME_BLOCK_SIZE
    )

    df["touch_from_below"] = (
        df["touch"]
        & df["previous_close_below"]
    )

    df["touch_from_above"] = (
        df["touch"]
        & df["previous_close_above"]
    )

    df["touch_from_inside"] = (
        df["touch"]
        & df["previous_close_inside"]
    )

    df["any_event"] = False

    for column in EVENT_FLAG_COLUMNS:

        df["any_event"] |= df[column]

    return df


# ============================================================
# BUILD CANDLE-LEVEL UNIVERSE
# ============================================================

def build_candle_universe(events, prior_features):

    print(
        "\nBuilding candle-level candidate universe..."
    )

    consistency_columns = [
        "interaction_time",
        "interaction_segment_id",
        "interaction_atr14",
        "interaction_open",
        "interaction_high",
        "interaction_low",
        "interaction_close",
        "interaction_candle_direction",
        "interaction_body_ratio",
        "interaction_range_atr",
        "interaction_upper_wick_ratio",
        "interaction_lower_wick_ratio",
        "interaction_closing_position",
        "interaction_relative_tick_volume",
    ]

    consistency = (
        events.groupby("target_index")[
            consistency_columns
        ]
        .nunique(dropna=False)
    )

    if (consistency > 1).any().any():

        raise ValueError(
            "Candle features differ across region observations."
        )

    rows = []

    for target_index, group in events.groupby(
        "target_index",
        sort=False
    ):

        first = group.iloc[0]

        row = {

            "target_index": int(target_index),

            "time": first["interaction_time"],

            "time_block": int(first["time_block"]),

            "interaction_segment_id": first[
                "interaction_segment_id"
            ],

            "interaction_atr14": first[
                "interaction_atr14"
            ],

            "interaction_open": first[
                "interaction_open"
            ],

            "interaction_high": first[
                "interaction_high"
            ],

            "interaction_low": first[
                "interaction_low"
            ],

            "interaction_close": first[
                "interaction_close"
            ],

            "interaction_candle_direction": first[
                "interaction_candle_direction"
            ],

            "interaction_body_ratio": first[
                "interaction_body_ratio"
            ],

            "interaction_range_atr": first[
                "interaction_range_atr"
            ],

            "interaction_upper_wick_ratio": first[
                "interaction_upper_wick_ratio"
            ],

            "interaction_lower_wick_ratio": first[
                "interaction_lower_wick_ratio"
            ],

            "interaction_closing_position": first[
                "interaction_closing_position"
            ],

            "interaction_relative_tick_volume": first[
                "interaction_relative_tick_volume"
            ],

            "interaction_spread_anomaly": first[
                "interaction_spread_anomaly"
            ],

            "region_observation_count": len(group),

            "any_event": bool(
                group["any_event"].any()
            ),

        }

        for event_type, sides in EVENT_DEFINITIONS.items():

            for side, flag in sides.items():

                if event_type == "TOUCH":

                    column = {
                        "FROM_BELOW": "touch_from_below",
                        "FROM_ABOVE": "touch_from_above",
                        "FROM_INSIDE": "touch_from_inside",
                    }[side]

                else:

                    column = flag

                row[
                    f"{event_type}_{side}"
                ] = bool(
                    group[column].any()
                )

        rows.append(row)

    universe = pd.DataFrame(rows)

    universe = universe.merge(
        prior_features,
        on="target_index",
        how="left",
        validate="one_to_one"
    )

    # CORRECTED SEGMENT COMPARISON:
    #
    # interaction_segment_id is integer.
    # pre_segment_id becomes float after shifting because
    # the first row has no preceding observation.
    #
    # Numeric comparison correctly treats 390 and 390.0
    # as the same segment.

    universe["same_pre_segment"] = numeric_segment_equal(
        universe["interaction_segment_id"],
        universe["pre_segment_id"]
    )

    universe["pre_context_valid"] = (
        universe["same_pre_segment"]
        & universe["pre_atr14"].notna()
        & universe["pre_return_2"].notna()
        & universe["pre_return_3"].notna()
        & universe["pre_return_5"].notna()
    )

    universe["utc_hour"] = (
        universe["time"].dt.hour
        + universe["time"].dt.minute / 60.0
    )

    angle = (
        2.0
        * np.pi
        * universe["utc_hour"]
        / 24.0
    )

    universe["time_sin"] = np.sin(angle)
    universe["time_cos"] = np.cos(angle)

    universe["pre_direction_bullish"] = (
        universe["pre_candle_direction"]
        .eq("Bullish")
        .astype(float)
    )

    universe["pre_direction_bearish"] = (
        universe["pre_candle_direction"]
        .eq("Bearish")
        .astype(float)
    )

    universe["pre_direction_neutral"] = (
        universe["pre_candle_direction"]
        .eq("Neutral")
        .astype(float)
    )

    universe["current_direction_bullish"] = (
        universe["interaction_candle_direction"]
        .eq("Bullish")
        .astype(float)
    )

    universe["current_direction_bearish"] = (
        universe["interaction_candle_direction"]
        .eq("Bearish")
        .astype(float)
    )

    universe["current_direction_neutral"] = (
        universe["interaction_candle_direction"]
        .eq("Neutral")
        .astype(float)
    )

    valid_count = int(
        universe["pre_context_valid"].sum()
    )

    print(
        f"Candle-level universe: {len(universe):,}"
    )

    print(
        f"Valid pre-event contexts: {valid_count:,}"
    )

    print(
        f"Segment matches: "
        f"{universe['same_pre_segment'].sum():,}"
    )

    print(
        f"Segment mismatches: "
        f"{(~universe['same_pre_segment']).sum():,}"
    )

    if valid_count == 0:

        raise RuntimeError(
            "No valid pre-event contexts. "
            "Stopping instead of generating empty analysis files."
        )

    if valid_count < len(universe) * 0.50:

        raise RuntimeError(
            "Fewer than 50% of candidate candles have valid "
            "pre-event contexts. Inspect alignment before continuing."
        )

    return universe


# ============================================================
# LOAD FORWARD OUTCOMES
# ============================================================

def load_forward_outcomes(threshold):

    path = (
        OUTCOME_DIR
        / f"v21_2_3_forward_outcomes_{threshold:03d}.csv"
    )

    print(
        f"\nLoading forward outcomes: {path}"
    )

    df = pd.read_csv(path)

    required = [
        "target_index",
        "horizon_candles",
        "outcome_valid",
    ] + OUTCOME_COLUMNS

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing outcome columns: {missing}"
        )

    df["target_index"] = pd.to_numeric(
        df["target_index"],
        errors="raise"
    ).astype(np.int64)

    df["horizon_candles"] = pd.to_numeric(
        df["horizon_candles"],
        errors="raise"
    ).astype(int)

    df["outcome_valid"] = boolean_series(
        df["outcome_valid"]
    )

    consistency = (
        df.groupby(
            ["target_index", "horizon_candles"]
        )[OUTCOME_COLUMNS]
        .nunique(dropna=False)
    )

    if (consistency > 1).any().any():

        raise ValueError(
            "Forward outcomes differ across region rows."
        )

    outcome = (
        df[required]
        .drop_duplicates(
            ["target_index", "horizon_candles"]
        )
        .copy()
    )

    print(
        f"Unique candle-horizon outcomes: {len(outcome):,}"
    )

    return outcome


# ============================================================
# MATCHING FEATURE SPECIFICATIONS
# ============================================================

def get_matching_features(specification):

    if specification in [
        "TOTAL_ASSOCIATION",
        "STRICT_CONTROLS",
    ]:

        return BASE_MATCHING_FEATURES.copy()

    if specification == "INCREMENTAL_INFORMATION":

        return (
            BASE_MATCHING_FEATURES
            + INCREMENTAL_MATCHING_FEATURES
        )

    raise ValueError(
        f"Unknown specification: {specification}"
    )


# ============================================================
# PREPARE MATCHING MATRIX
# ============================================================

def prepare_matching_matrix(reference, columns):

    matrix = reference[columns].copy()

    matrix = matrix.apply(
        pd.to_numeric,
        errors="coerce"
    )

    matrix = matrix.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Use one common reference distribution for both
    # treatment and control observations.

    medians = matrix.median()

    matrix = matrix.fillna(
        medians
    )

    matrix = matrix.fillna(0.0)

    q75 = matrix.quantile(0.75)
    q25 = matrix.quantile(0.25)

    scales = q75 - q25

    scales = scales.replace(
        0,
        1.0
    )

    scales = scales.fillna(
        1.0
    )

    standardized = (
        matrix - matrix.median()
    ) / scales

    standardized = standardized.clip(
        lower=-10,
        upper=10
    )

    return standardized.to_numpy(dtype=float)


# ============================================================
# STANDARDIZED MEAN DIFFERENCES
# ============================================================

def calculate_smd(treatment, control, columns):

    rows = []

    for column in columns:

        a = pd.to_numeric(
            treatment[column],
            errors="coerce"
        ).to_numpy(dtype=float)

        b = pd.to_numeric(
            control[column],
            errors="coerce"
        ).to_numpy(dtype=float)

        a = a[np.isfinite(a)]
        b = b[np.isfinite(b)]

        if len(a) == 0 or len(b) == 0:

            smd = np.nan

        else:

            variance_a = (
                np.var(a, ddof=1)
                if len(a) > 1
                else 0.0
            )

            variance_b = (
                np.var(b, ddof=1)
                if len(b) > 1
                else 0.0
            )

            pooled = np.sqrt(
                (variance_a + variance_b) / 2.0
            )

            if pooled == 0:

                smd = (
                    0.0
                    if np.isclose(a.mean(), b.mean())
                    else np.nan
                )

            else:

                smd = (
                    a.mean() - b.mean()
                ) / pooled

        rows.append({

            "feature": column,

            "treatment_mean": safe_mean(a),

            "control_mean": safe_mean(b),

            "smd": smd,

            "absolute_smd": (
                abs(smd)
                if np.isfinite(smd)
                else np.nan
            ),

        })

    return pd.DataFrame(rows)


# ============================================================
# OPTIMAL MATCHING WITHIN BLOCK AND SEGMENT
# ============================================================

def match_event_group(
    universe,
    treatment_column,
    matching_features,
    specification,
    horizon
):

    eligible = universe.loc[
        universe["pre_context_valid"]
    ].copy()

    treatment = eligible.loc[
        eligible[treatment_column].astype(bool)
    ].copy()

    control = eligible.loc[
        ~eligible[treatment_column].astype(bool)
    ].copy()

    if specification == "STRICT_CONTROLS":

        control = control.loc[
            ~control["any_event"]
        ].copy()

    treatment_candidates = len(treatment)
    control_candidates = len(control)

    if treatment.empty or control.empty:

        return pd.DataFrame(), {

            "treatment_candidates": treatment_candidates,

            "control_candidates": control_candidates,

            "matched_pairs": 0,

            "unmatched_treatment": treatment_candidates,

        }, pd.DataFrame()

    before_balance = calculate_smd(
        treatment,
        control,
        matching_features
    )

    # IMPORTANT:
    #
    # Standardize treatment and control together.
    # Separate scaling would produce incomparable distances.

    combined = pd.concat(
        [
            treatment,
            control,
        ],
        ignore_index=True
    )

    combined_matrix = prepare_matching_matrix(
        combined,
        matching_features
    )

    treatment_matrix = combined_matrix[
        :len(treatment)
    ]

    control_matrix = combined_matrix[
        len(treatment):
    ]

    treatment = treatment.reset_index(drop=True)
    control = control.reset_index(drop=True)

    treatment_index = treatment[
        "target_index"
    ].to_numpy(dtype=np.int64)

    control_index = control[
        "target_index"
    ].to_numpy(dtype=np.int64)

    treatment_blocks = treatment[
        "time_block"
    ].to_numpy()

    control_blocks = control[
        "time_block"
    ].to_numpy()

    treatment_segments = pd.to_numeric(
        treatment["interaction_segment_id"],
        errors="coerce"
    ).to_numpy(dtype=float)

    control_segments = pd.to_numeric(
        control["interaction_segment_id"],
        errors="coerce"
    ).to_numpy(dtype=float)

    pairs = []

    group_keys = treatment[
        ["time_block", "interaction_segment_id"]
    ].drop_duplicates()

    # Match independently within each block and
    # uninterrupted market segment.

    for group_row in group_keys.itertuples(index=False):

        block = group_row.time_block
        segment = float(group_row.interaction_segment_id)

        t_positions = np.where(
            (treatment_blocks == block)
            & (treatment_segments == segment)
        )[0]

        c_positions = np.where(
            (control_blocks == block)
            & (control_segments == segment)
        )[0]

        if len(t_positions) == 0 or len(c_positions) == 0:

            continue

        t_indices = treatment_index[t_positions]
        c_indices = control_index[c_positions]

        temporal_distance = np.abs(
            t_indices[:, None] - c_indices[None, :]
        )

        valid_temporal = (
            (temporal_distance <= MAX_TEMPORAL_SEPARATION)
            & (temporal_distance > horizon)
        )

        differences = (
            treatment_matrix[t_positions, None, :]
            - control_matrix[None, c_positions, :]
        )

        distances = np.sqrt(
            np.mean(
                differences ** 2,
                axis=2
            )
        )

        valid_edges = (
            valid_temporal
            & (distances <= MAX_MATCH_DISTANCE)
        )

        if not valid_edges.any():

            continue

        # Dummy assignments allow unmatched treatment rows.
        # The penalty maximizes valid match count first,
        # then minimizes total distance.

        unmatched_penalty = 1000.0
        forbidden_penalty = 1_000_000.0

        cost = np.full(
            (
                len(t_positions),
                len(c_positions) + len(t_positions)
            ),
            forbidden_penalty,
            dtype=float
        )

        real_cost = np.where(
            valid_edges,
            distances,
            forbidden_penalty
        )

        cost[:, :len(c_positions)] = real_cost

        cost[:, len(c_positions):] = unmatched_penalty

        row_ind, col_ind = linear_sum_assignment(
            cost
        )

        for local_t, local_c in zip(row_ind, col_ind):

            if local_c >= len(c_positions):
                continue

            if not valid_edges[local_t, local_c]:
                continue

            global_t = t_positions[local_t]
            global_c = c_positions[local_c]

            treatment_row = treatment.iloc[global_t]
            control_row = control.iloc[global_c]

            separation = abs(
                int(treatment_row["target_index"])
                - int(control_row["target_index"])
            )

            pairs.append({

                "treatment_index": int(
                    treatment_row["target_index"]
                ),

                "control_index": int(
                    control_row["target_index"]
                ),

                "time_block": int(block),

                "segment_id": segment,

                "match_distance": float(
                    distances[local_t, local_c]
                ),

                "temporal_separation_candles": separation,

                "temporal_separation_minutes": separation * 5,

                "treatment_time": treatment_row["time"],

                "control_time": control_row["time"],

                "horizon_candles": horizon,

            })

    pairs = pd.DataFrame(pairs)

    if not pairs.empty:

        matched_treatment = treatment.loc[
            treatment["target_index"].isin(
                pairs["treatment_index"]
            )
        ]

        matched_control = control.loc[
            control["target_index"].isin(
                pairs["control_index"]
            )
        ]

        after_balance = calculate_smd(
            matched_treatment,
            matched_control,
            matching_features
        )

    else:

        after_balance = pd.DataFrame()

    if not after_balance.empty:

        balance = before_balance.merge(
            after_balance[
                ["feature", "smd", "absolute_smd"]
            ],
            on="feature",
            suffixes=("_before", "_after")
        )

    else:

        balance = before_balance.copy()

        balance["smd_after"] = np.nan
        balance["absolute_smd_after"] = np.nan

    if not balance.empty:

        balance["horizon_candles"] = horizon
        balance["treatment_column"] = treatment_column
        balance["specification"] = specification

    diagnostics = {

        "treatment_candidates": treatment_candidates,

        "control_candidates": control_candidates,

        "matched_pairs": len(pairs),

        "unmatched_treatment": (
            treatment_candidates - len(pairs)
        ),

        "matching_rate": (
            len(pairs) / treatment_candidates
            if treatment_candidates
            else np.nan
        ),

        "mean_match_distance": (
            pairs["match_distance"].mean()
            if len(pairs)
            else np.nan
        ),

        "median_match_distance": (
            pairs["match_distance"].median()
            if len(pairs)
            else np.nan
        ),

        "p90_match_distance": (
            pairs["match_distance"].quantile(0.90)
            if len(pairs)
            else np.nan
        ),

        "p95_match_distance": (
            pairs["match_distance"].quantile(0.95)
            if len(pairs)
            else np.nan
        ),

        "maximum_match_distance": (
            pairs["match_distance"].max()
            if len(pairs)
            else np.nan
        ),

        "median_temporal_separation": (
            pairs["temporal_separation_candles"].median()
            if len(pairs)
            else np.nan
        ),

        "p90_temporal_separation": (
            pairs["temporal_separation_candles"].quantile(0.90)
            if len(pairs)
            else np.nan
        ),

        "unique_time_blocks_matched": (
            pairs["time_block"].nunique()
            if len(pairs)
            else 0
        ),

        "unique_segments_matched": (
            pairs["segment_id"].nunique()
            if len(pairs)
            else 0
        ),

        "mean_absolute_smd_before": (
            before_balance["absolute_smd"].mean()
        ),

        "maximum_absolute_smd_before": (
            before_balance["absolute_smd"].max()
        ),

        "mean_absolute_smd_after": (
            balance["absolute_smd_after"].mean()
            if not balance.empty
            else np.nan
        ),

        "maximum_absolute_smd_after": (
            balance["absolute_smd_after"].max()
            if not balance.empty
            else np.nan
        ),

        "features_with_smd_above_010": (
            int(
                (
                    balance["absolute_smd_after"]
                    > SMD_WARNING_THRESHOLD
                ).sum()
            )
            if not balance.empty
            else np.nan
        ),

    }

    return pairs, diagnostics, balance


# ============================================================
# BLOCK BOOTSTRAP
# ============================================================

def block_bootstrap_ci(
    pair_values,
    blocks,
    repeats,
    seed
):

    values = np.asarray(
        pair_values,
        dtype=float
    )

    blocks = np.asarray(blocks)

    valid = (
        np.isfinite(values)
        & pd.notna(blocks)
    )

    values = values[valid]
    blocks = blocks[valid]

    unique_blocks = np.unique(blocks)

    empty_result = {

        "bootstrap_ci_lower": np.nan,

        "bootstrap_ci_upper": np.nan,

        "bootstrap_se": np.nan,

        "bootstrap_block_count": len(unique_blocks),

        "bootstrap_repetitions_completed": 0,

    }

    if len(values) < MIN_VALID_MATCHES:
        return empty_result

    if len(unique_blocks) < MIN_BOOTSTRAP_BLOCKS:
        return empty_result

    grouped = {

        block: values[blocks == block]

        for block in unique_blocks

    }

    rng = np.random.default_rng(seed)

    estimates = []

    for _ in range(repeats):

        sampled_blocks = rng.choice(
            unique_blocks,
            size=len(unique_blocks),
            replace=True
        )

        sampled_values = np.concatenate(
            [
                grouped[block]
                for block in sampled_blocks
            ]
        )

        if len(sampled_values):

            estimates.append(
                sampled_values.mean()
            )

    estimates = np.asarray(
        estimates,
        dtype=float
    )

    if len(estimates) < 2:
        return empty_result

    return {

        "bootstrap_ci_lower": float(
            np.percentile(estimates, 2.5)
        ),

        "bootstrap_ci_upper": float(
            np.percentile(estimates, 97.5)
        ),

        "bootstrap_se": float(
            np.std(estimates, ddof=1)
        ),

        "bootstrap_block_count": len(unique_blocks),

        "bootstrap_repetitions_completed": len(estimates),

    }


# ============================================================
# EVALUATE MATCHED PAIRS
# ============================================================

def evaluate_pairs(
    pairs,
    outcomes,
    threshold,
    event_type,
    event_side,
    specification
):

    if pairs.empty:
        return pd.DataFrame()

    treatment_outcomes = outcomes.rename(
        columns={
            "target_index": "treatment_index",
            "outcome_valid": "treatment_valid",
            **{
                column: f"treatment_{column}"
                for column in OUTCOME_COLUMNS
            }
        }
    )

    control_outcomes = outcomes.rename(
        columns={
            "target_index": "control_index",
            "outcome_valid": "control_valid",
            **{
                column: f"control_{column}"
                for column in OUTCOME_COLUMNS
            }
        }
    )

    result = pairs.merge(
        treatment_outcomes,
        on=[
            "treatment_index",
            "horizon_candles",
        ],
        how="left",
        validate="one_to_one"
    )

    result = result.merge(
        control_outcomes,
        on=[
            "control_index",
            "horizon_candles",
        ],
        how="left",
        validate="one_to_one"
    )

    result["valid_pair"] = (
        result["treatment_valid"].fillna(False)
        & result["control_valid"].fillna(False)
    )

    result = result.loc[
        result["valid_pair"]
    ].copy()

    if result.empty:
        return pd.DataFrame()

    for outcome in OUTCOME_COLUMNS:

        result[
            f"difference_{outcome}"
        ] = (
            result[f"treatment_{outcome}"]
            - result[f"control_{outcome}"]
        )

    # Direction-adjusted outcomes:
    #
    # FROM_BELOW: upward movement is favourable.
    # FROM_ABOVE: downward movement is favourable.
    # FROM_INSIDE: no directional interpretation.

    if event_side == "FROM_BELOW":

        direction = 1.0

    elif event_side == "FROM_ABOVE":

        direction = -1.0

    else:

        direction = np.nan

    result["direction_adjusted_treatment_return"] = (
        direction
        * result["treatment_forward_return_atr"]
    )

    result["direction_adjusted_control_return"] = (
        direction
        * result["control_forward_return_atr"]
    )

    result["direction_adjusted_return_difference"] = (
        result["direction_adjusted_treatment_return"]
        - result["direction_adjusted_control_return"]
    )

    if event_side == "FROM_BELOW":

        result["directional_treatment_mfe"] = (
            result["treatment_long_mfe_atr"]
        )

        result["directional_control_mfe"] = (
            result["control_long_mfe_atr"]
        )

        result["directional_treatment_mae"] = (
            result["treatment_long_mae_atr"]
        )

        result["directional_control_mae"] = (
            result["control_long_mae_atr"]
        )

    elif event_side == "FROM_ABOVE":

        result["directional_treatment_mfe"] = (
            result["treatment_short_mfe_atr"]
        )

        result["directional_control_mfe"] = (
            result["control_short_mfe_atr"]
        )

        result["directional_treatment_mae"] = (
            result["treatment_short_mae_atr"]
        )

        result["directional_control_mae"] = (
            result["control_short_mae_atr"]
        )

    else:

        result["directional_treatment_mfe"] = np.nan
        result["directional_control_mfe"] = np.nan
        result["directional_treatment_mae"] = np.nan
        result["directional_control_mae"] = np.nan

    result["directional_mfe_difference"] = (
        result["directional_treatment_mfe"]
        - result["directional_control_mfe"]
    )

    result["directional_mae_difference"] = (
        result["directional_treatment_mae"]
        - result["directional_control_mae"]
    )

    result["threshold"] = threshold
    result["event_type"] = event_type
    result["event_side"] = event_side
    result["specification"] = specification

    return result


# ============================================================
# SUMMARIZE RESULTS
# ============================================================

def summarize_matched_results(
    pairs,
    threshold,
    event_type,
    event_side,
    horizon,
    specification
):

    if pairs.empty:
        return None

    return_diff = pairs[
        "difference_forward_return_atr"
    ].dropna()

    if len(return_diff) == 0:
        return None

    blocks = pairs.loc[
        return_diff.index,
        "time_block"
    ]

    directional_diff = pairs[
        "direction_adjusted_return_difference"
    ].dropna()

    directional_blocks = pairs.loc[
        directional_diff.index,
        "time_block"
    ]

    seed = (
        RANDOM_SEED
        + threshold
        + horizon
        + sum(ord(c) for c in event_type + event_side + specification)
    )

    bootstrap = block_bootstrap_ci(
        return_diff.to_numpy(),
        blocks.to_numpy(),
        BOOTSTRAP_REPEATS,
        seed
    )

    directional_bootstrap = block_bootstrap_ci(
        directional_diff.to_numpy(),
        directional_blocks.to_numpy(),
        BOOTSTRAP_REPEATS,
        seed + 1
    )

    treatment_returns = pairs[
        "treatment_forward_return_atr"
    ]

    control_returns = pairs[
        "control_forward_return_atr"
    ]

    treatment_positive = (
        treatment_returns > 0
    ).astype(float)

    control_positive = (
        control_returns > 0
    ).astype(float)

    row = {

        "threshold": threshold,

        "event_type": event_type,

        "event_side": event_side,

        "horizon_candles": horizon,

        "horizon_minutes": horizon * 5,

        "specification": specification,

        "matched_pairs": len(pairs),

        "unique_time_blocks": pairs[
            "time_block"
        ].nunique(),

        "unique_segments": pairs[
            "segment_id"
        ].nunique(),

        "mean_match_distance": pairs[
            "match_distance"
        ].mean(),

        "median_temporal_separation": pairs[
            "temporal_separation_candles"
        ].median(),

        "treatment_mean_return_atr": (
            treatment_returns.mean()
        ),

        "control_mean_return_atr": (
            control_returns.mean()
        ),

        "mean_return_difference_atr": (
            return_diff.mean()
        ),

        "median_return_difference_atr": (
            return_diff.median()
        ),

        "treatment_positive_rate": (
            treatment_positive.mean()
        ),

        "control_positive_rate": (
            control_positive.mean()
        ),

        "positive_rate_difference": (
            treatment_positive.mean()
            - control_positive.mean()
        ),

        "mean_direction_adjusted_return_difference": (
            directional_diff.mean()
            if len(directional_diff)
            else np.nan
        ),

        "mean_directional_mfe_difference": (
            pairs["directional_mfe_difference"].mean()
        ),

        "mean_directional_mae_difference": (
            pairs["directional_mae_difference"].mean()
        ),

        "mean_long_mfe_difference_atr": (
            pairs["difference_long_mfe_atr"].mean()
        ),

        "mean_long_mae_difference_atr": (
            pairs["difference_long_mae_atr"].mean()
        ),

        "mean_short_mfe_difference_atr": (
            pairs["difference_short_mfe_atr"].mean()
        ),

        "mean_short_mae_difference_atr": (
            pairs["difference_short_mae_atr"].mean()
        ),

        **bootstrap,

        "directional_bootstrap_ci_lower": (
            directional_bootstrap["bootstrap_ci_lower"]
        ),

        "directional_bootstrap_ci_upper": (
            directional_bootstrap["bootstrap_ci_upper"]
        ),

        "directional_bootstrap_se": (
            directional_bootstrap["bootstrap_se"]
        ),

        "directional_bootstrap_block_count": (
            directional_bootstrap["bootstrap_block_count"]
        ),

    }

    return row


# ============================================================
# RUN ONE THRESHOLD
# ============================================================

def run_threshold(threshold, prior_features):

    print("\n" + "=" * 85)

    print(
        f"V21.2.6.1 — THRESHOLD {threshold / 100:.2f} ATR"
    )

    print("=" * 85)

    events = load_event_universe(threshold)

    universe = build_candle_universe(
        events,
        prior_features
    )

    outcomes = load_forward_outcomes(threshold)

    candidate_indices = set(
        universe["target_index"]
    )

    outcomes = outcomes.loc[
        outcomes["target_index"].isin(candidate_indices)
    ].copy()

    print(
        f"Eligible candles: {len(universe):,}"
    )

    print(
        f"Eligible outcome rows: {len(outcomes):,}"
    )

    all_summaries = []
    all_diagnostics = []
    all_pair_details = []
    all_balance = []

    specifications = [
        "TOTAL_ASSOCIATION",
        "INCREMENTAL_INFORMATION",
        "STRICT_CONTROLS",
    ]

    for specification in specifications:

        matching_features = get_matching_features(
            specification
        )

        print(
            f"\nMatching specification: {specification}"
        )

        for event_type, sides in EVENT_DEFINITIONS.items():

            for event_side in sides:

                treatment_column = (
                    f"{event_type}_{event_side}"
                )

                for horizon in HORIZONS:

                    horizon_outcomes = outcomes.loc[
                        (outcomes["horizon_candles"] == horizon)
                        & outcomes["outcome_valid"]
                    ].copy()

                    valid_indices = set(
                        horizon_outcomes["target_index"]
                    )

                    horizon_universe = universe.loc[
                        universe["target_index"].isin(valid_indices)
                    ].copy()

                    pairs, diagnostics, balance = match_event_group(
                        horizon_universe,
                        treatment_column,
                        matching_features,
                        specification,
                        horizon
                    )

                    diagnostics.update({

                        "threshold": threshold,

                        "event_type": event_type,

                        "event_side": event_side,

                        "specification": specification,

                        "horizon_candles": horizon,

                    })

                    all_diagnostics.append(diagnostics)

                    if not balance.empty:

                        balance["threshold"] = threshold
                        balance["event_type"] = event_type
                        balance["event_side"] = event_side

                        all_balance.append(balance)

                    if pairs.empty:
                        continue

                    evaluated = evaluate_pairs(
                        pairs,
                        horizon_outcomes,
                        threshold,
                        event_type,
                        event_side,
                        specification
                    )

                    if evaluated.empty:
                        continue

                    all_pair_details.append(evaluated)

                    summary = summarize_matched_results(
                        evaluated,
                        threshold,
                        event_type,
                        event_side,
                        horizon,
                        specification
                    )

                    if summary is not None:
                        all_summaries.append(summary)

    summary_df = pd.DataFrame(all_summaries)

    diagnostics_df = pd.DataFrame(all_diagnostics)

    pairs_df = (
        pd.concat(
            all_pair_details,
            ignore_index=True
        )
        if all_pair_details
        else pd.DataFrame()
    )

    balance_df = (
        pd.concat(
            all_balance,
            ignore_index=True
        )
        if all_balance
        else pd.DataFrame()
    )

    write_csv(
        summary_df,
        RESULT_DIR
        / f"v21_2_6_1_matched_summary_{threshold:03d}.csv"
    )

    write_csv(
        diagnostics_df,
        AUDIT_DIR
        / f"v21_2_6_1_matching_diagnostics_{threshold:03d}.csv"
    )

    write_csv(
        pairs_df,
        AUDIT_DIR
        / f"v21_2_6_1_matched_pairs_{threshold:03d}.csv"
    )

    write_csv(
        balance_df,
        AUDIT_DIR
        / f"v21_2_6_1_balance_diagnostics_{threshold:03d}.csv"
    )

    return {

        "threshold": threshold,

        "eligible_candles": len(universe),

        "valid_pre_contexts": int(
            universe["pre_context_valid"].sum()
        ),

        "outcome_rows": len(outcomes),

        "matched_summary_rows": len(summary_df),

        "diagnostic_rows": len(diagnostics_df),

        "matched_pair_rows": len(pairs_df),

        "balance_rows": len(balance_df),

        "summary": summary_df,

    }


# ============================================================
# MAIN
# ============================================================

def main():

    warnings.filterwarnings(
        "ignore",
        category=pd.errors.PerformanceWarning
    )

    make_directories()

    print("=" * 85)

    print(
        "ATLAS V21.2.6.1 — IMPROVED MATCHED-CONTROL ANALYSIS"
    )

    print("=" * 85)

    print("\nResearch question:")

    print(
        "Does interaction with a support/resistance region "
        "provide additional information about subsequent "
        "price behaviour beyond ordinary market conditions "
        "and candlestick characteristics?"
    )

    print("\nFrozen design:")

    print("1. Optimal 1:1 assignment without replacement.")

    print("2. Matching within the same time block.")

    print("3. Matching within the same uninterrupted market segment.")

    print(
        f"4. Maximum temporal separation: "
        f"{MAX_TEMPORAL_SEPARATION} candles."
    )

    print(
        "5. Non-overlapping future outcome windows within each pair."
    )

    print("6. Matching repeated separately for each horizon.")

    print("7. Covariate balance evaluated using SMD.")

    print(
        f"8. Maximum standardized matching distance: "
        f"{MAX_MATCH_DISTANCE}"
    )

    print(
        f"9. Block bootstrap repetitions: "
        f"{BOOTSTRAP_REPEATS:,}"
    )

    print(
        f"10. Minimum bootstrap blocks: "
        f"{MIN_BOOTSTRAP_BLOCKS}"
    )

    print(
        "11. Common treatment/control feature scaling."
    )

    print(
        "\nOutput directory: "
        f"{OUTPUT_DIR}"
    )

    feature_data, prior_features = load_features()

    results = []

    for threshold in THRESHOLDS:

        result = run_threshold(
            threshold,
            prior_features
        )

        results.append(result)

    nonempty_summaries = [
        result["summary"]
        for result in results
        if not result["summary"].empty
    ]

    combined = (
        pd.concat(
            nonempty_summaries,
            ignore_index=True
        )
        if nonempty_summaries
        else pd.DataFrame()
    )

    write_csv(
        combined,
        RESULT_DIR
        / "v21_2_6_1_matched_summary_ALL.csv"
    )

    manifest = {

        "version": "V21.2.6.1",

        "description": (
            "Horizon-specific optimal matched-control analysis "
            "of candle-level region interaction events."
        ),

        "thresholds": THRESHOLDS,

        "horizons": HORIZONS,

        "time_block_size": TIME_BLOCK_SIZE,

        "maximum_temporal_separation": MAX_TEMPORAL_SEPARATION,

        "maximum_match_distance": MAX_MATCH_DISTANCE,

        "matching_method": (
            "Optimal 1:1 linear assignment within time block "
            "and uninterrupted market segment, without replacement."
        ),

        "matching_distance_scaling": (
            "Treatment and control features are standardized "
            "using a common combined reference distribution."
        ),

        "outcome_window_rule": (
            "Treatment and control future outcome windows "
            "must not overlap within each matched pair."
        ),

        "atr_alignment": (
            "atr14_previous from target candle row, representing "
            "ATR through the preceding completed candle."
        ),

        "other_pre_event_features": (
            "Previous completed candle features shifted one row."
        ),

        "segment_alignment": (
            "Numeric equality between interaction_segment_id "
            "and pre_segment_id."
        ),

        "balance_method": (
            "Absolute standardized mean differences before and "
            "after matching."
        ),

        "bootstrap_method": (
            "Time-block cluster bootstrap; confidence intervals "
            "suppressed when fewer than the minimum number of "
            "independent blocks are available."
        ),

        "bootstrap_repetitions": BOOTSTRAP_REPEATS,

        "minimum_bootstrap_blocks": MIN_BOOTSTRAP_BLOCKS,

        "random_seed": RANDOM_SEED,

        "specifications": [
            "TOTAL_ASSOCIATION",
            "INCREMENTAL_INFORMATION",
            "STRICT_CONTROLS",
        ],

        "candidate_universe": (
            "Candles with an aligned region observation and "
            "valid preceding-candle context."
        ),

        "strict_control_definition": (
            "Controls exclude candles with any recorded region event."
        ),

        "directional_outcomes": (
            "From below: upward return and long excursions. "
            "From above: downward return and short excursions. "
            "From inside: no directional adjustment."
        ),

        "interpretation": (
            "Conditional observational associations. "
            "Not causal effects, trading signals, or evidence "
            "of profitability."
        ),

        "limitations": [
            "Historical validation period has already been examined.",
            "Event categories and thresholds are dependent.",
            "Different event analyses may reuse observations.",
            "Time-block bootstrap does not eliminate all temporal dependence.",
            "Matching balance must be inspected before interpreting outcomes.",
            "Incremental-information matching conditions on completed "
            "interaction-candle characteristics.",
            "No transaction costs or execution simulation are included.",
        ],

        "results": [

            {

                "threshold": result["threshold"],

                "eligible_candles": result["eligible_candles"],

                "valid_pre_contexts": result["valid_pre_contexts"],

                "outcome_rows": result["outcome_rows"],

                "matched_summary_rows": result["matched_summary_rows"],

                "diagnostic_rows": result["diagnostic_rows"],

                "matched_pair_rows": result["matched_pair_rows"],

                "balance_rows": result["balance_rows"],

            }

            for result in results

        ],

    }

    manifest_path = (
        MANIFEST_DIR
        / "v21_2_6_1_manifest.json"
    )

    with open(
        manifest_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4
        )

    print(
        f"\nSaved manifest: {manifest_path}"
    )

    print("\n" + "=" * 85)

    print("V21.2.6.1 COMPLETE")

    print("=" * 85)

    if not combined.empty:

        print(
            f"\nSummary rows: {len(combined):,}"
        )

        print("\nResults by specification:")

        print(
            combined.groupby(
                "specification"
            ).size().to_string()
        )

    print(
        "\nIMPORTANT: Do not interpret outcome differences "
        "until matching balance diagnostics have been inspected."
    )


if __name__ == "__main__":

    main()