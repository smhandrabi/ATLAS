from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V21.2.6
# MATCHED CONTROL ANALYSIS
# ============================================================

ROOT = Path("data/processed")

FEATURE_FILE = (
    ROOT
    / "v21/v21_1/features/XAUUSD_M5_candlestick_features.csv"
)

EVENT_DIR = ROOT / "v21/v21_2/interaction_events"

OUTCOME_DIR = ROOT / "v21/v21_2/forward_outcomes"

OUTPUT_DIR = ROOT / "v21/v21_2/matched_controls"

AUDIT_DIR = OUTPUT_DIR / "audits"
RESULT_DIR = OUTPUT_DIR / "results"
MANIFEST_DIR = OUTPUT_DIR / "manifests"

THRESHOLDS = [15, 25, 35]

HORIZONS = [3, 6, 12, 24]

TIME_BLOCK_SIZE = 1440

MATCH_RATIO = 1

MAX_MATCH_DISTANCE = 3.5

BOOTSTRAP_REPEATS = 2000

RANDOM_SEED = 21626

MIN_VALID_MATCHES = 5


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
# MATCHING FEATURES
# ============================================================

PRE_EVENT_FEATURES = [
    "atr14_previous",
    "directional_return_atr_2",
    "directional_return_atr_3",
    "directional_return_atr_5",
    "body_ratio",
    "range_atr",
    "relative_tick_volume",
]

CURRENT_CANDLE_FEATURES = [
    "interaction_body_ratio",
    "interaction_range_atr",
    "interaction_upper_wick_ratio",
    "interaction_lower_wick_ratio",
    "interaction_closing_position",
    "interaction_relative_tick_volume",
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

    print(
        f"Saved: {path}"
    )


def safe_float(value):

    try:

        value = float(value)

        if np.isfinite(value):
            return value

    except (TypeError, ValueError):

        pass

    return np.nan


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

    # The context for target candle t must come
    # exclusively from completed candle t-1.

    prior_columns = [
        "index",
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

    prior = df[prior_columns].copy()

    prior["target_index"] = (
        prior["index"] + 1
    )

    prior = prior.drop(
        columns=["index"]
    )

    prior = prior.rename(
        columns={
            "atr14_previous": "pre_atr14",
            "directional_return_atr_2": "pre_return_2",
            "directional_return_atr_3": "pre_return_3",
            "directional_return_atr_5": "pre_return_5",
            "body_ratio": "pre_body_ratio",
            "range_atr": "pre_range_atr",
            "relative_tick_volume": "pre_relative_tick_volume",
            "candle_direction": "pre_candle_direction",
            "segment_id": "pre_segment_id",
        }
    )

    print(
        f"Feature rows: {len(df):,}"
    )

    print(
        f"Feature time range: "
        f"{df['time'].min()} to {df['time'].max()}"
    )

    return df, prior


# ============================================================
# LOAD REGION-CANDLE EVENT UNIVERSE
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

    for column in EVENT_FLAG_COLUMNS:

        if column not in df.columns:

            raise ValueError(
                f"Missing event flag: {column}"
            )

        df[column] = boolean_series(
            df[column]
        )

    df["touch"] = boolean_series(
        df["touch"]
    )

    df["previous_close_below"] = boolean_series(
        df["previous_close_below"]
    )

    df["previous_close_above"] = boolean_series(
        df["previous_close_above"]
    )

    df["previous_close_inside"] = boolean_series(
        df["previous_close_inside"]
    )

    df["target_index"] = pd.to_numeric(
        df["target_index"],
        errors="raise"
    ).astype(np.int64)

    df["time_block"] = (
        df["target_index"] // TIME_BLOCK_SIZE
    )

    # Touch is classified by the position of the
    # previous close relative to the region.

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
# CREATE CANDLE-LEVEL EVENT LABELS
# ============================================================

def build_candle_universe(events, prior_features):

    print(
        "\nBuilding candle-level candidate universe..."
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
            "interaction_segment_id": first["interaction_segment_id"],
            "interaction_atr14": first["interaction_atr14"],
            "interaction_open": first["interaction_open"],
            "interaction_high": first["interaction_high"],
            "interaction_low": first["interaction_low"],
            "interaction_close": first["interaction_close"],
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
            "any_event": bool(group["any_event"].any()),
        }

        # All event categories are aggregated to one
        # candle-level binary label.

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

    return universe


# ============================================================
# LOAD AND DEDUPLICATE FORWARD OUTCOMES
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

    df["target_index"] = pd.to_numeric(
        df["target_index"],
        errors="raise"
    ).astype(np.int64)

    df["outcome_valid"] = boolean_series(
        df["outcome_valid"]
    )

    df["horizon_candles"] = pd.to_numeric(
        df["horizon_candles"],
        errors="raise"
    ).astype(int)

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

    # Forward returns are candle-level outcomes.
    # Multiple region rows for one candle must not
    # create multiple independent outcome observations.

    consistency = (
        df.groupby(
            ["target_index", "horizon_candles"]
        )[OUTCOME_COLUMNS]
        .nunique(dropna=False)
    )

    if (consistency > 1).any().any():

        raise ValueError(
            "Forward outcomes differ across regions "
            "for the same candle and horizon."
        )

    outcome = (
        df[required]
        .drop_duplicates(
            ["target_index", "horizon_candles"]
        )
        .copy()
    )

    print(
        f"Unique candle-horizon outcomes: "
        f"{len(outcome):,}"
    )

    return outcome


# ============================================================
# MATCHING FEATURE SPECIFICATIONS
# ============================================================

def get_matching_features(specification):

    base = [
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

    if specification == "TOTAL_ASSOCIATION":

        return base

    if specification == "INCREMENTAL_INFORMATION":

        additional = [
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

        return base + additional

    raise ValueError(
        f"Unknown matching specification: {specification}"
    )


# ============================================================
# PREPARE MATCHING MATRIX
# ============================================================

def prepare_matching_matrix(universe, columns):

    matrix = universe[columns].copy()

    matrix = matrix.apply(
        pd.to_numeric,
        errors="coerce"
    )

    medians = matrix.median()

    matrix = matrix.fillna(
        medians
    )

    matrix = matrix.replace(
        [np.inf, -np.inf],
        np.nan
    )

    matrix = matrix.fillna(
        medians
    )

    # Robust scaling using IQR.
    # Constant features are assigned a scale of one.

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

    return standardized.to_numpy(
        dtype=float
    )


# ============================================================
# MATCH ONE EVENT GROUP
# ============================================================

def match_event_group(
    universe,
    treatment_column,
    matching_features,
    specification
):

    treatment_mask = universe[
        treatment_column
    ].astype(bool)

    treatment = universe.loc[
        treatment_mask
    ].copy()

    control = universe.loc[
        ~treatment_mask
    ].copy()

    if specification == "STRICT_CONTROLS":

        control = control.loc[
            ~control["any_event"]
        ].copy()

    if treatment.empty or control.empty:

        return pd.DataFrame(), {
            "treatment_candidates": len(treatment),
            "control_candidates": len(control),
            "matched_pairs": 0,
            "unmatched_treatment": len(treatment),
        }

    combined = pd.concat(
        [treatment, control],
        ignore_index=True
    )

    matrix = prepare_matching_matrix(
        combined,
        matching_features
    )

    treatment_matrix = matrix[
        :len(treatment)
    ]

    control_matrix = matrix[
        len(treatment):
    ]

    treatment_blocks = (
        treatment["time_block"]
        .to_numpy()
    )

    control_blocks = (
        control["time_block"]
        .to_numpy()
    )

    used_controls = set()

    pairs = []

    # Deterministic ordering:
    # earliest treatment observations are matched first.

    treatment_order = np.argsort(
        treatment["target_index"].to_numpy()
    )

    for treatment_position in treatment_order:

        block = treatment_blocks[
            treatment_position
        ]

        eligible = np.where(
            control_blocks == block
        )[0]

        if len(eligible) == 0:

            continue

        available = np.array(
            [
                position
                for position in eligible
                if position not in used_controls
            ],
            dtype=int
        )

        if len(available) == 0:

            continue

        differences = (
            control_matrix[available]
            - treatment_matrix[
                treatment_position
            ]
        )

        distances = np.sqrt(
            np.mean(
                differences ** 2,
                axis=1
            )
        )

        nearest_position = int(
            np.argmin(distances)
        )

        distance = float(
            distances[nearest_position]
        )

        if distance > MAX_MATCH_DISTANCE:

            continue

        control_position = int(
            available[nearest_position]
        )

        used_controls.add(
            control_position
        )

        treatment_row = treatment.iloc[
            treatment_position
        ]

        control_row = control.iloc[
            control_position
        ]

        pairs.append({

            "treatment_index": int(
                treatment_row["target_index"]
            ),

            "control_index": int(
                control_row["target_index"]
            ),

            "time_block": int(block),

            "match_distance": distance,

            "treatment_time": treatment_row["time"],

            "control_time": control_row["time"],

        })

    pairs = pd.DataFrame(pairs)

    diagnostics = {

        "treatment_candidates": len(treatment),

        "control_candidates": len(control),

        "matched_pairs": len(pairs),

        "unmatched_treatment": (
            len(treatment) - len(pairs)
        ),

        "matching_rate": (
            len(pairs) / len(treatment)
            if len(treatment)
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

        "unique_time_blocks_matched": (
            pairs["time_block"].nunique()
            if len(pairs)
            else 0
        ),

    }

    return pairs, diagnostics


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

    blocks = np.asarray(
        blocks
    )

    valid = (
        np.isfinite(values)
        & pd.notna(blocks)
    )

    values = values[valid]
    blocks = blocks[valid]

    if len(values) < MIN_VALID_MATCHES:

        return {
            "bootstrap_ci_lower": np.nan,
            "bootstrap_ci_upper": np.nan,
            "bootstrap_se": np.nan,
        }

    unique_blocks = np.unique(
        blocks
    )

    if len(unique_blocks) < 2:

        return {
            "bootstrap_ci_lower": np.nan,
            "bootstrap_ci_upper": np.nan,
            "bootstrap_se": np.nan,
        }

    grouped = {

        block: values[blocks == block]

        for block in unique_blocks

    }

    rng = np.random.default_rng(
        seed
    )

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
        on="treatment_index",
        how="left"
    )

    result = result.merge(
        control_outcomes,
        on=[
            "control_index",
            "horizon_candles",
        ],
        how="left"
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

    result["threshold"] = threshold

    result["event_type"] = event_type

    result["event_side"] = event_side

    result["specification"] = specification

    return result


# ============================================================
# SUMMARIZE MATCHED RESULTS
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

    bootstrap = block_bootstrap_ci(
        return_diff.to_numpy(),
        blocks.to_numpy(),
        BOOTSTRAP_REPEATS,
        RANDOM_SEED + threshold + horizon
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

    treatment_positive_rate = (
        treatment_positive.mean()
    )

    control_positive_rate = (
        control_positive.mean()
    )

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

        "mean_match_distance": pairs[
            "match_distance"
        ].mean(),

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
            treatment_positive_rate
        ),

        "control_positive_rate": (
            control_positive_rate
        ),

        "positive_rate_difference": (
            treatment_positive_rate
            - control_positive_rate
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

    }

    return row


# ============================================================
# RUN ONE THRESHOLD
# ============================================================

def run_threshold(
    threshold,
    prior_features,
    feature_data
):

    print("\n" + "=" * 80)

    print(
        f"V21.2.6 — THRESHOLD {threshold / 100:.2f} ATR"
    )

    print("=" * 80)

    events = load_event_universe(
        threshold
    )

    universe = build_candle_universe(
        events,
        prior_features
    )

    outcomes = load_forward_outcomes(
        threshold
    )

    # Join outcomes to candle-level universe.
    # The candidate universe remains limited to
    # candles with an available region observation.

    candidate_indices = set(
        universe["target_index"]
    )

    outcomes = outcomes.loc[
        outcomes["target_index"].isin(
            candidate_indices
        )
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

    specifications = [
        "TOTAL_ASSOCIATION",
        "INCREMENTAL_INFORMATION",
        "STRICT_CONTROLS",
    ]

    for specification in specifications:

        matching_features = get_matching_features(
            "TOTAL_ASSOCIATION"
            if specification == "STRICT_CONTROLS"
            else specification
        )

        print(
            f"\nMatching specification: {specification}"
        )

        for event_type, sides in EVENT_DEFINITIONS.items():

            for event_side in sides:

                treatment_column = (
                    f"{event_type}_{event_side}"
                )

                pairs, diagnostics = match_event_group(
                    universe,
                    treatment_column,
                    matching_features,
                    specification
                )

                diagnostics.update({

                    "threshold": threshold,

                    "event_type": event_type,

                    "event_side": event_side,

                    "specification": specification,

                })

                all_diagnostics.append(
                    diagnostics
                )

                if pairs.empty:

                    continue

                for horizon in HORIZONS:

                    horizon_outcomes = outcomes.loc[
                        outcomes["horizon_candles"]
                        == horizon
                    ].copy()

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

                    all_pair_details.append(
                        evaluated
                    )

                    summary = summarize_matched_results(
                        evaluated,
                        threshold,
                        event_type,
                        event_side,
                        horizon,
                        specification
                    )

                    if summary is not None:

                        all_summaries.append(
                            summary
                        )

    summary_df = pd.DataFrame(
        all_summaries
    )

    diagnostics_df = pd.DataFrame(
        all_diagnostics
    )

    pairs_df = (
        pd.concat(
            all_pair_details,
            ignore_index=True
        )
        if all_pair_details
        else pd.DataFrame()
    )

    write_csv(
        summary_df,
        RESULT_DIR
        / f"v21_2_6_matched_summary_{threshold:03d}.csv"
    )

    write_csv(
        diagnostics_df,
        AUDIT_DIR
        / f"v21_2_6_matching_diagnostics_{threshold:03d}.csv"
    )

    write_csv(
        pairs_df,
        AUDIT_DIR
        / f"v21_2_6_matched_pairs_{threshold:03d}.csv"
    )

    return {

        "threshold": threshold,

        "eligible_candles": len(universe),

        "outcome_rows": len(outcomes),

        "matched_summary_rows": len(summary_df),

        "diagnostic_rows": len(diagnostics_df),

        "matched_pair_rows": len(pairs_df),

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

    print("=" * 80)

    print(
        "ATLAS V21.2.6 — MATCHED CONTROL ANALYSIS"
    )

    print("=" * 80)

    print(
        "\nResearch question:"
    )

    print(
        "Does interaction with a support/resistance region "
        "provide information about subsequent price behaviour "
        "beyond ordinary market conditions and candle behaviour?"
    )

    print(
        "\nMatching:"
    )

    print(
        "1:1 nearest-neighbour matching without replacement "
        "within 1440-candle time blocks."
    )

    print(
        f"Maximum standardized distance: {MAX_MATCH_DISTANCE}"
    )

    print(
        f"Block bootstrap repetitions: {BOOTSTRAP_REPEATS:,}"
    )

    feature_data, prior_features = load_features()

    results = []

    for threshold in THRESHOLDS:

        result = run_threshold(
            threshold,
            prior_features,
            feature_data
        )

        results.append(result)

    combined = pd.concat(
        [
            result["summary"]
            for result in results
            if not result["summary"].empty
        ],
        ignore_index=True
    ) if any(
        not result["summary"].empty
        for result in results
    ) else pd.DataFrame()

    write_csv(
        combined,
        RESULT_DIR
        / "v21_2_6_matched_summary_ALL.csv"
    )

    manifest = {

        "version": "V21.2.6",

        "description": (
            "Candle-level matched control analysis "
            "of region interaction events."
        ),

        "thresholds": THRESHOLDS,

        "horizons": HORIZONS,

        "time_block_size": TIME_BLOCK_SIZE,

        "matching_ratio": MATCH_RATIO,

        "matching_method": (
            "Greedy 1:1 nearest-neighbour matching "
            "without replacement within time blocks."
        ),

        "maximum_match_distance": MAX_MATCH_DISTANCE,

        "bootstrap_repetitions": BOOTSTRAP_REPEATS,

        "random_seed": RANDOM_SEED,

        "specifications": [

            "TOTAL_ASSOCIATION",

            "INCREMENTAL_INFORMATION",

            "STRICT_CONTROLS",

        ],

        "candidate_universe": (
            "Candles with at least one aligned region observation."
        ),

        "outcome_start": (
            "First future candle after interaction candle."
        ),

        "interpretation": (
            "Conditional observational associations. "
            "Not causal effects or evidence of profitability."
        ),

        "results": [

            {

                "threshold": result["threshold"],

                "eligible_candles": result["eligible_candles"],

                "outcome_rows": result["outcome_rows"],

                "matched_summary_rows": result[
                    "matched_summary_rows"
                ],

                "diagnostic_rows": result[
                    "diagnostic_rows"
                ],

                "matched_pair_rows": result[
                    "matched_pair_rows"
                ],

            }

            for result in results

        ],

    }

    manifest_path = (
        MANIFEST_DIR
        / "v21_2_6_manifest.json"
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

    print("\n" + "=" * 80)

    print(
        "V21.2.6 COMPLETE"
    )

    print("=" * 80)

    if not combined.empty:

        print(
            f"\nSummary rows: {len(combined):,}"
        )

        print(
            "\nResults by specification:"
        )

        print(
            combined.groupby(
                "specification"
            ).size().to_string()
        )

    print(
        "\nNext step: inspect matching diagnostics "
        "before interpreting outcome differences."
    )


if __name__ == "__main__":

    main()