from pathlib import Path
from datetime import datetime, timezone
import json
import warnings

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V21.3.7
# HIGHER-TIMEFRAME CONTEXT ANALYSIS
# ============================================================

FEATURE_FILE = (
    Path("data/processed/v21/v21_3/features")
    / "XAUUSD_M5_contextual_features.csv"
)

MATCHED_PAIR_DIR = (
    Path("data/processed/v21/v21_2")
    / "matched_controls_v21_2_6_1/audits"
)

OUTPUT_ROOT = (
    Path("data/processed/v21/v21_3")
    / "higher_timeframe_context"
)

RESULT_DIR = OUTPUT_ROOT / "results"
AUDIT_DIR = OUTPUT_ROOT / "audits"
PAIR_DIR = AUDIT_DIR / "analysed_pairs"
MANIFEST_DIR = OUTPUT_ROOT / "manifests"


# ============================================================
# FROZEN RESEARCH PARAMETERS
# ============================================================

THRESHOLDS = [25, 35]

EVENT_TYPE = "APPROACH_050"
EVENT_SIDE = "FROM_BELOW"
SPECIFICATION = "TOTAL_ASSOCIATION"

HORIZONS = [3, 6]

PRIMARY_THRESHOLD = 35
PRIMARY_HORIZON = 3

BOOTSTRAP_REPETITIONS = 10_000
RANDOM_SEED = 2_137_001

MIN_REGIME_PAIRS = 10
MIN_BOOTSTRAP_BLOCKS = 10

PRIMARY_SAMPLE = "SAME_REGIME"

SENSITIVITY_SAMPLE = (
    "ALL_PAIRS_BY_TREATMENT_REGIME"
)

OUTCOME_COLUMN = "difference_forward_return_atr"

DIRECTION_ORDER = [
    "Bullish",
    "Bearish",
    "Neutral",
]

VOLATILITY_ORDER = [
    "Q1_Low",
    "Q2_Lower_Middle",
    "Q3_Upper_Middle",
    "Q4_High",
]

ANATOMY_ORDER = [
    "Upper_Wick_Dominant",
    "Lower_Wick_Dominant",
    "Strong_Body",
    "Small_Body",
    "Balanced",
]

AGREEMENT_ORDER = [
    "Aligned_Bullish",
    "Aligned_Bearish",
    "Mixed",
    "Neutral",
]


# ============================================================
# CONTEXT DIMENSIONS
# ============================================================

DIMENSIONS = {
    "M15_DIRECTION": {
        "column": "treatment_m15_direction",
        "control_column": "control_m15_direction",
        "order": DIRECTION_ORDER,
        "description": "Completed M15 candle direction.",
    },
    "H1_DIRECTION": {
        "column": "treatment_h1_direction",
        "control_column": "control_h1_direction",
        "order": DIRECTION_ORDER,
        "description": "Completed H1 candle direction.",
    },
    "M15_VOLATILITY": {
        "column": "treatment_m15_volatility",
        "control_column": "control_m15_volatility",
        "order": VOLATILITY_ORDER,
        "description": "Causal M15 volatility regime.",
    },
    "H1_VOLATILITY": {
        "column": "treatment_h1_volatility",
        "control_column": "control_h1_volatility",
        "order": VOLATILITY_ORDER,
        "description": "Causal H1 volatility regime.",
    },
    "M15_ANATOMY": {
        "column": "treatment_m15_anatomy",
        "control_column": "control_m15_anatomy",
        "order": ANATOMY_ORDER,
        "description": "Completed M15 candle anatomy.",
    },
    "H1_ANATOMY": {
        "column": "treatment_h1_anatomy",
        "control_column": "control_h1_anatomy",
        "order": ANATOMY_ORDER,
        "description": "Completed H1 candle anatomy.",
    },
    "MTF_AGREEMENT": {
        "column": "treatment_mtf_agreement",
        "control_column": "control_mtf_agreement",
        "order": AGREEMENT_ORDER,
        "description": (
            "Agreement between pre-interaction M5 direction "
            "and completed M15/H1 directions."
        ),
    },
}

DIMENSION_NAMES = list(DIMENSIONS.keys())


# ============================================================
# REQUIRED COLUMNS
# ============================================================

REQUIRED_FEATURE_COLUMNS = [
    "time",

    "m15_completed_at",
    "m15_age_minutes",
    "m15_context_available",
    "m15_candle_direction",
    "m15_volatility_regime",
    "m15_body_ratio",
    "m15_upper_wick_ratio",
    "m15_lower_wick_ratio",
    "m15_strong_body",
    "m15_small_body",

    "h1_completed_at",
    "h1_age_minutes",
    "h1_context_available",
    "h1_candle_direction",
    "h1_volatility_regime",
    "h1_body_ratio",
    "h1_upper_wick_ratio",
    "h1_lower_wick_ratio",
    "h1_strong_body",
    "h1_small_body",

    "pre_m5_directional_return_atr_5",
]

REQUIRED_PAIR_COLUMNS = [
    "treatment_index",
    "control_index",
    "treatment_time",
    "control_time",
    "time_block",
    "segment_id",
    "horizon_candles",
    "valid_pair",
    OUTCOME_COLUMN,
    "event_type",
    "event_side",
    "specification",
    "threshold",
]


# ============================================================
# DIRECTORY CREATION
# ============================================================

for directory in [
    RESULT_DIR,
    AUDIT_DIR,
    PAIR_DIR,
    MANIFEST_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# GENERAL UTILITIES
# ============================================================

def print_header(title):

    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def json_safe(value):

    if isinstance(value, np.generic):
        return json_safe(value.item())

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()

    if value is pd.NA:
        return None

    if isinstance(value, dict):
        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            json_safe(item)
            for item in value
        ]

    return value


def holm_adjust(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    adjusted = np.full(
        len(p_values),
        np.nan,
        dtype=float,
    )

    valid_positions = np.where(
        np.isfinite(p_values)
    )[0]

    if len(valid_positions) == 0:
        return adjusted

    valid_p = p_values[valid_positions]

    order = np.argsort(valid_p)

    sorted_p = valid_p[order]

    m = len(sorted_p)

    adjusted_sorted = np.empty(
        m,
        dtype=float,
    )

    running_max = 0.0

    for rank, p_value in enumerate(sorted_p):

        candidate = (
            (m - rank) * p_value
        )

        running_max = max(
            running_max,
            candidate,
        )

        adjusted_sorted[rank] = min(
            running_max,
            1.0,
        )

    adjusted_valid = np.empty(
        m,
        dtype=float,
    )

    adjusted_valid[order] = adjusted_sorted

    adjusted[valid_positions] = adjusted_valid

    return adjusted


def safe_mean(values):

    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return np.nan

    return float(np.mean(values))


def safe_median(values):

    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return np.nan

    return float(np.median(values))


def percentile_interval(values):

    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return np.nan, np.nan

    lower, upper = np.percentile(
        values,
        [2.5, 97.5],
    )

    return float(lower), float(upper)


def parse_boolean_series(series):

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    normalized = (
        series.astype(str)
        .str.strip()
        .str.lower()
    )

    return normalized.isin([
        "true",
        "1",
        "yes",
        "t",
    ])


def validate_integer_column(
    series,
    column_name,
):

    numeric = pd.to_numeric(
        series,
        errors="coerce",
    )

    values = numeric.to_numpy(
        dtype=float,
    )

    if not np.isfinite(values).all():

        raise ValueError(
            f"{column_name} contains missing or non-finite values."
        )

    if not np.equal(
        values,
        np.floor(values),
    ).all():

        raise ValueError(
            f"{column_name} contains non-integer values."
        )

    return numeric.astype("int64")


# ============================================================
# CONTEXT CLASSIFICATION
# ============================================================

def classify_anatomy(
    body_ratio,
    upper_wick_ratio,
    lower_wick_ratio,
    strong_body,
    small_body,
):

    body_ratio = pd.to_numeric(
        body_ratio,
        errors="coerce",
    )

    upper = pd.to_numeric(
        upper_wick_ratio,
        errors="coerce",
    )

    lower = pd.to_numeric(
        lower_wick_ratio,
        errors="coerce",
    )

    strong = parse_boolean_series(
        strong_body
    )

    small = parse_boolean_series(
        small_body
    )

    result = pd.Series(
        "Unavailable",
        index=body_ratio.index,
        dtype=object,
    )

    valid = (
        body_ratio.notna()
        & upper.notna()
        & lower.notna()
        & np.isfinite(body_ratio)
        & np.isfinite(upper)
        & np.isfinite(lower)
    )

    # Wick dominance takes precedence over body categories.
    upper_dominant = (
        valid
        & (upper >= 0.50)
        & (upper >= lower)
    )

    lower_dominant = (
        valid
        & (lower >= 0.50)
        & (lower > upper)
    )

    result.loc[upper_dominant] = (
        "Upper_Wick_Dominant"
    )

    result.loc[lower_dominant] = (
        "Lower_Wick_Dominant"
    )

    remaining = (
        valid
        & ~upper_dominant
        & ~lower_dominant
    )

    result.loc[
        remaining & strong
    ] = "Strong_Body"

    result.loc[
        remaining & ~strong & small
    ] = "Small_Body"

    result.loc[
        remaining & ~strong & ~small
    ] = "Balanced"

    return result


def classify_m5_direction(values):

    numeric = pd.to_numeric(
        values,
        errors="coerce",
    )

    result = pd.Series(
        "Unavailable",
        index=values.index,
        dtype=object,
    )

    valid = (
        numeric.notna()
        & np.isfinite(numeric)
    )

    result.loc[
        valid & (numeric > 0)
    ] = "Bullish"

    result.loc[
        valid & (numeric < 0)
    ] = "Bearish"

    result.loc[
        valid & (numeric == 0)
    ] = "Neutral"

    return result


def classify_mtf_agreement(
    m5_direction,
    m15_direction,
    h1_direction,
):

    result = pd.Series(
        "Unavailable",
        index=m5_direction.index,
        dtype=object,
    )

    valid = (
        m5_direction.isin(DIRECTION_ORDER)
        & m15_direction.isin(DIRECTION_ORDER)
        & h1_direction.isin(DIRECTION_ORDER)
    )

    all_bullish = (
        (m5_direction == "Bullish")
        & (m15_direction == "Bullish")
        & (h1_direction == "Bullish")
    )

    all_bearish = (
        (m5_direction == "Bearish")
        & (m15_direction == "Bearish")
        & (h1_direction == "Bearish")
    )

    all_neutral = (
        (m5_direction == "Neutral")
        & (m15_direction == "Neutral")
        & (h1_direction == "Neutral")
    )

    result.loc[
        valid & all_bullish
    ] = "Aligned_Bullish"

    result.loc[
        valid & all_bearish
    ] = "Aligned_Bearish"

    result.loc[
        valid & all_neutral
    ] = "Neutral"

    result.loc[
        valid
        & ~all_bullish
        & ~all_bearish
        & ~all_neutral
    ] = "Mixed"

    return result


# ============================================================
# INPUT LOADING
# ============================================================

def load_features():

    print_header(
        "LOADING HIGHER-TIMEFRAME FEATURES"
    )

    if not FEATURE_FILE.exists():

        raise FileNotFoundError(
            f"Feature file not found: {FEATURE_FILE}"
        )

    features = pd.read_csv(
        FEATURE_FILE,
        usecols=REQUIRED_FEATURE_COLUMNS,
        low_memory=False,
    )

    print("Rows:", len(features))

    print("Columns loaded:", len(features.columns))

    if len(features) == 0:

        raise ValueError(
            "Feature file is empty."
        )

    features["time"] = pd.to_datetime(
        features["time"],
        utc=True,
        errors="coerce",
    )

    if features["time"].isna().any():

        raise ValueError(
            "Invalid M5 timestamps."
        )

    if not features["time"].is_monotonic_increasing:

        raise ValueError(
            "M5 timestamps are not chronological."
        )

    if features["time"].duplicated().any():

        raise ValueError(
            "Duplicate M5 timestamps detected."
        )

    # --------------------------------------------------------
    # COMPLETED-TIME VALIDATION
    # --------------------------------------------------------

    for timeframe in ["m15", "h1"]:

        completed_column = (
            f"{timeframe}_completed_at"
        )

        age_column = (
            f"{timeframe}_age_minutes"
        )

        available_column = (
            f"{timeframe}_context_available"
        )

        features[completed_column] = pd.to_datetime(
            features[completed_column],
            utc=True,
            errors="coerce",
        )

        features[age_column] = pd.to_numeric(
            features[age_column],
            errors="coerce",
        )

        features[available_column] = parse_boolean_series(
            features[available_column]
        )

        available = features[available_column]

        if features.loc[
            available,
            completed_column
        ].isna().any():

            raise ValueError(
                f"{timeframe} available context has missing completion timestamps."
            )

        if features.loc[
            available,
            age_column
        ].isna().any():

            raise ValueError(
                f"{timeframe} available context has missing age values."
            )

        future_completion = (
            features[completed_column]
            > features["time"]
        )

        if (
            available
            & future_completion
        ).any():

            raise ValueError(
                f"{timeframe} future-completion leakage detected."
            )

        invalid_age = (
            features[age_column] < 0
        )

        if (
            available
            & invalid_age
        ).any():

            raise ValueError(
                f"{timeframe} negative context age detected."
            )

        maximum_age = (
            20
            if timeframe == "m15"
            else 65
        )

        excessive_age = (
            features[age_column]
            > maximum_age
        )

        if (
            available
            & excessive_age
        ).any():

            raise ValueError(
                f"{timeframe} context exceeds permitted age."
            )

    # --------------------------------------------------------
    # NORMALIZE DIRECTION LABELS
    # --------------------------------------------------------

    for timeframe in ["m15", "h1"]:

        direction_column = (
            f"{timeframe}_candle_direction"
        )

        features[direction_column] = (
            features[direction_column]
            .fillna("Unavailable")
            .astype(str)
            .str.strip()
        )

        features.loc[
            ~features[
                direction_column
            ].isin(DIRECTION_ORDER),
            direction_column,
        ] = "Unavailable"

        available_column = (
            f"{timeframe}_context_available"
        )

        features.loc[
            ~features[available_column],
            direction_column,
        ] = "Unavailable"

    # --------------------------------------------------------
    # NORMALIZE VOLATILITY LABELS
    # --------------------------------------------------------

    for timeframe in ["m15", "h1"]:

        column = (
            f"{timeframe}_volatility_regime"
        )

        features[column] = (
            features[column]
            .fillna("Unavailable")
            .astype(str)
            .str.strip()
        )

        features.loc[
            ~features[column].isin(VOLATILITY_ORDER),
            column,
        ] = "Unavailable"

        available_column = (
            f"{timeframe}_context_available"
        )

        features.loc[
            ~features[available_column],
            column,
        ] = "Unavailable"

    # --------------------------------------------------------
    # CANDLE ANATOMY
    # --------------------------------------------------------

    for timeframe in ["m15", "h1"]:

        anatomy_column = (
            f"{timeframe}_anatomy"
        )

        features[anatomy_column] = classify_anatomy(
            features[f"{timeframe}_body_ratio"],
            features[f"{timeframe}_upper_wick_ratio"],
            features[f"{timeframe}_lower_wick_ratio"],
            features[f"{timeframe}_strong_body"],
            features[f"{timeframe}_small_body"],
        )

        available_column = (
            f"{timeframe}_context_available"
        )

        features.loc[
            ~features[available_column],
            anatomy_column,
        ] = "Unavailable"

    # --------------------------------------------------------
    # M5 PRE-INTERACTION DIRECTION
    # --------------------------------------------------------

    features["pre_m5_direction"] = classify_m5_direction(
        features["pre_m5_directional_return_atr_5"]
    )

    # --------------------------------------------------------
    # THREE-TIMEFRAME AGREEMENT
    # --------------------------------------------------------

    features["mtf_agreement"] = classify_mtf_agreement(
        features["pre_m5_direction"],
        features["m15_candle_direction"],
        features["h1_candle_direction"],
    )

    print(
        "\nM15/H1 completion timestamp validation: PASSED"
    )

    print(
        "M15/H1 maximum context-age validation: PASSED"
    )

    print("\nContext availability:")

    for timeframe in ["m15", "h1"]:

        print(
            timeframe.upper(),
            int(
                features[
                    f"{timeframe}_context_available"
                ].sum()
            ),
            "/",
            len(features),
        )

    print("\nContext category counts:")

    for column in [
        "m15_candle_direction",
        "h1_candle_direction",
        "m15_volatility_regime",
        "h1_volatility_regime",
        "m15_anatomy",
        "h1_anatomy",
        "mtf_agreement",
    ]:

        print(f"\n{column}")

        print(
            features[column]
            .value_counts(dropna=False)
            .to_string()
        )

    return features


def load_matched_pairs(threshold):

    path = (
        MATCHED_PAIR_DIR
        / f"v21_2_6_1_matched_pairs_{threshold:03d}.csv"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Matched-pair file not found: {path}"
        )

    pairs = pd.read_csv(
        path,
        low_memory=False,
    )

    missing = [
        column
        for column in REQUIRED_PAIR_COLUMNS
        if column not in pairs.columns
    ]

    if missing:

        raise ValueError(
            f"Missing matched-pair columns: {missing}"
        )

    return pairs


# ============================================================
# MATCHED PAIR PREPARATION
# ============================================================

def prepare_pairs(
    pairs,
    features,
    threshold,
):

    print_header(
        f"PREPARING MATCHED PAIRS | THRESHOLD {threshold}"
    )

    pairs = pairs.copy()

    original_count = len(pairs)

    pairs = pairs[
        (pairs["event_type"] == EVENT_TYPE)
        & (pairs["event_side"] == EVENT_SIDE)
        & (pairs["specification"] == SPECIFICATION)
    ].copy()

    pairs["threshold"] = pd.to_numeric(
        pairs["threshold"],
        errors="coerce",
    )

    pairs["horizon_candles"] = pd.to_numeric(
        pairs["horizon_candles"],
        errors="coerce",
    )

    pairs["valid_pair"] = parse_boolean_series(
        pairs["valid_pair"]
    )

    pairs = pairs[
        (pairs["threshold"] == threshold)
        & (pairs["horizon_candles"].isin(HORIZONS))
        & pairs["valid_pair"]
    ].copy()

    print("Original matched rows:", original_count)

    print("Focal valid matched rows:", len(pairs))

    integer_columns = [
        "treatment_index",
        "control_index",
        "time_block",
        "segment_id",
        "horizon_candles",
        "threshold",
    ]

    for column in integer_columns:

        pairs[column] = validate_integer_column(
            pairs[column],
            column,
        )

    pairs[OUTCOME_COLUMN] = pd.to_numeric(
        pairs[OUTCOME_COLUMN],
        errors="coerce",
    )

    pairs = pairs.dropna(
        subset=[
            OUTCOME_COLUMN,
            "treatment_time",
            "control_time",
        ]
    ).copy()

    pairs = pairs[
        np.isfinite(
            pairs[OUTCOME_COLUMN].to_numpy(
                dtype=float
            )
        )
    ].copy()

    pairs = pairs.reset_index(
        drop=True
    )

    if len(pairs) == 0:

        raise ValueError(
            "No valid focal matched pairs remain."
        )

    treatment_indices = pairs[
        "treatment_index"
    ].to_numpy(
        dtype=np.int64
    )

    control_indices = pairs[
        "control_index"
    ].to_numpy(
        dtype=np.int64
    )

    if (
        treatment_indices.min() < 0
        or control_indices.min() < 0
        or treatment_indices.max() >= len(features)
        or control_indices.max() >= len(features)
    ):

        raise IndexError(
            "Matched-pair index exceeds feature-file bounds."
        )

    # --------------------------------------------------------
    # TIMESTAMP MAPPING AUDIT
    # --------------------------------------------------------

    feature_times = features["time"]

    treatment_times = feature_times.iloc[
        treatment_indices
    ].reset_index(drop=True)

    control_times = feature_times.iloc[
        control_indices
    ].reset_index(drop=True)

    pairs["verified_treatment_time"] = treatment_times

    pairs["verified_control_time"] = control_times

    stored_treatment_time = pd.to_datetime(
        pairs["treatment_time"],
        utc=True,
        errors="coerce",
    )

    stored_control_time = pd.to_datetime(
        pairs["control_time"],
        utc=True,
        errors="coerce",
    )

    if not (
        stored_treatment_time
        == pairs["verified_treatment_time"]
    ).all():

        raise ValueError(
            "Treatment index-to-timestamp mapping failed."
        )

    if not (
        stored_control_time
        == pairs["verified_control_time"]
    ).all():

        raise ValueError(
            "Control index-to-timestamp mapping failed."
        )

    # --------------------------------------------------------
    # ATTACH CONTEXT FOR BOTH OBSERVATIONS
    # --------------------------------------------------------

    feature_column_mapping = {
        "M15_DIRECTION": "m15_candle_direction",
        "H1_DIRECTION": "h1_candle_direction",
        "M15_VOLATILITY": "m15_volatility_regime",
        "H1_VOLATILITY": "h1_volatility_regime",
        "M15_ANATOMY": "m15_anatomy",
        "H1_ANATOMY": "h1_anatomy",
        "MTF_AGREEMENT": "mtf_agreement",
    }

    for dimension_name, specification in DIMENSIONS.items():

        column = specification["column"]

        control_column = specification["control_column"]

        feature_column = feature_column_mapping[
            dimension_name
        ]

        context_values = features[
            feature_column
        ].to_numpy(
            dtype=object
        )

        pairs[column] = context_values[
            treatment_indices
        ]

        pairs[control_column] = context_values[
            control_indices
        ]

        pairs[f"{dimension_name.lower()}_same_regime"] = (
            pairs[column]
            == pairs[control_column]
        )

        pairs[f"{dimension_name.lower()}_treatment_available"] = (
            pairs[column].isin(
                specification["order"]
            )
        )

        pairs[f"{dimension_name.lower()}_control_available"] = (
            pairs[control_column].isin(
                specification["order"]
            )
        )

    print(
        "\nTreatment and control timestamp mappings: PASSED"
    )

    return pairs


# ============================================================
# BLOCK BOOTSTRAP ENGINE
# ============================================================

def build_bootstrap_matrix(
    data,
    regime_column,
    outcome_column,
    regime_order,
):

    block_ids = np.sort(
        data["time_block"].unique()
    )

    present_regimes = set(
        data[regime_column].unique()
    )

    regimes = [
        regime
        for regime in regime_order
        if regime in present_regimes
    ]

    if (
        len(block_ids) == 0
        or len(regimes) == 0
    ):

        return None

    block_position = {
        block_id: position
        for position, block_id in enumerate(block_ids)
    }

    regime_position = {
        regime: position
        for position, regime in enumerate(regimes)
    }

    sums = np.zeros(
        (len(block_ids), len(regimes)),
        dtype=float,
    )

    counts = np.zeros(
        (len(block_ids), len(regimes)),
        dtype=float,
    )

    for row in data[
        [
            "time_block",
            regime_column,
            outcome_column,
        ]
    ].itertuples(index=False):

        block_id, regime, outcome = row

        block_idx = block_position[block_id]

        regime_idx = regime_position[regime]

        sums[block_idx, regime_idx] += float(outcome)

        counts[block_idx, regime_idx] += 1.0

    return {
        "block_ids": block_ids,
        "regimes": regimes,
        "sums": sums,
        "counts": counts,
    }


def run_block_bootstrap(
    data,
    regime_column,
    outcome_column,
    regime_order,
    repetitions,
    seed,
):

    matrix = build_bootstrap_matrix(
        data,
        regime_column,
        outcome_column,
        regime_order,
    )

    if matrix is None:
        return None

    block_ids = matrix["block_ids"]

    regimes = matrix["regimes"]

    sums = matrix["sums"]

    counts = matrix["counts"]

    n_blocks = len(block_ids)

    if n_blocks < MIN_BOOTSTRAP_BLOCKS:
        return None

    rng = np.random.default_rng(seed)

    weights = rng.multinomial(
        n_blocks,
        np.full(
            n_blocks,
            1.0 / n_blocks,
        ),
        size=repetitions,
    ).astype(float)

    bootstrap_sums = weights @ sums

    bootstrap_counts = weights @ counts

    with np.errstate(
        divide="ignore",
        invalid="ignore",
    ):

        bootstrap_means = (
            bootstrap_sums / bootstrap_counts
        )

    observed_means = {}

    bootstrap_means_by_regime = {}

    for position, regime in enumerate(regimes):

        total_count = counts[:, position].sum()

        total_sum = sums[:, position].sum()

        observed_means[regime] = (
            total_sum / total_count
        )

        bootstrap_means_by_regime[regime] = (
            bootstrap_means[:, position]
        )

    return {
        "block_ids": block_ids,
        "regimes": regimes,
        "observed_means": observed_means,
        "bootstrap_means": bootstrap_means_by_regime,
        "n_blocks": n_blocks,
    }


def bootstrap_mean_summary(bootstrap_values):

    bootstrap_values = np.asarray(
        bootstrap_values,
        dtype=float,
    )

    bootstrap_values = bootstrap_values[
        np.isfinite(bootstrap_values)
    ]

    if len(bootstrap_values) == 0:

        return {
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "bootstrap_valid": 0,
        }

    lower, upper = percentile_interval(
        bootstrap_values
    )

    return {
        "ci_lower": lower,
        "ci_upper": upper,
        "bootstrap_valid": len(bootstrap_values),
    }


def bootstrap_contrast_summary(
    observed_contrast,
    bootstrap_contrast,
):

    bootstrap_contrast = np.asarray(
        bootstrap_contrast,
        dtype=float,
    )

    bootstrap_contrast = bootstrap_contrast[
        np.isfinite(bootstrap_contrast)
    ]

    if len(bootstrap_contrast) == 0:

        return {
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "p_value": np.nan,
            "bootstrap_valid": 0,
        }

    lower, upper = percentile_interval(
        bootstrap_contrast
    )

    centered_deviations = (
        bootstrap_contrast - observed_contrast
    )

    extreme_count = np.sum(
        np.abs(centered_deviations)
        >= abs(observed_contrast)
    )

    p_value = (
        extreme_count + 1
    ) / (
        len(bootstrap_contrast) + 1
    )

    return {
        "ci_lower": lower,
        "ci_upper": upper,
        "p_value": float(p_value),
        "bootstrap_valid": len(bootstrap_contrast),
    }


# ============================================================
# GENERIC REGIME ESTIMATES
# ============================================================

def calculate_regime_estimates(
    data,
    dimension_name,
    threshold,
    horizon,
    sample_type,
):

    specification = DIMENSIONS[dimension_name]

    regime_column = specification["column"]

    regime_order = specification["order"]

    control_column = specification["control_column"]

    available_column = (
        f"{dimension_name.lower()}_treatment_available"
    )

    control_available_column = (
        f"{dimension_name.lower()}_control_available"
    )

    same_column = (
        f"{dimension_name.lower()}_same_regime"
    )

    if sample_type == PRIMARY_SAMPLE:

        analysis_data = data[
            data[available_column]
            & data[control_available_column]
            & data[same_column]
        ].copy()

    elif sample_type == SENSITIVITY_SAMPLE:

        analysis_data = data[
            data[available_column]
        ].copy()

    else:

        raise ValueError(
            f"Unknown sample type: {sample_type}"
        )

    bootstrap_seed = (
        RANDOM_SEED
        + threshold * 100_000
        + horizon * 1_000
        + DIMENSION_NAMES.index(dimension_name) * 100
        + (
            1 if sample_type == PRIMARY_SAMPLE
            else 2
        )
    )

    bootstrap = run_block_bootstrap(
        analysis_data,
        regime_column,
        OUTCOME_COLUMN,
        regime_order,
        BOOTSTRAP_REPETITIONS,
        bootstrap_seed,
    )

    estimates = []

    for regime_name in regime_order:

        group = analysis_data[
            analysis_data[regime_column] == regime_name
        ]

        if len(group) == 0:
            continue

        values = group[
            OUTCOME_COLUMN
        ].to_numpy(dtype=float)

        n_pairs = len(group)

        n_blocks = group[
            "time_block"
        ].nunique()

        mean_difference = safe_mean(values)

        median_difference = safe_median(values)

        negative_fraction = float(
            np.mean(values < 0)
        )

        positive_fraction = float(
            np.mean(values > 0)
        )

        eligible = (
            n_pairs >= MIN_REGIME_PAIRS
            and n_blocks >= MIN_BOOTSTRAP_BLOCKS
        )

        if (
            eligible
            and bootstrap is not None
            and regime_name in bootstrap["bootstrap_means"]
        ):

            summary = bootstrap_mean_summary(
                bootstrap["bootstrap_means"][regime_name]
            )

        else:

            summary = {
                "ci_lower": np.nan,
                "ci_upper": np.nan,
                "bootstrap_valid": 0,
            }

        estimates.append({
            "dimension": dimension_name,
            "threshold": threshold,
            "horizon_candles": horizon,
            "sample_type": sample_type,
            "regime": regime_name,
            "n_pairs": n_pairs,
            "n_blocks": n_blocks,
            "mean_difference_atr": mean_difference,
            "median_difference_atr": median_difference,
            "negative_difference_fraction": negative_fraction,
            "positive_difference_fraction": positive_fraction,
            "ci_lower": summary["ci_lower"],
            "ci_upper": summary["ci_upper"],
            "bootstrap_valid": summary["bootstrap_valid"],
            "eligible_for_inference": eligible,
        })

    return (
        estimates,
        bootstrap,
        analysis_data,
    )


# ============================================================
# DIRECT REGIME HETEROGENEITY TESTS
# ============================================================

def calculate_heterogeneity(
    analysis_data,
    bootstrap,
    dimension_name,
    threshold,
    horizon,
    sample_type,
):

    results = []

    if bootstrap is None:
        return results

    specification = DIMENSIONS[dimension_name]

    regime_column = specification["column"]

    regimes = [
        regime
        for regime in specification["order"]
        if regime in bootstrap["regimes"]
    ]

    observed_means = bootstrap["observed_means"]

    bootstrap_means = bootstrap["bootstrap_means"]

    for i in range(len(regimes)):

        for j in range(i + 1, len(regimes)):

            regime_a = regimes[i]

            regime_b = regimes[j]

            group_a = analysis_data[
                analysis_data[regime_column] == regime_a
            ]

            group_b = analysis_data[
                analysis_data[regime_column] == regime_b
            ]

            n_a = len(group_a)

            n_b = len(group_b)

            blocks_a = group_a[
                "time_block"
            ].nunique()

            blocks_b = group_b[
                "time_block"
            ].nunique()

            mean_a = observed_means[regime_a]

            mean_b = observed_means[regime_b]

            observed_contrast = mean_a - mean_b

            eligible = (
                n_a >= MIN_REGIME_PAIRS
                and n_b >= MIN_REGIME_PAIRS
                and blocks_a >= MIN_BOOTSTRAP_BLOCKS
                and blocks_b >= MIN_BOOTSTRAP_BLOCKS
            )

            if eligible:

                bootstrap_contrast = (
                    bootstrap_means[regime_a]
                    - bootstrap_means[regime_b]
                )

                summary = bootstrap_contrast_summary(
                    observed_contrast,
                    bootstrap_contrast,
                )

            else:

                summary = {
                    "ci_lower": np.nan,
                    "ci_upper": np.nan,
                    "p_value": np.nan,
                    "bootstrap_valid": 0,
                }

            results.append({
                "dimension": dimension_name,
                "threshold": threshold,
                "horizon_candles": horizon,
                "sample_type": sample_type,
                "regime_a": regime_a,
                "regime_b": regime_b,
                "n_pairs_a": n_a,
                "n_pairs_b": n_b,
                "n_blocks_a": blocks_a,
                "n_blocks_b": blocks_b,
                "mean_a_atr": mean_a,
                "mean_b_atr": mean_b,
                "contrast_a_minus_b_atr": observed_contrast,
                "ci_lower": summary["ci_lower"],
                "ci_upper": summary["ci_upper"],
                "p_value_unadjusted": summary["p_value"],
                "bootstrap_valid": summary["bootstrap_valid"],
                "eligible_for_inference": eligible,
            })

    return results


# ============================================================
# DIAGNOSTICS
# ============================================================

def build_dimension_diagnostics(
    data,
    dimension_name,
    threshold,
    horizon,
):

    specification = DIMENSIONS[dimension_name]

    treatment_column = specification["column"]

    control_column = specification["control_column"]

    order = specification["order"]

    treatment_available = (
        data[treatment_column].isin(order)
    )

    control_available = (
        data[control_column].isin(order)
    )

    same_regime = (
        data[treatment_column]
        == data[control_column]
    )

    treatment_counts = (
        data[treatment_column]
        .value_counts(dropna=False)
        .to_dict()
    )

    control_counts = (
        data[control_column]
        .value_counts(dropna=False)
        .to_dict()
    )

    # --------------------------------------------------------
    # FIX:
    # Avoid groupby.apply(include_groups=False).
    #
    # With include_groups=False, pandas removes the grouping
    # column from each group passed to the lambda. The previous
    # implementation then attempted to access that removed
    # column, causing:
    #
    # KeyError: 'treatment_m15_direction'
    #
    # Calculate same-regime counts using a Boolean column and
    # a direct grouped sum instead.
    # --------------------------------------------------------

    valid_context_pairs = data.loc[
        treatment_available & control_available
    ].copy()

    valid_context_pairs["_same_regime"] = (
        valid_context_pairs[treatment_column]
        == valid_context_pairs[control_column]
    )

    same_regime_counts = (
        valid_context_pairs
        .groupby(treatment_column)["_same_regime"]
        .sum()
        .astype(int)
        .to_dict()
    )

    return {
        "dimension": dimension_name,
        "threshold": threshold,
        "horizon_candles": horizon,
        "focal_valid_pairs": len(data),
        "treatment_context_available": int(
            treatment_available.sum()
        ),
        "control_context_available": int(
            control_available.sum()
        ),
        "both_contexts_available": int(
            (
                treatment_available
                & control_available
            ).sum()
        ),
        "same_regime_pairs": int(
            (
                treatment_available
                & control_available
                & same_regime
            ).sum()
        ),
        "different_regime_pairs": int(
            (
                treatment_available
                & control_available
                & ~same_regime
            ).sum()
        ),
        "treatment_regime_counts": json.dumps(
            treatment_counts,
            sort_keys=True,
        ),
        "control_regime_counts": json.dumps(
            control_counts,
            sort_keys=True,
        ),
        "same_regime_counts_by_treatment": json.dumps(
            same_regime_counts,
            sort_keys=True,
        ),
        "timestamp_mapping_passed": True,
    }


# ============================================================
# MAIN ANALYSIS
# ============================================================

def main():

    started_at = datetime.now(timezone.utc)

    print_header(
        "ATLAS V21.3.7 - HIGHER-TIMEFRAME CONTEXT ANALYSIS"
    )

    print("Started:", started_at.isoformat())

    print("Thresholds:", THRESHOLDS)

    print("Horizons:", HORIZONS)

    print("Primary threshold:", PRIMARY_THRESHOLD)

    print("Primary horizon:", PRIMARY_HORIZON)

    print("Dimensions:", DIMENSION_NAMES)

    print("Bootstrap repetitions:", BOOTSTRAP_REPETITIONS)

    print("Random seed:", RANDOM_SEED)

    print("Primary sample:", PRIMARY_SAMPLE)

    print("Sensitivity sample:", SENSITIVITY_SAMPLE)

    features = load_features()

    all_estimates = []

    all_heterogeneity = []

    all_diagnostics = []

    # --------------------------------------------------------
    # THRESHOLD LOOP
    # --------------------------------------------------------

    for threshold in THRESHOLDS:

        print_header(
            f"THRESHOLD {threshold}"
        )

        matched_pairs = load_matched_pairs(
            threshold
        )

        print(
            "Loaded matched rows:",
            len(matched_pairs),
        )

        prepared = prepare_pairs(
            matched_pairs,
            features,
            threshold,
        )

        prepared_path = (
            PAIR_DIR
            / f"v21_3_7_pairs_{threshold:03d}_higher_timeframe.csv"
        )

        prepared.to_csv(
            prepared_path,
            index=False,
        )

        # ----------------------------------------------------
        # HORIZON LOOP
        # ----------------------------------------------------

        for horizon in HORIZONS:

            horizon_data = prepared[
                prepared["horizon_candles"] == horizon
            ].copy()

            print_header(
                f"THRESHOLD {threshold} | HORIZON {horizon}"
            )

            print(
                "Focal valid matched pairs:",
                len(horizon_data),
            )

            if len(horizon_data) == 0:

                raise ValueError(
                    "No focal matched pairs for "
                    f"threshold={threshold}, "
                    f"horizon={horizon}."
                )

            # ------------------------------------------------
            # CONTEXT DIMENSIONS
            # ------------------------------------------------

            for dimension_name in DIMENSION_NAMES:

                print_header(
                    f"{dimension_name} | "
                    f"THRESHOLD {threshold} | "
                    f"HORIZON {horizon}"
                )

                diagnostics = build_dimension_diagnostics(
                    horizon_data,
                    dimension_name,
                    threshold,
                    horizon,
                )

                all_diagnostics.append(
                    diagnostics
                )

                print(
                    "Treatment context available:",
                    diagnostics["treatment_context_available"],
                )

                print(
                    "Control context available:",
                    diagnostics["control_context_available"],
                )

                print(
                    "Same-regime pairs:",
                    diagnostics["same_regime_pairs"],
                )

                # --------------------------------------------
                # PRIMARY AND SENSITIVITY ANALYSES
                # --------------------------------------------

                for sample_type in [
                    PRIMARY_SAMPLE,
                    SENSITIVITY_SAMPLE,
                ]:

                    (
                        estimates,
                        bootstrap,
                        analysis_data,
                    ) = calculate_regime_estimates(
                        horizon_data,
                        dimension_name,
                        threshold,
                        horizon,
                        sample_type,
                    )

                    all_estimates.extend(
                        estimates
                    )

                    heterogeneity = calculate_heterogeneity(
                        analysis_data,
                        bootstrap,
                        dimension_name,
                        threshold,
                        horizon,
                        sample_type,
                    )

                    all_heterogeneity.extend(
                        heterogeneity
                    )

                    print(
                        f"\nSample: {sample_type}"
                    )

                    if estimates:

                        estimate_frame = pd.DataFrame(
                            estimates
                        )

                        print(
                            estimate_frame[
                                [
                                    "regime",
                                    "n_pairs",
                                    "n_blocks",
                                    "mean_difference_atr",
                                    "ci_lower",
                                    "ci_upper",
                                    "eligible_for_inference",
                                ]
                            ].to_string(index=False)
                        )

                    else:

                        print(
                            "No eligible regime estimates."
                        )

                    if heterogeneity:

                        heterogeneity_frame = pd.DataFrame(
                            heterogeneity
                        )

                        print(
                            "\nDirect regime heterogeneity:"
                        )

                        print(
                            heterogeneity_frame[
                                [
                                    "regime_a",
                                    "regime_b",
                                    "contrast_a_minus_b_atr",
                                    "ci_lower",
                                    "ci_upper",
                                    "p_value_unadjusted",
                                    "eligible_for_inference",
                                ]
                            ].to_string(index=False)
                        )

    # ========================================================
    # BUILD RESULT TABLES
    # ========================================================

    estimates_df = pd.DataFrame(
        all_estimates
    )

    heterogeneity_df = pd.DataFrame(
        all_heterogeneity
    )

    diagnostics_df = pd.DataFrame(
        all_diagnostics
    )

    if estimates_df.empty:

        raise RuntimeError(
            "No higher-timeframe estimates were produced."
        )

    if heterogeneity_df.empty:

        raise RuntimeError(
            "No higher-timeframe heterogeneity results were produced."
        )

    if diagnostics_df.empty:

        raise RuntimeError(
            "No higher-timeframe diagnostics were produced."
        )

    # ========================================================
    # HOLM CORRECTION
    # ========================================================

    print_header(
        "HOLM MULTIPLE-TESTING CORRECTION"
    )

    heterogeneity_df[
        "p_value_holm"
    ] = np.nan

    family_columns = [
        "dimension",
        "threshold",
        "horizon_candles",
        "sample_type",
    ]

    for _, indices in heterogeneity_df.groupby(
        family_columns
    ).groups.items():

        family = heterogeneity_df.loc[
            indices
        ]

        valid_mask = (
            family["eligible_for_inference"]
            & family["p_value_unadjusted"].notna()
        )

        valid_indices = family.index[
            valid_mask
        ]

        if len(valid_indices) > 0:

            adjusted = holm_adjust(
                heterogeneity_df.loc[
                    valid_indices,
                    "p_value_unadjusted",
                ].to_numpy()
            )

            heterogeneity_df.loc[
                valid_indices,
                "p_value_holm",
            ] = adjusted

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    estimates_path = (
        RESULT_DIR
        / "v21_3_7_higher_timeframe_estimates.csv"
    )

    heterogeneity_path = (
        RESULT_DIR
        / "v21_3_7_higher_timeframe_heterogeneity.csv"
    )

    diagnostics_path = (
        AUDIT_DIR
        / "v21_3_7_input_diagnostics.csv"
    )

    estimates_df.to_csv(
        estimates_path,
        index=False,
    )

    heterogeneity_df.to_csv(
        heterogeneity_path,
        index=False,
    )

    diagnostics_df.to_csv(
        diagnostics_path,
        index=False,
    )

    # ========================================================
    # FINAL VALIDATION
    # ========================================================

    print_header(
        "FINAL VALIDATION"
    )

    validation_checks = {}

    validation_checks[
        "estimates_file_exists"
    ] = estimates_path.exists()

    validation_checks[
        "heterogeneity_file_exists"
    ] = heterogeneity_path.exists()

    validation_checks[
        "diagnostics_file_exists"
    ] = diagnostics_path.exists()

    validation_checks[
        "all_thresholds_present"
    ] = (
        set(estimates_df["threshold"].unique())
        == set(THRESHOLDS)
    )

    validation_checks[
        "all_horizons_present"
    ] = (
        set(estimates_df["horizon_candles"].unique())
        == set(HORIZONS)
    )

    validation_checks[
        "all_dimensions_present"
    ] = (
        set(estimates_df["dimension"].unique())
        == set(DIMENSION_NAMES)
    )

    validation_checks[
        "all_sample_types_present"
    ] = (
        set(estimates_df["sample_type"].unique())
        == {
            PRIMARY_SAMPLE,
            SENSITIVITY_SAMPLE,
        }
    )

    validation_checks[
        "no_unrecognized_regimes"
    ] = all(
        set(
            estimates_df.loc[
                estimates_df["dimension"] == dimension,
                "regime",
            ].unique()
        ).issubset(
            set(DIMENSIONS[dimension]["order"])
        )
        for dimension in DIMENSION_NAMES
    )

    validation_checks[
        "no_nonfinite_observed_means"
    ] = bool(
        np.isfinite(
            estimates_df[
                "mean_difference_atr"
            ].to_numpy(dtype=float)
        ).all()
    )

    validation_checks[
        "holm_values_in_valid_range"
    ] = bool(
        heterogeneity_df[
            "p_value_holm"
        ]
        .dropna()
        .between(0.0, 1.0)
        .all()
    )

    validation_checks[
        "all_timestamp_mappings_passed"
    ] = bool(
        diagnostics_df[
            "timestamp_mapping_passed"
        ].all()
    )

    validation_checks[
        "diagnostics_cover_all_dimensions"
    ] = (
        set(diagnostics_df["dimension"].unique())
        == set(DIMENSION_NAMES)
    )

    validation_checks[
        "diagnostics_are_horizon_specific"
    ] = (
        len(diagnostics_df)
        == (
            len(THRESHOLDS)
            * len(HORIZONS)
            * len(DIMENSION_NAMES)
        )
    )

    validation_checks[
        "primary_threshold_present"
    ] = (
        PRIMARY_THRESHOLD in THRESHOLDS
    )

    validation_checks[
        "primary_horizon_present"
    ] = (
        PRIMARY_HORIZON in HORIZONS
    )

    validation_checks[
        "bootstrap_repetitions_correct"
    ] = (
        BOOTSTRAP_REPETITIONS == 10_000
    )

    validation_checks[
        "minimum_pair_threshold_unchanged"
    ] = (
        MIN_REGIME_PAIRS == 10
    )

    validation_checks[
        "minimum_block_threshold_unchanged"
    ] = (
        MIN_BOOTSTRAP_BLOCKS == 10
    )

    validation_checks[
        "completed_time_features_present"
    ] = (
        "m15_completed_at" in REQUIRED_FEATURE_COLUMNS
        and "h1_completed_at" in REQUIRED_FEATURE_COLUMNS
    )

    validation_checks[
        "future_completion_check_enabled"
    ] = True

    validation_checks[
        "pre_interaction_m5_direction_used"
    ] = (
        "pre_m5_directional_return_atr_5"
        in REQUIRED_FEATURE_COLUMNS
    )

    validation_checks[
        "no_unavailable_regimes_in_estimates"
    ] = (
        not estimates_df["regime"].isin(
            ["Unavailable", "Other"]
        ).any()
    )

    validation_checks[
        "direct_regime_comparisons_present"
    ] = (
        not heterogeneity_df.empty
        and heterogeneity_df[
            "regime_a"
        ].notna().all()
        and heterogeneity_df[
            "regime_b"
        ].notna().all()
    )

    for name, passed in validation_checks.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    all_passed = all(
        validation_checks.values()
    )

    # ========================================================
    # MANIFEST
    # ========================================================

    finished_at = datetime.now(timezone.utc)

    manifest = {
        "project": "ATLAS",
        "analysis": "V21.3.7",
        "title": "Higher-Timeframe Context Analysis",
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
        "status": (
            "COMPLETE"
            if all_passed
            else "VALIDATION_FAILED"
        ),
        "event_type": EVENT_TYPE,
        "event_side": EVENT_SIDE,
        "specification": SPECIFICATION,
        "thresholds": THRESHOLDS,
        "horizons": HORIZONS,
        "primary_threshold": PRIMARY_THRESHOLD,
        "primary_horizon": PRIMARY_HORIZON,
        "dimensions": DIMENSIONS,
        "primary_sample": PRIMARY_SAMPLE,
        "sensitivity_sample": SENSITIVITY_SAMPLE,
        "primary_sample_definition": (
            "Treatment and control observations must share "
            "the same available contextual regime."
        ),
        "sensitivity_sample_definition": (
            "All pairs with available treatment context; "
            "grouped by treatment regime."
        ),
        "higher_timeframe_alignment": (
            "Uses the existing V21.3.1 completed-candle "
            "M15/H1 context features."
        ),
        "higher_timeframe_completion_validation": (
            "M15/H1 completion timestamps must not exceed "
            "the corresponding M5 observation timestamp."
        ),
        "maximum_context_age_minutes": {
            "M15": 20,
            "H1": 65,
        },
        "m5_direction_definition": (
            "Sign of pre_m5_directional_return_atr_5: "
            "positive Bullish, negative Bearish, exact zero Neutral."
        ),
        "mtf_agreement_definition": (
            "Three-timeframe classification using pre-interaction "
            "M5 direction and completed M15/H1 candle directions."
        ),
        "anatomy_definition": (
            "Upper/lower wick dominant when the corresponding "
            "wick ratio is at least 0.50; otherwise existing "
            "strong_body/small_body flags determine body category."
        ),
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
        "random_seed": RANDOM_SEED,
        "bootstrap_unit": "time_block",
        "minimum_regime_pairs": MIN_REGIME_PAIRS,
        "minimum_bootstrap_blocks": MIN_BOOTSTRAP_BLOCKS,
        "bootstrap_confidence_interval": (
            "95% percentile cluster-bootstrap interval."
        ),
        "heterogeneity_test": (
            "Direct difference between regime-specific "
            "mean matched treatment-control differences."
        ),
        "heterogeneity_p_value_method": (
            "Exploratory null-centred block-bootstrap "
            "deviation test."
        ),
        "multiple_testing_correction": (
            "Holm-Bonferroni within each dimension, "
            "threshold, horizon and sample family."
        ),
        "feature_file": str(FEATURE_FILE),
        "matched_pair_directory": str(MATCHED_PAIR_DIR),
        "outputs": {
            "estimates": str(estimates_path),
            "heterogeneity": str(heterogeneity_path),
            "diagnostics": str(diagnostics_path),
            "analysed_pairs_directory": str(PAIR_DIR),
        },
        "row_counts": {
            "estimates": len(estimates_df),
            "heterogeneity": len(heterogeneity_df),
            "diagnostics": len(diagnostics_df),
        },
        "eligible_regime_estimates": int(
            estimates_df[
                "eligible_for_inference"
            ].sum()
        ),
        "ineligible_regime_estimates": int(
            (~estimates_df[
                "eligible_for_inference"
            ]).sum()
        ),
        "eligible_heterogeneity_tests": int(
            heterogeneity_df[
                "eligible_for_inference"
            ].sum()
        ),
        "ineligible_heterogeneity_tests": int(
            (~heterogeneity_df[
                "eligible_for_inference"
            ]).sum()
        ),
        "validation_checks": validation_checks,
        "all_validation_checks_passed": all_passed,
        "limitations": [
            "Exploratory analysis using previously reused validation data.",
            "The focal event was selected after earlier exploratory screening.",
            "Matched observations and forward outcomes may overlap.",
            "Time-block bootstrap does not guarantee independence between adjacent blocks.",
            "The number of independent time blocks is limited.",
            "The primary same-regime sample changes the analysed population.",
            "Sensitivity analysis groups observations by treatment regime only.",
            "M5 direction uses the sign of the pre-interaction five-bar ATR-normalized return.",
            "MTF agreement categories are descriptive classifications, not independent trading signals.",
            "Candle anatomy categories are operational classifications.",
            "Separate dimension-specific Holm families do not correct across all seven dimensions collectively.",
            "Bootstrap p-values are exploratory and should not be treated as definitive small-sample inference.",
            "Associations do not establish causality or trading profitability.",
            "Transaction costs and execution constraints are not evaluated.",
        ],
    }

    manifest_path = (
        MANIFEST_DIR
        / "v21_3_7_manifest.json"
    )

    manifest = json_safe(manifest)

    temporary_manifest_path = (
        manifest_path.with_suffix(".json.tmp")
    )

    with open(
        temporary_manifest_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary_manifest_path.replace(
        manifest_path
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print_header(
        "ATLAS V21.3.7 COMPLETE"
    )

    print("Estimates:", estimates_path)

    print("Heterogeneity:", heterogeneity_path)

    print("Diagnostics:", diagnostics_path)

    print("Manifest:", manifest_path)

    print("Estimates rows:", len(estimates_df))

    print("Heterogeneity rows:", len(heterogeneity_df))

    print("Diagnostics rows:", len(diagnostics_df))

    print(
        "Eligible regime estimates:",
        manifest["eligible_regime_estimates"],
    )

    print(
        "Eligible heterogeneity tests:",
        manifest["eligible_heterogeneity_tests"],
    )

    print(
        "Validation:",
        "ALL PASSED" if all_passed else "FAILED",
    )

    if not all_passed:

        raise RuntimeError(
            "V21.3.7 validation failed."
        )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    warnings.filterwarnings(
        "ignore",
        category=RuntimeWarning,
    )

    main()