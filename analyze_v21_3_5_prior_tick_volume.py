
from pathlib import Path
from datetime import datetime, timezone
import json
import warnings

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V21.3.5
# PRIOR TICK-VOLUME CONTEXT ANALYSIS
# ============================================================

PROJECT_ROOT = Path(".")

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
    / "prior_tick_volume"
)

RESULT_DIR = OUTPUT_ROOT / "results"
AUDIT_DIR = OUTPUT_ROOT / "audits"
PAIR_DIR = AUDIT_DIR / "analysed_pairs"
MANIFEST_DIR = OUTPUT_ROOT / "manifests"


# ------------------------------------------------------------
# FROZEN RESEARCH PARAMETERS
# ------------------------------------------------------------

THRESHOLDS = [25, 35]

EVENT_TYPE = "APPROACH_050"
EVENT_SIDE = "FROM_BELOW"
SPECIFICATION = "TOTAL_ASSOCIATION"

HORIZONS = [3, 6]

PRIMARY_THRESHOLD = 35
PRIMARY_HORIZON = 3

BOOTSTRAP_REPETITIONS = 10_000
RANDOM_SEED = 2_135_001

MIN_REGIME_PAIRS = 10
MIN_BOOTSTRAP_BLOCKS = 10

# Relative tick-volume categories.
LOW_VOLUME_THRESHOLD = 0.80
HIGH_VOLUME_THRESHOLD = 1.20

RELATIVE_VOLUME_ORDER = [
    "Low_Volume",
    "Normal_Volume",
    "High_Volume",
]

# Tick-volume change categories.
VOLUME_CHANGE_TOLERANCE = 1e-12

VOLUME_CHANGE_ORDER = [
    "Decreasing",
    "Unchanged",
    "Increasing",
]

PRIMARY_SAMPLE = "SAME_REGIME"

SENSITIVITY_SAMPLE = (
    "ALL_PAIRS_BY_TREATMENT_REGIME"
)

OUTCOME_COLUMN = "difference_forward_return_atr"

VOLUME_DIMENSIONS = [
    "RELATIVE_TICK_VOLUME",
    "TICK_VOLUME_CHANGE",
]


# ------------------------------------------------------------
# REQUIRED FEATURE COLUMNS
# ------------------------------------------------------------

VOLUME_FEATURE_COLUMNS = [
    "pre_m5_relative_tick_volume",
    "pre_m5_tick_volume_change",
    "pre_m5_zero_tick_volume",
    "pre_m5_context_available",
]


# ------------------------------------------------------------
# REQUIRED MATCHED-PAIR COLUMNS
# ------------------------------------------------------------

REQUIRED_PAIR_COLUMNS = [
    "treatment_index",
    "control_index",
    "treatment_time",
    "control_time",
    "time_block",
    "segment_id",
    "horizon_candles",
    "valid_pair",
    "difference_forward_return_atr",
    "event_type",
    "event_side",
    "specification",
    "threshold",
]


# ------------------------------------------------------------
# DIRECTORY CREATION
# ------------------------------------------------------------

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
# VOLUME CLASSIFICATION
# ============================================================

def classify_relative_volume(
    relative_volume,
    context_available,
):

    """
    Classify the previous completed M5 candle.

    Relative tick volume is measured against its
    historical rolling reference.

    Categories:

        Low_Volume:
            Relative volume < 0.80

        Normal_Volume:
            0.80 <= relative volume <= 1.20

        High_Volume:
            Relative volume > 1.20

    These are fixed descriptive thresholds.
    They are not optimized against forward outcomes.
    """

    relative_volume = np.asarray(
        relative_volume,
        dtype=float,
    )

    context_available = np.asarray(
        context_available,
        dtype=bool,
    )

    result = np.full(
        len(relative_volume),
        "Unavailable",
        dtype=object,
    )

    valid = (
        context_available
        & np.isfinite(relative_volume)
        & (relative_volume >= 0.0)
    )

    low = (
        valid
        & (
            relative_volume
            < LOW_VOLUME_THRESHOLD
        )
    )

    normal = (
        valid
        & (
            relative_volume
            >= LOW_VOLUME_THRESHOLD
        )
        & (
            relative_volume
            <= HIGH_VOLUME_THRESHOLD
        )
    )

    high = (
        valid
        & (
            relative_volume
            > HIGH_VOLUME_THRESHOLD
        )
    )

    result[low] = "Low_Volume"

    result[normal] = "Normal_Volume"

    result[high] = "High_Volume"

    return result


def classify_volume_change(
    volume_change,
    context_available,
):

    """
    Classify the previous completed M5 candle.

    Categories:

        Decreasing:
            Change < -tolerance

        Unchanged:
            Absolute change <= tolerance

        Increasing:
            Change > tolerance

    The tolerance is only for floating-point equality.
    """

    volume_change = np.asarray(
        volume_change,
        dtype=float,
    )

    context_available = np.asarray(
        context_available,
        dtype=bool,
    )

    result = np.full(
        len(volume_change),
        "Unavailable",
        dtype=object,
    )

    valid = (
        context_available
        & np.isfinite(volume_change)
    )

    decreasing = (
        valid
        & (
            volume_change
            < -VOLUME_CHANGE_TOLERANCE
        )
    )

    unchanged = (
        valid
        & (
            np.abs(volume_change)
            <= VOLUME_CHANGE_TOLERANCE
        )
    )

    increasing = (
        valid
        & (
            volume_change
            > VOLUME_CHANGE_TOLERANCE
        )
    )

    result[decreasing] = "Decreasing"

    result[unchanged] = "Unchanged"

    result[increasing] = "Increasing"

    return result


def get_regime_order(dimension):

    if dimension == "RELATIVE_TICK_VOLUME":
        return RELATIVE_VOLUME_ORDER

    if dimension == "TICK_VOLUME_CHANGE":
        return VOLUME_CHANGE_ORDER

    raise ValueError(
        f"Unknown volume dimension: {dimension}"
    )


def get_regime_column(dimension):

    if dimension == "RELATIVE_TICK_VOLUME":
        return "treatment_relative_volume_regime"

    if dimension == "TICK_VOLUME_CHANGE":
        return "treatment_volume_change_regime"

    raise ValueError(
        f"Unknown volume dimension: {dimension}"
    )


def get_control_regime_column(dimension):

    if dimension == "RELATIVE_TICK_VOLUME":
        return "control_relative_volume_regime"

    if dimension == "TICK_VOLUME_CHANGE":
        return "control_volume_change_regime"

    raise ValueError(
        f"Unknown volume dimension: {dimension}"
    )


def get_same_regime_column(dimension):

    if dimension == "RELATIVE_TICK_VOLUME":
        return "same_relative_volume_regime"

    if dimension == "TICK_VOLUME_CHANGE":
        return "same_volume_change_regime"

    raise ValueError(
        f"Unknown volume dimension: {dimension}"
    )


# ============================================================
# INPUT LOADING
# ============================================================

def load_features():

    print_header(
        "LOADING CONTEXTUAL FEATURES"
    )

    if not FEATURE_FILE.exists():

        raise FileNotFoundError(
            f"Feature file not found: {FEATURE_FILE}"
        )

    features = pd.read_csv(
        FEATURE_FILE,
        low_memory=False,
    )

    print("Rows:", len(features))

    print("Columns:", len(features.columns))

    required_columns = [
        "time",
        *VOLUME_FEATURE_COLUMNS,
    ]

    missing = [
        column
        for column in required_columns
        if column not in features.columns
    ]

    if missing:

        raise ValueError(
            f"Missing required feature columns: {missing}"
        )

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
            "Invalid timestamps in feature file."
        )

    if not features["time"].is_monotonic_increasing:

        raise ValueError(
            "Feature timestamps are not chronological."
        )

    if features["time"].duplicated().any():

        raise ValueError(
            "Duplicate feature timestamps detected."
        )

    print(
        "Timestamp validation: PASSED"
    )

    print(
        "Volume features:",
        VOLUME_FEATURE_COLUMNS,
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

    """
    Attach pre-interaction volume context to treatment
    and control observations.

    Matched-pair indices refer to positional M5 rows.

    Feature timestamps are independently verified.

    Unavailable context pairs are counted before exclusion.
    """

    print_header(
        f"PREPARING PAIRS | THRESHOLD {threshold}"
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

    filtered_count = len(pairs)

    print(
        "Original matched rows:",
        original_count,
    )

    print(
        "Focal valid matched rows:",
        filtered_count,
    )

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
    # ATTACH PRIOR VOLUME FEATURES
    # --------------------------------------------------------

    relative_volume = pd.to_numeric(
        features["pre_m5_relative_tick_volume"],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    volume_change = pd.to_numeric(
        features["pre_m5_tick_volume_change"],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    context_available = parse_boolean_series(
        features["pre_m5_context_available"]
    ).to_numpy(
        dtype=bool
    )

    zero_tick_volume = parse_boolean_series(
        features["pre_m5_zero_tick_volume"]
    ).to_numpy(
        dtype=bool
    )

    treatment_relative = relative_volume[
        treatment_indices
    ]

    control_relative = relative_volume[
        control_indices
    ]

    treatment_change = volume_change[
        treatment_indices
    ]

    control_change = volume_change[
        control_indices
    ]

    treatment_context = context_available[
        treatment_indices
    ]

    control_context = context_available[
        control_indices
    ]

    treatment_zero = zero_tick_volume[
        treatment_indices
    ]

    control_zero = zero_tick_volume[
        control_indices
    ]

    pairs["treatment_prior_relative_tick_volume"] = (
        treatment_relative
    )

    pairs["control_prior_relative_tick_volume"] = (
        control_relative
    )

    pairs["treatment_prior_tick_volume_change"] = (
        treatment_change
    )

    pairs["control_prior_tick_volume_change"] = (
        control_change
    )

    pairs["treatment_prior_zero_tick_volume"] = (
        treatment_zero
    )

    pairs["control_prior_zero_tick_volume"] = (
        control_zero
    )

    pairs["treatment_relative_volume_regime"] = (
        classify_relative_volume(
            treatment_relative,
            treatment_context,
        )
    )

    pairs["control_relative_volume_regime"] = (
        classify_relative_volume(
            control_relative,
            control_context,
        )
    )

    pairs["treatment_volume_change_regime"] = (
        classify_volume_change(
            treatment_change,
            treatment_context,
        )
    )

    pairs["control_volume_change_regime"] = (
        classify_volume_change(
            control_change,
            control_context,
        )
    )

    pairs["same_relative_volume_regime"] = (
        pairs["treatment_relative_volume_regime"]
        == pairs["control_relative_volume_regime"]
    )

    pairs["same_volume_change_regime"] = (
        pairs["treatment_volume_change_regime"]
        == pairs["control_volume_change_regime"]
    )

    pairs["relative_volume_available"] = (
        (pairs["treatment_relative_volume_regime"] != "Unavailable")
        & (pairs["control_relative_volume_regime"] != "Unavailable")
    )

    pairs["volume_change_available"] = (
        (pairs["treatment_volume_change_regime"] != "Unavailable")
        & (pairs["control_volume_change_regime"] != "Unavailable")
    )

    pairs["volume_context_available"] = (
        pairs["relative_volume_available"]
        & pairs["volume_change_available"]
    )

    pairs["outcome_valid"] = np.isfinite(
        pairs[OUTCOME_COLUMN].to_numpy(
            dtype=float
        )
    )

    # --------------------------------------------------------
    # TIMESTAMP MAPPING AUDIT
    # --------------------------------------------------------

    feature_times = features["time"]

    treatment_times = feature_times.iloc[
        treatment_indices
    ].reset_index(
        drop=True
    )

    control_times = feature_times.iloc[
        control_indices
    ].reset_index(
        drop=True
    )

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

    treatment_time_match = (
        stored_treatment_time
        == pairs["verified_treatment_time"]
    )

    control_time_match = (
        stored_control_time
        == pairs["verified_control_time"]
    )

    if not treatment_time_match.all():

        raise ValueError(
            "Treatment index-to-timestamp mapping failed."
        )

    if not control_time_match.all():

        raise ValueError(
            "Control index-to-timestamp mapping failed."
        )

    # --------------------------------------------------------
    # AVAILABILITY COUNTS
    # --------------------------------------------------------

    unavailable_relative = int(
        (~pairs["relative_volume_available"]).sum()
    )

    unavailable_change = int(
        (~pairs["volume_change_available"]).sum()
    )

    unavailable_any = int(
        (~pairs["volume_context_available"]).sum()
    )

    focal_count_before_filter = len(pairs)

    pairs["unavailable_relative_volume_pair_count"] = (
        unavailable_relative
    )

    pairs["unavailable_volume_change_pair_count"] = (
        unavailable_change
    )

    pairs["unavailable_any_volume_pair_count"] = (
        unavailable_any
    )

    pairs["focal_pair_count_before_volume_filter"] = (
        focal_count_before_filter
    )

    pairs["outcome_valid"] = np.isfinite(
        pairs[OUTCOME_COLUMN].to_numpy(
            dtype=float
        )
    )

    # Retain pairs with both dimensions available.
    # This creates one consistent sample for both analyses.
    pairs = pairs[
        pairs["volume_context_available"]
        & pairs["outcome_valid"]
    ].copy()

    pairs = pairs.reset_index(
        drop=True
    )

    print(
        "Pairs with both volume dimensions available:",
        len(pairs),
    )

    print(
        "Unavailable relative-volume pairs:",
        unavailable_relative,
    )

    print(
        "Unavailable volume-change pairs:",
        unavailable_change,
    )

    print(
        "Unavailable either-dimension pairs:",
        unavailable_any,
    )

    print(
        "\nTreatment relative-volume counts:"
    )

    print(
        pairs["treatment_relative_volume_regime"]
        .value_counts()
        .to_string()
    )

    print(
        "\nTreatment volume-change counts:"
    )

    print(
        pairs["treatment_volume_change_regime"]
        .value_counts()
        .to_string()
    )

    print(
        "\nTreatment zero-tick-volume count:",
        int(
            pairs["treatment_prior_zero_tick_volume"].sum()
        ),
    )

    print(
        "Control zero-tick-volume count:",
        int(
            pairs["control_prior_zero_tick_volume"].sum()
        ),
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
        (
            len(block_ids),
            len(regimes),
        ),
        dtype=float,
    )

    counts = np.zeros(
        (
            len(block_ids),
            len(regimes),
        ),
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

        observed_means[regime] = total_sum / total_count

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


def bootstrap_mean_summary(
    bootstrap_values,
):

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
# REGIME ESTIMATES
# ============================================================

def calculate_regime_estimates(
    data,
    threshold,
    horizon,
    sample_type,
    dimension,
):

    estimates = []

    regime_order = get_regime_order(dimension)

    regime_column = get_regime_column(dimension)

    same_regime_column = get_same_regime_column(
        dimension
    )

    if sample_type == PRIMARY_SAMPLE:

        analysis_data = data[
            data[same_regime_column]
        ].copy()

    elif sample_type == SENSITIVITY_SAMPLE:

        analysis_data = data.copy()

    else:

        raise ValueError(
            f"Unknown sample type: {sample_type}"
        )

    analysis_data = analysis_data[
        analysis_data[regime_column].isin(
            regime_order
        )
    ].copy()

    bootstrap = run_block_bootstrap(
        analysis_data,
        regime_column,
        OUTCOME_COLUMN,
        regime_order,
        BOOTSTRAP_REPETITIONS,
        RANDOM_SEED
        + threshold * 100_000
        + horizon * 1_000
        + (
            1 if sample_type == PRIMARY_SAMPLE
            else 2
        )
        + (
            10_000 if dimension == "TICK_VOLUME_CHANGE"
            else 0
        ),
    )

    for regime in regime_order:

        group = analysis_data[
            analysis_data[regime_column] == regime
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
            and regime in bootstrap["bootstrap_means"]
        ):

            bootstrap_summary = bootstrap_mean_summary(
                bootstrap["bootstrap_means"][regime]
            )

        else:

            bootstrap_summary = {
                "ci_lower": np.nan,
                "ci_upper": np.nan,
                "bootstrap_valid": 0,
            }

        estimates.append({
            "volume_dimension": dimension,
            "threshold": threshold,
            "horizon_candles": horizon,
            "sample_type": sample_type,
            "volume_regime": regime,
            "n_pairs": n_pairs,
            "n_blocks": n_blocks,
            "mean_difference_atr": mean_difference,
            "median_difference_atr": median_difference,
            "negative_difference_fraction": negative_fraction,
            "positive_difference_fraction": positive_fraction,
            "ci_lower": bootstrap_summary["ci_lower"],
            "ci_upper": bootstrap_summary["ci_upper"],
            "bootstrap_valid": bootstrap_summary["bootstrap_valid"],
            "eligible_for_inference": eligible,
        })

    return (
        estimates,
        bootstrap,
        analysis_data,
    )


# ============================================================
# DIRECT HETEROGENEITY TESTS
# ============================================================

def calculate_heterogeneity(
    analysis_data,
    bootstrap,
    threshold,
    horizon,
    sample_type,
    dimension,
):

    results = []

    if bootstrap is None:
        return results

    regime_order = get_regime_order(dimension)

    regime_column = get_regime_column(dimension)

    regimes = [
        regime
        for regime in regime_order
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
                "volume_dimension": dimension,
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

def build_diagnostics(
    horizon_data,
    threshold,
    horizon,
):

    relative_treatment_counts = (
        horizon_data[
            "treatment_relative_volume_regime"
        ]
        .value_counts()
        .to_dict()
    )

    relative_control_counts = (
        horizon_data[
            "control_relative_volume_regime"
        ]
        .value_counts()
        .to_dict()
    )

    change_treatment_counts = (
        horizon_data[
            "treatment_volume_change_regime"
        ]
        .value_counts()
        .to_dict()
    )

    change_control_counts = (
        horizon_data[
            "control_volume_change_regime"
        ]
        .value_counts()
        .to_dict()
    )

    return {
        "threshold": threshold,
        "horizon_candles": horizon,
        "focal_pairs_before_volume_filter": int(
            horizon_data[
                "focal_pair_count_before_volume_filter"
            ].iloc[0]
        ),
        "pairs_with_both_volume_dimensions": len(
            horizon_data
        ),
        "unavailable_relative_volume_pairs": int(
            horizon_data[
                "unavailable_relative_volume_pair_count"
            ].iloc[0]
        ),
        "unavailable_volume_change_pairs": int(
            horizon_data[
                "unavailable_volume_change_pair_count"
            ].iloc[0]
        ),
        "unavailable_either_dimension_pairs": int(
            horizon_data[
                "unavailable_any_volume_pair_count"
            ].iloc[0]
        ),
        "same_relative_volume_pairs": int(
            horizon_data[
                "same_relative_volume_regime"
            ].sum()
        ),
        "same_volume_change_pairs": int(
            horizon_data[
                "same_volume_change_regime"
            ].sum()
        ),
        "treatment_relative_volume_counts": json.dumps(
            relative_treatment_counts,
            sort_keys=True,
        ),
        "control_relative_volume_counts": json.dumps(
            relative_control_counts,
            sort_keys=True,
        ),
        "treatment_volume_change_counts": json.dumps(
            change_treatment_counts,
            sort_keys=True,
        ),
        "control_volume_change_counts": json.dumps(
            change_control_counts,
            sort_keys=True,
        ),
        "treatment_zero_tick_volume_count": int(
            horizon_data[
                "treatment_prior_zero_tick_volume"
            ].sum()
        ),
        "control_zero_tick_volume_count": int(
            horizon_data[
                "control_prior_zero_tick_volume"
            ].sum()
        ),
        "feature_timestamp_mapping_passed": True,
    }


# ============================================================
# MAIN ANALYSIS
# ============================================================

def main():

    started_at = datetime.now(timezone.utc)

    print_header(
        "ATLAS V21.3.5 - PRIOR TICK-VOLUME CONTEXT ANALYSIS"
    )

    print(
        "Started:",
        started_at.isoformat(),
    )

    print("Thresholds:", THRESHOLDS)

    print("Horizons:", HORIZONS)

    print("Primary threshold:", PRIMARY_THRESHOLD)

    print("Primary horizon:", PRIMARY_HORIZON)

    print(
        "Relative-volume thresholds:",
        LOW_VOLUME_THRESHOLD,
        HIGH_VOLUME_THRESHOLD,
    )

    print(
        "Relative-volume categories:",
        RELATIVE_VOLUME_ORDER,
    )

    print(
        "Volume-change categories:",
        VOLUME_CHANGE_ORDER,
    )

    print(
        "Bootstrap repetitions:",
        BOOTSTRAP_REPETITIONS,
    )

    print("Random seed:", RANDOM_SEED)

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
            / f"v21_3_5_pairs_{threshold:03d}_volume.csv"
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
                "Focal pairs with available volume context:",
                len(horizon_data),
            )

            if len(horizon_data) == 0:

                raise ValueError(
                    "No focal matched pairs with available "
                    "volume context for "
                    f"threshold={threshold}, "
                    f"horizon={horizon}."
                )

            diagnostics = build_diagnostics(
                horizon_data,
                threshold,
                horizon,
            )

            all_diagnostics.append(diagnostics)

            # -----------------------------------------------
            # VOLUME DIMENSION LOOP
            # -----------------------------------------------

            for dimension in VOLUME_DIMENSIONS:

                print_header(
                    f"{dimension} | "
                    f"THRESHOLD {threshold} | "
                    f"HORIZON {horizon}"
                )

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
                        threshold,
                        horizon,
                        sample_type,
                        dimension,
                    )

                    all_estimates.extend(estimates)

                    heterogeneity = calculate_heterogeneity(
                        analysis_data,
                        bootstrap,
                        threshold,
                        horizon,
                        sample_type,
                        dimension,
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
                                    "volume_regime",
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
                            "No volume regime estimates."
                        )

                    if heterogeneity:

                        heterogeneity_frame = pd.DataFrame(
                            heterogeneity
                        )

                        print(
                            "\nDirect volume heterogeneity comparisons:"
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
            "No volume regime estimates were produced."
        )

    if heterogeneity_df.empty:

        raise RuntimeError(
            "No volume heterogeneity results were produced."
        )

    if diagnostics_df.empty:

        raise RuntimeError(
            "No input diagnostics were produced."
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
        "volume_dimension",
        "threshold",
        "horizon_candles",
        "sample_type",
    ]

    for _, indices in heterogeneity_df.groupby(
        family_columns
    ).groups.items():

        family = heterogeneity_df.loc[indices]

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
        / "v21_3_5_prior_tick_volume_estimates.csv"
    )

    heterogeneity_path = (
        RESULT_DIR
        / "v21_3_5_volume_heterogeneity.csv"
    )

    diagnostics_path = (
        AUDIT_DIR
        / "v21_3_5_input_diagnostics.csv"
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
        "all_sample_types_present"
    ] = (
        set(estimates_df["sample_type"].unique())
        == {
            PRIMARY_SAMPLE,
            SENSITIVITY_SAMPLE,
        }
    )

    validation_checks[
        "all_volume_dimensions_present"
    ] = (
        set(estimates_df["volume_dimension"].unique())
        == set(VOLUME_DIMENSIONS)
    )

    validation_checks[
        "relative_volume_categories_defined"
    ] = (
        set(RELATIVE_VOLUME_ORDER)
        == {
            "Low_Volume",
            "Normal_Volume",
            "High_Volume",
        }
    )

    validation_checks[
        "volume_change_categories_defined"
    ] = (
        set(VOLUME_CHANGE_ORDER)
        == {
            "Decreasing",
            "Unchanged",
            "Increasing",
        }
    )

    validation_checks[
        "no_unrecognized_volume_categories"
    ] = (
        set(estimates_df["volume_regime"].unique())
        .issubset(
            set(
                RELATIVE_VOLUME_ORDER
                + VOLUME_CHANGE_ORDER
            )
        )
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
            "feature_timestamp_mapping_passed"
        ].all()
    )

    validation_checks[
        "unavailable_volume_counts_recorded"
    ] = (
        "unavailable_relative_volume_pairs"
        in diagnostics_df.columns
        and "unavailable_volume_change_pairs"
        in diagnostics_df.columns
    )

    validation_checks[
        "unavailable_volume_counts_nonnegative"
    ] = bool(
        (
            diagnostics_df[
                "unavailable_relative_volume_pairs"
            ] >= 0
        ).all()
        and (
            diagnostics_df[
                "unavailable_volume_change_pairs"
            ] >= 0
        ).all()
    )

    validation_checks[
        "zero_volume_counts_recorded"
    ] = (
        "treatment_zero_tick_volume_count"
        in diagnostics_df.columns
        and "control_zero_tick_volume_count"
        in diagnostics_df.columns
    )

    validation_checks[
        "bootstrap_repetitions_correct"
    ] = (
        BOOTSTRAP_REPETITIONS == 10_000
    )

    validation_checks[
        "relative_volume_thresholds_unchanged"
    ] = (
        LOW_VOLUME_THRESHOLD == 0.80
        and HIGH_VOLUME_THRESHOLD == 1.20
    )

    validation_checks[
        "volume_change_tolerance_unchanged"
    ] = (
        VOLUME_CHANGE_TOLERANCE == 1e-12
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
        "analysis": "V21.3.5",
        "title": "Prior Tick-Volume Context Analysis",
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
        "volume_dimensions": VOLUME_DIMENSIONS,
        "relative_volume_feature": (
            "pre_m5_relative_tick_volume"
        ),
        "volume_change_feature": (
            "pre_m5_tick_volume_change"
        ),
        "zero_volume_feature": (
            "pre_m5_zero_tick_volume"
        ),
        "relative_volume_categories": {
            "Low_Volume": (
                "Relative tick volume below 0.80."
            ),
            "Normal_Volume": (
                "Relative tick volume between 0.80 and 1.20 inclusive."
            ),
            "High_Volume": (
                "Relative tick volume above 1.20."
            ),
        },
        "relative_volume_thresholds": {
            "low_upper_exclusive": LOW_VOLUME_THRESHOLD,
            "high_lower_exclusive": HIGH_VOLUME_THRESHOLD,
        },
        "volume_change_categories": {
            "Decreasing": (
                "Tick-volume change below negative floating-point tolerance."
            ),
            "Unchanged": (
                "Absolute tick-volume change within floating-point tolerance."
            ),
            "Increasing": (
                "Tick-volume change above positive floating-point tolerance."
            ),
        },
        "volume_change_tolerance": VOLUME_CHANGE_TOLERANCE,
        "primary_sample": PRIMARY_SAMPLE,
        "sensitivity_sample": SENSITIVITY_SAMPLE,
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
        "random_seed": RANDOM_SEED,
        "bootstrap_unit": "time_block",
        "minimum_regime_pairs": MIN_REGIME_PAIRS,
        "minimum_bootstrap_blocks": MIN_BOOTSTRAP_BLOCKS,
        "bootstrap_confidence_interval": (
            "95% percentile cluster-bootstrap interval"
        ),
        "heterogeneity_test": (
            "Direct difference between volume-regime-specific "
            "mean matched treatment-control differences."
        ),
        "heterogeneity_p_value_method": (
            "Exploratory null-centred block-bootstrap "
            "deviation test."
        ),
        "multiple_testing_correction": (
            "Holm-Bonferroni within each volume dimension, "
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
            "Relative-volume thresholds are fixed descriptive classifications.",
            "Tick volume is a broker-feed activity proxy, not centralized exchange volume.",
            "Volume change is a sensitivity measure and may be noisy.",
            "Zero tick volume is recorded separately and is not treated as a volume regime.",
            "Same-regime matching changes the analysed sample.",
            "All-pairs sensitivity groups by treatment regime, not both treatment and control regimes.",
            "Bootstrap p-values are exploratory and should not be treated as definitive small-sample inference.",
            "Associations do not establish causality or trading profitability.",
            "Transaction costs and execution constraints are not evaluated.",
        ],
    }

    manifest_path = (
        MANIFEST_DIR
        / "v21_3_5_manifest.json"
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
        "ATLAS V21.3.5 COMPLETE"
    )

    print("Estimates:", estimates_path)

    print("Heterogeneity:", heterogeneity_path)

    print("Diagnostics:", diagnostics_path)

    print("Manifest:", manifest_path)

    print("Estimates rows:", len(estimates_df))

    print("Heterogeneity rows:", len(heterogeneity_df))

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
            "V21.3.5 validation failed."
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