from pathlib import Path
from datetime import datetime, timezone
import json
import warnings

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V21.3.4
# PRIOR CANDLE ANATOMY ANALYSIS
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
    / "prior_candle_anatomy"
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

# Existing V21.1 anatomy thresholds.
SMALL_BODY_THRESHOLD = 0.30
STRONG_BODY_THRESHOLD = 0.70
LONG_WICK_THRESHOLD = 0.50

BOOTSTRAP_REPETITIONS = 10_000
RANDOM_SEED = 2_134_001

MIN_REGIME_PAIRS = 10
MIN_BOOTSTRAP_BLOCKS = 10

ANATOMY_ORDER = [
    "Upper_Wick_Dominant",
    "Lower_Wick_Dominant",
    "Small_Body",
    "Strong_Body",
    "Balanced",
]

PRIMARY_SAMPLE = "SAME_ANATOMY"

SENSITIVITY_SAMPLE = (
    "ALL_PAIRS_BY_TREATMENT_ANATOMY"
)

OUTCOME_COLUMN = "difference_forward_return_atr"


# ------------------------------------------------------------
# REQUIRED FEATURE COLUMNS
# ------------------------------------------------------------

ANATOMY_FEATURE_COLUMNS = [
    "pre_m5_body_ratio",
    "pre_m5_upper_wick_ratio",
    "pre_m5_lower_wick_ratio",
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

        return json_safe(
            value.item()
        )

    if isinstance(value, np.ndarray):

        return json_safe(
            value.tolist()
        )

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

        multiplier = m - rank

        candidate = multiplier * p_value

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

    return float(
        np.mean(values)
    )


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

    return float(
        np.median(values)
    )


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

    return (
        float(lower),
        float(upper),
    )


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
# ANATOMY CLASSIFICATION
# ============================================================

def classify_anatomy(
    body_ratio,
    upper_wick_ratio,
    lower_wick_ratio,
    context_available,
):

    """
    Classify the previous completed M5 candle.

    Priority:

    1. Upper-wick dominant.
    2. Lower-wick dominant.
    3. Small body.
    4. Strong body.
    5. Balanced.

    Long-wick categories take priority over body-size
    categories so that a small-body candle with a
    pronounced lower or upper wick retains its
    directional morphology.

    These are morphological descriptions, not
    evidence of actual buyer or seller activity.
    """

    body_ratio = np.asarray(
        body_ratio,
        dtype=float,
    )

    upper_wick_ratio = np.asarray(
        upper_wick_ratio,
        dtype=float,
    )

    lower_wick_ratio = np.asarray(
        lower_wick_ratio,
        dtype=float,
    )

    context_available = np.asarray(
        context_available,
        dtype=bool,
    )

    result = np.full(
        len(body_ratio),
        "Unavailable",
        dtype=object,
    )

    valid = (
        context_available
        & np.isfinite(body_ratio)
        & np.isfinite(upper_wick_ratio)
        & np.isfinite(lower_wick_ratio)
        & (body_ratio >= 0.0)
        & (body_ratio <= 1.0)
        & (upper_wick_ratio >= 0.0)
        & (lower_wick_ratio >= 0.0)
    )

    upper_dominant = (
        valid
        & (upper_wick_ratio >= LONG_WICK_THRESHOLD)
        & (upper_wick_ratio > lower_wick_ratio)
    )

    lower_dominant = (
        valid
        & (lower_wick_ratio >= LONG_WICK_THRESHOLD)
        & (lower_wick_ratio > upper_wick_ratio)
    )

    small_body = (
        valid
        & ~upper_dominant
        & ~lower_dominant
        & (body_ratio <= SMALL_BODY_THRESHOLD)
    )

    strong_body = (
        valid
        & ~upper_dominant
        & ~lower_dominant
        & (body_ratio >= STRONG_BODY_THRESHOLD)
    )

    balanced = (
        valid
        & ~upper_dominant
        & ~lower_dominant
        & ~small_body
        & ~strong_body
    )

    result[upper_dominant] = (
        "Upper_Wick_Dominant"
    )

    result[lower_dominant] = (
        "Lower_Wick_Dominant"
    )

    result[small_body] = (
        "Small_Body"
    )

    result[strong_body] = (
        "Strong_Body"
    )

    result[balanced] = (
        "Balanced"
    )

    return result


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
        *ANATOMY_FEATURE_COLUMNS,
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
        "Anatomy features:",
        ANATOMY_FEATURE_COLUMNS,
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
    Attach prior-candle anatomy to treatment and
    control observations.

    Matched-pair indices refer to positional M5 rows.

    Feature timestamps are independently verified.

    Unavailable anatomy pairs are counted before
    exclusion and recorded in the audit columns.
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
    # ATTACH PRIOR CANDLE ANATOMY
    # --------------------------------------------------------

    body_values = pd.to_numeric(
        features["pre_m5_body_ratio"],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    upper_values = pd.to_numeric(
        features["pre_m5_upper_wick_ratio"],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    lower_values = pd.to_numeric(
        features["pre_m5_lower_wick_ratio"],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    context_available = parse_boolean_series(
        features["pre_m5_context_available"]
    ).to_numpy(
        dtype=bool
    )

    treatment_body = body_values[
        treatment_indices
    ]

    treatment_upper = upper_values[
        treatment_indices
    ]

    treatment_lower = lower_values[
        treatment_indices
    ]

    treatment_context = context_available[
        treatment_indices
    ]

    control_body = body_values[
        control_indices
    ]

    control_upper = upper_values[
        control_indices
    ]

    control_lower = lower_values[
        control_indices
    ]

    control_context = context_available[
        control_indices
    ]

    pairs["treatment_prior_body_ratio"] = (
        treatment_body
    )

    pairs["treatment_prior_upper_wick_ratio"] = (
        treatment_upper
    )

    pairs["treatment_prior_lower_wick_ratio"] = (
        treatment_lower
    )

    pairs["control_prior_body_ratio"] = (
        control_body
    )

    pairs["control_prior_upper_wick_ratio"] = (
        control_upper
    )

    pairs["control_prior_lower_wick_ratio"] = (
        control_lower
    )

    pairs["treatment_anatomy_regime"] = classify_anatomy(
        treatment_body,
        treatment_upper,
        treatment_lower,
        treatment_context,
    )

    pairs["control_anatomy_regime"] = classify_anatomy(
        control_body,
        control_upper,
        control_lower,
        control_context,
    )

    pairs["same_anatomy_regime"] = (
        pairs["treatment_anatomy_regime"]
        == pairs["control_anatomy_regime"]
    )

    pairs["anatomy_available"] = (
        (pairs["treatment_anatomy_regime"] != "Unavailable")
        & (pairs["control_anatomy_regime"] != "Unavailable")
    )

    pairs["outcome_valid"] = np.isfinite(
        pairs[OUTCOME_COLUMN].to_numpy(
            dtype=float
        )
    )

    # --------------------------------------------------------
    # TIMESTAMP MAPPING AUDIT
    # --------------------------------------------------------

    feature_times = features[
        "time"
    ]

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

    pairs["verified_treatment_time"] = (
        treatment_times
    )

    pairs["verified_control_time"] = (
        control_times
    )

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
    # ANATOMY AVAILABILITY
    # --------------------------------------------------------

    unavailable_count = int(
        (~pairs["anatomy_available"]).sum()
    )

    focal_count_before_anatomy_filter = len(
        pairs
    )

    pairs["unavailable_anatomy_pair_count"] = (
        unavailable_count
    )

    pairs["focal_pair_count_before_anatomy_filter"] = (
        focal_count_before_anatomy_filter
    )

    pairs = pairs[
        pairs["anatomy_available"]
        & pairs["outcome_valid"]
    ].copy()

    pairs = pairs.reset_index(
        drop=True
    )

    print(
        "Pairs with both anatomy labels:",
        len(pairs),
    )

    print(
        "Unavailable anatomy pairs:",
        unavailable_count,
    )

    print(
        "Same-anatomy-regime pairs:",
        int(
            pairs["same_anatomy_regime"].sum()
        ),
    )

    print(
        "Different-anatomy-regime pairs:",
        int(
            (~pairs["same_anatomy_regime"]).sum()
        ),
    )

    print(
        "\nTreatment anatomy counts:"
    )

    print(
        pairs["treatment_anatomy_regime"]
        .value_counts()
        .to_string()
    )

    print(
        "\nControl anatomy counts:"
    )

    print(
        pairs["control_anatomy_regime"]
        .value_counts()
        .to_string()
    )

    return pairs


# ============================================================
# BLOCK BOOTSTRAP ENGINE
# ============================================================

def build_bootstrap_matrix(
    data,
    regime_column,
    outcome_column,
):

    block_ids = np.sort(
        data["time_block"].unique()
    )

    present_regimes = set(
        data[regime_column].unique()
    )

    regimes = [
        regime
        for regime in ANATOMY_ORDER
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

        block_idx = block_position[
            block_id
        ]

        regime_idx = regime_position[
            regime
        ]

        sums[
            block_idx,
            regime_idx
        ] += float(outcome)

        counts[
            block_idx,
            regime_idx
        ] += 1.0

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
    repetitions,
    seed,
):

    matrix = build_bootstrap_matrix(
        data,
        regime_column,
        outcome_column,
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

    rng = np.random.default_rng(
        seed
    )

    weights = rng.multinomial(
        n_blocks,
        np.full(
            n_blocks,
            1.0 / n_blocks,
        ),
        size=repetitions,
    ).astype(float)

    bootstrap_sums = (
        weights @ sums
    )

    bootstrap_counts = (
        weights @ counts
    )

    with np.errstate(
        divide="ignore",
        invalid="ignore",
    ):

        bootstrap_means = (
            bootstrap_sums
            / bootstrap_counts
        )

    observed_means = {}

    bootstrap_means_by_regime = {}

    for position, regime in enumerate(regimes):

        total_count = counts[
            :,
            position,
        ].sum()

        total_sum = sums[
            :,
            position,
        ].sum()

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
        bootstrap_contrast
        - observed_contrast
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
):

    estimates = []

    if sample_type == PRIMARY_SAMPLE:

        analysis_data = data[
            data["same_anatomy_regime"]
        ].copy()

        regime_column = (
            "treatment_anatomy_regime"
        )

    elif sample_type == SENSITIVITY_SAMPLE:

        analysis_data = data.copy()

        regime_column = (
            "treatment_anatomy_regime"
        )

    else:

        raise ValueError(
            f"Unknown sample type: {sample_type}"
        )

    analysis_data = analysis_data[
        analysis_data[regime_column].isin(
            ANATOMY_ORDER
        )
    ].copy()

    bootstrap = run_block_bootstrap(
        analysis_data,
        regime_column,
        OUTCOME_COLUMN,
        BOOTSTRAP_REPETITIONS,
        RANDOM_SEED
        + threshold * 100_000
        + horizon * 1_000
        + (
            1 if sample_type == PRIMARY_SAMPLE
            else 2
        ),
    )

    for regime in ANATOMY_ORDER:

        group = analysis_data[
            analysis_data[regime_column] == regime
        ]

        if len(group) == 0:
            continue

        values = group[
            OUTCOME_COLUMN
        ].to_numpy(
            dtype=float
        )

        n_pairs = len(group)

        n_blocks = group[
            "time_block"
        ].nunique()

        mean_difference = safe_mean(
            values
        )

        median_difference = safe_median(
            values
        )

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

            bootstrap_values = (
                bootstrap["bootstrap_means"][regime]
            )

            bootstrap_summary = (
                bootstrap_mean_summary(
                    bootstrap_values
                )
            )

        else:

            bootstrap_summary = {
                "ci_lower": np.nan,
                "ci_upper": np.nan,
                "bootstrap_valid": 0,
            }

        estimates.append({
            "threshold": threshold,
            "horizon_candles": horizon,
            "sample_type": sample_type,
            "anatomy_regime": regime,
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
):

    results = []

    if bootstrap is None:
        return results

    regimes = [
        regime
        for regime in ANATOMY_ORDER
        if regime in bootstrap["regimes"]
    ]

    observed_means = bootstrap[
        "observed_means"
    ]

    bootstrap_means = bootstrap[
        "bootstrap_means"
    ]

    for i in range(len(regimes)):

        for j in range(i + 1, len(regimes)):

            regime_a = regimes[i]

            regime_b = regimes[j]

            group_a = analysis_data[
                analysis_data[
                    "treatment_anatomy_regime"
                ] == regime_a
            ]

            group_b = analysis_data[
                analysis_data[
                    "treatment_anatomy_regime"
                ] == regime_b
            ]

            n_a = len(group_a)

            n_b = len(group_b)

            blocks_a = group_a[
                "time_block"
            ].nunique()

            blocks_b = group_b[
                "time_block"
            ].nunique()

            mean_a = observed_means[
                regime_a
            ]

            mean_b = observed_means[
                regime_b
            ]

            observed_contrast = (
                mean_a - mean_b
            )

            eligible = (
                n_a >= MIN_REGIME_PAIRS
                and n_b >= MIN_REGIME_PAIRS
                and blocks_a >= MIN_BOOTSTRAP_BLOCKS
                and blocks_b >= MIN_BOOTSTRAP_BLOCKS
            )

            if eligible:

                boot_a = bootstrap_means[
                    regime_a
                ]

                boot_b = bootstrap_means[
                    regime_b
                ]

                bootstrap_contrast = (
                    boot_a - boot_b
                )

                summary = (
                    bootstrap_contrast_summary(
                        observed_contrast,
                        bootstrap_contrast,
                    )
                )

            else:

                summary = {
                    "ci_lower": np.nan,
                    "ci_upper": np.nan,
                    "p_value": np.nan,
                    "bootstrap_valid": 0,
                }

            results.append({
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

    treatment_counts = (
        horizon_data[
            "treatment_anatomy_regime"
        ]
        .value_counts()
        .to_dict()
    )

    control_counts = (
        horizon_data[
            "control_anatomy_regime"
        ]
        .value_counts()
        .to_dict()
    )

    same_regime_count = int(
        horizon_data[
            "same_anatomy_regime"
        ].sum()
    )

    unavailable_count = int(
        horizon_data[
            "unavailable_anatomy_pair_count"
        ].iloc[0]
    )

    focal_pair_count = int(
        horizon_data[
            "focal_pair_count_before_anatomy_filter"
        ].iloc[0]
    )

    available_anatomy_count = len(
        horizon_data
    )

    return {
        "threshold": threshold,
        "horizon_candles": horizon,
        "focal_pairs_before_anatomy_filter": focal_pair_count,
        "pairs_with_available_anatomy": available_anatomy_count,
        "same_anatomy_pairs": same_regime_count,
        "different_anatomy_pairs": (
            available_anatomy_count - same_regime_count
        ),
        "unavailable_anatomy_pairs": unavailable_count,
        "treatment_anatomy_counts": json.dumps(
            treatment_counts,
            sort_keys=True,
        ),
        "control_anatomy_counts": json.dumps(
            control_counts,
            sort_keys=True,
        ),
        "feature_timestamp_mapping_passed": True,
    }


# ============================================================
# MAIN ANALYSIS
# ============================================================

def main():

    started_at = datetime.now(
        timezone.utc
    )

    print_header(
        "ATLAS V21.3.4 - PRIOR CANDLE ANATOMY ANALYSIS"
    )

    print(
        "Started:",
        started_at.isoformat(),
    )

    print(
        "Thresholds:",
        THRESHOLDS,
    )

    print(
        "Horizons:",
        HORIZONS,
    )

    print(
        "Primary threshold:",
        PRIMARY_THRESHOLD,
    )

    print(
        "Primary horizon:",
        PRIMARY_HORIZON,
    )

    print(
        "Anatomy categories:",
        ANATOMY_ORDER,
    )

    print(
        "Bootstrap repetitions:",
        BOOTSTRAP_REPETITIONS,
    )

    print(
        "Random seed:",
        RANDOM_SEED,
    )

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
            / f"v21_3_4_pairs_{threshold:03d}_anatomy.csv"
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
                f"THRESHOLD {threshold} | "
                f"HORIZON {horizon}"
            )

            print(
                "Focal pairs with available anatomy:",
                len(horizon_data),
            )

            if len(horizon_data) == 0:

                raise ValueError(
                    "No focal matched pairs with available "
                    "anatomy for "
                    f"threshold={threshold}, "
                    f"horizon={horizon}."
                )

            diagnostics = build_diagnostics(
                horizon_data,
                threshold,
                horizon,
            )

            all_diagnostics.append(
                diagnostics
            )

            # -----------------------------------------------
            # SAMPLE ANALYSIS
            # -----------------------------------------------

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
                )

                all_estimates.extend(
                    estimates
                )

                heterogeneity = (
                    calculate_heterogeneity(
                        analysis_data,
                        bootstrap,
                        threshold,
                        horizon,
                        sample_type,
                    )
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
                                "anatomy_regime",
                                "n_pairs",
                                "n_blocks",
                                "mean_difference_atr",
                                "ci_lower",
                                "ci_upper",
                                "eligible_for_inference",
                            ]
                        ].to_string(
                            index=False
                        )
                    )

                else:

                    print(
                        "No anatomy regime estimates."
                    )

                if heterogeneity:

                    heterogeneity_frame = pd.DataFrame(
                        heterogeneity
                    )

                    print(
                        "\nDirect anatomy heterogeneity comparisons:"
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
                        ].to_string(
                            index=False
                        )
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
            "No anatomy regime estimates were produced."
        )

    if heterogeneity_df.empty:

        raise RuntimeError(
            "No anatomy heterogeneity results were produced."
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
        / "v21_3_4_prior_candle_anatomy_estimates.csv"
    )

    heterogeneity_path = (
        RESULT_DIR
        / "v21_3_4_anatomy_heterogeneity.csv"
    )

    diagnostics_path = (
        AUDIT_DIR
        / "v21_3_4_input_diagnostics.csv"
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
        set(
            estimates_df["threshold"].unique()
        )
        == set(THRESHOLDS)
    )

    validation_checks[
        "all_horizons_present"
    ] = (
        set(
            estimates_df["horizon_candles"].unique()
        )
        == set(HORIZONS)
    )

    validation_checks[
        "all_sample_types_present"
    ] = (
        set(
            estimates_df["sample_type"].unique()
        )
        == {
            PRIMARY_SAMPLE,
            SENSITIVITY_SAMPLE,
        }
    )

    validation_checks[
        "all_anatomy_categories_defined"
    ] = (
        set(ANATOMY_ORDER)
        == {
            "Upper_Wick_Dominant",
            "Lower_Wick_Dominant",
            "Small_Body",
            "Strong_Body",
            "Balanced",
        }
    )

    validation_checks[
        "no_unrecognized_anatomy_categories"
    ] = (
        set(
            estimates_df["anatomy_regime"].unique()
        ).issubset(
            set(ANATOMY_ORDER)
        )
    )

    validation_checks[
        "no_nonfinite_observed_means"
    ] = bool(
        np.isfinite(
            estimates_df[
                "mean_difference_atr"
            ].to_numpy(
                dtype=float
            )
        ).all()
    )

    validation_checks[
        "holm_values_in_valid_range"
    ] = bool(
        heterogeneity_df[
            "p_value_holm"
        ]
        .dropna()
        .between(
            0.0,
            1.0,
        )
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
        "unavailable_anatomy_counts_recorded"
    ] = (
        "unavailable_anatomy_pairs"
        in diagnostics_df.columns
    )

    validation_checks[
        "unavailable_anatomy_counts_nonnegative"
    ] = bool(
        (
            diagnostics_df[
                "unavailable_anatomy_pairs"
            ] >= 0
        ).all()
    )

    validation_checks[
        "bootstrap_repetitions_correct"
    ] = (
        BOOTSTRAP_REPETITIONS == 10_000
    )

    validation_checks[
        "anatomy_thresholds_unchanged"
    ] = (
        SMALL_BODY_THRESHOLD == 0.30
        and STRONG_BODY_THRESHOLD == 0.70
        and LONG_WICK_THRESHOLD == 0.50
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

    finished_at = datetime.now(
        timezone.utc
    )

    manifest = {
        "project": "ATLAS",
        "analysis": "V21.3.4",
        "title": "Prior Candle Anatomy Analysis",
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
        "anatomy_feature_columns": ANATOMY_FEATURE_COLUMNS,
        "anatomy_categories": {
            "Upper_Wick_Dominant": (
                "Upper wick ratio >= 0.50 and greater "
                "than lower wick ratio."
            ),
            "Lower_Wick_Dominant": (
                "Lower wick ratio >= 0.50 and greater "
                "than upper wick ratio."
            ),
            "Small_Body": (
                "Body ratio <= 0.30, provided neither "
                "wick-dominance category applies."
            ),
            "Strong_Body": (
                "Body ratio >= 0.70, provided neither "
                "wick-dominance category applies."
            ),
            "Balanced": (
                "All remaining valid anatomy observations."
            ),
        },
        "classification_priority": [
            "Upper_Wick_Dominant",
            "Lower_Wick_Dominant",
            "Small_Body",
            "Strong_Body",
            "Balanced",
        ],
        "small_body_threshold": SMALL_BODY_THRESHOLD,
        "strong_body_threshold": STRONG_BODY_THRESHOLD,
        "long_wick_threshold": LONG_WICK_THRESHOLD,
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
            "Direct difference between anatomy-regime-specific "
            "mean matched treatment-control differences"
        ),
        "heterogeneity_p_value_method": (
            "Exploratory null-centred block-bootstrap "
            "deviation test"
        ),
        "multiple_testing_correction": (
            "Holm-Bonferroni within each threshold, "
            "horizon and sample family"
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
            "Anatomy categories are fixed descriptive classifications, not optimized trading thresholds.",
            "Same-anatomy matching changes the analysed sample.",
            "All-pairs sensitivity groups by treatment anatomy, not both anatomies.",
            "Bootstrap p-values are exploratory and should not be treated as definitive small-sample inference.",
            "Anatomical wick patterns do not prove buyer or seller intent.",
            "Associations do not establish causality or trading profitability.",
            "Transaction costs and execution constraints are not evaluated.",
        ],
    }

    manifest_path = (
        MANIFEST_DIR
        / "v21_3_4_manifest.json"
    )

    manifest = json_safe(
        manifest
    )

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
        "ATLAS V21.3.4 COMPLETE"
    )

    print(
        "Estimates:",
        estimates_path,
    )

    print(
        "Heterogeneity:",
        heterogeneity_path,
    )

    print(
        "Diagnostics:",
        diagnostics_path,
    )

    print(
        "Manifest:",
        manifest_path,
    )

    print(
        "Estimates rows:",
        len(estimates_df),
    )

    print(
        "Heterogeneity rows:",
        len(heterogeneity_df),
    )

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
            "V21.3.4 validation failed."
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