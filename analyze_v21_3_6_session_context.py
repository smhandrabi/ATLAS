from pathlib import Path
from datetime import datetime, timezone
import json
import warnings

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V21.3.6
# SESSION CONTEXT ANALYSIS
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
    / "session_context"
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
RANDOM_SEED = 2_136_001

MIN_REGIME_PAIRS = 10
MIN_BOOTSTRAP_BLOCKS = 10

SESSION_ORDER = [
    "Asia",
    "London",
    "London_NewYork_Overlap",
    "NewYork",
]

NON_INFERENTIAL_SESSIONS = [
    "Other",
]

PRIMARY_SAMPLE = "SAME_SESSION"

SENSITIVITY_SAMPLE = (
    "ALL_PAIRS_BY_TREATMENT_SESSION"
)

OUTCOME_COLUMN = "difference_forward_return_atr"

SESSION_COLUMN = "session"


# ============================================================
# REQUIRED COLUMNS
# ============================================================

REQUIRED_FEATURE_COLUMNS = [
    "time",
    SESSION_COLUMN,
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
# SESSION UTILITIES
# ============================================================

def validate_session_labels(session_values):

    recognized = set(
        SESSION_ORDER
        + NON_INFERENTIAL_SESSIONS
    )

    observed = set(
        pd.Series(session_values)
        .dropna()
        .astype(str)
        .unique()
    )

    unknown = observed - recognized

    if unknown:

        raise ValueError(
            f"Unrecognized session labels: {sorted(unknown)}"
        )

    return True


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

    features[SESSION_COLUMN] = (
        features[SESSION_COLUMN]
        .fillna("Unavailable")
        .astype(str)
        .str.strip()
    )

    validate_session_labels(
        features[SESSION_COLUMN]
    )

    print(
        "Timestamp validation: PASSED"
    )

    print("\nSession counts:")

    print(
        features[SESSION_COLUMN]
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

    print(
        "Original matched rows:",
        original_count,
    )

    print(
        "Focal valid matched rows:",
        len(pairs),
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
    # ATTACH SESSION LABELS
    # --------------------------------------------------------

    sessions = features[
        SESSION_COLUMN
    ].to_numpy(
        dtype=object
    )

    pairs["treatment_session"] = sessions[
        treatment_indices
    ]

    pairs["control_session"] = sessions[
        control_indices
    ]

    pairs["same_session"] = (
        pairs["treatment_session"]
        == pairs["control_session"]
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
    # SESSION AVAILABILITY
    # --------------------------------------------------------

    pairs["treatment_session_available"] = (
        pairs["treatment_session"].isin(
            SESSION_ORDER
        )
    )

    pairs["control_session_available"] = (
        pairs["control_session"].isin(
            SESSION_ORDER
        )
    )

    pairs["both_sessions_inferential"] = (
        pairs["treatment_session_available"]
        & pairs["control_session_available"]
    )

    print("\nTreatment session counts:")

    print(
        pairs["treatment_session"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nControl session counts:")

    print(
        pairs["control_session"]
        .value_counts(dropna=False)
        .to_string()
    )

    print(
        "\nSame-session pairs:",
        int(pairs["same_session"].sum()),
    )

    print(
        "Pairs involving Other or unavailable session:",
        int(
            (~pairs["both_sessions_inferential"]).sum()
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
# SESSION ESTIMATES
# ============================================================

def calculate_session_estimates(
    data,
    threshold,
    horizon,
    sample_type,
):

    estimates = []

    regime_column = "treatment_session"

    if sample_type == PRIMARY_SAMPLE:

        analysis_data = data[
            data["same_session"]
            & data["both_sessions_inferential"]
        ].copy()

    elif sample_type == SENSITIVITY_SAMPLE:

        analysis_data = data[
            data["treatment_session_available"]
        ].copy()

    else:

        raise ValueError(
            f"Unknown sample type: {sample_type}"
        )

    analysis_data = analysis_data[
        analysis_data[regime_column].isin(
            SESSION_ORDER
        )
    ].copy()

    bootstrap = run_block_bootstrap(
        analysis_data,
        regime_column,
        OUTCOME_COLUMN,
        SESSION_ORDER,
        BOOTSTRAP_REPETITIONS,
        RANDOM_SEED
        + threshold * 100_000
        + horizon * 1_000
        + (
            1 if sample_type == PRIMARY_SAMPLE
            else 2
        ),
    )

    for session_name in SESSION_ORDER:

        group = analysis_data[
            analysis_data[regime_column] == session_name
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
            and session_name in bootstrap["bootstrap_means"]
        ):

            bootstrap_summary = bootstrap_mean_summary(
                bootstrap["bootstrap_means"][session_name]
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
            "session": session_name,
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
# DIRECT SESSION HETEROGENEITY TESTS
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

    regime_column = "treatment_session"

    regimes = [
        session_name
        for session_name in SESSION_ORDER
        if session_name in bootstrap["regimes"]
    ]

    observed_means = bootstrap["observed_means"]

    bootstrap_means = bootstrap["bootstrap_means"]

    for i in range(len(regimes)):

        for j in range(i + 1, len(regimes)):

            session_a = regimes[i]

            session_b = regimes[j]

            group_a = analysis_data[
                analysis_data[regime_column] == session_a
            ]

            group_b = analysis_data[
                analysis_data[regime_column] == session_b
            ]

            n_a = len(group_a)

            n_b = len(group_b)

            blocks_a = group_a[
                "time_block"
            ].nunique()

            blocks_b = group_b[
                "time_block"
            ].nunique()

            mean_a = observed_means[session_a]

            mean_b = observed_means[session_b]

            observed_contrast = mean_a - mean_b

            eligible = (
                n_a >= MIN_REGIME_PAIRS
                and n_b >= MIN_REGIME_PAIRS
                and blocks_a >= MIN_BOOTSTRAP_BLOCKS
                and blocks_b >= MIN_BOOTSTRAP_BLOCKS
            )

            if eligible:

                bootstrap_contrast = (
                    bootstrap_means[session_a]
                    - bootstrap_means[session_b]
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
                "threshold": threshold,
                "horizon_candles": horizon,
                "sample_type": sample_type,
                "session_a": session_a,
                "session_b": session_b,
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
# HORIZON-SPECIFIC DIAGNOSTICS
# ============================================================

def build_diagnostics(
    horizon_all,
    horizon_available,
    threshold,
    horizon,
):

    treatment_counts = (
        horizon_all["treatment_session"]
        .value_counts(dropna=False)
        .to_dict()
    )

    control_counts = (
        horizon_all["control_session"]
        .value_counts(dropna=False)
        .to_dict()
    )

    same_session_counts = (
        horizon_all.groupby(
            "treatment_session",
            dropna=False,
        )["same_session"]
        .agg(["sum", "count"])
        .to_dict(orient="index")
    )

    inferential_treatment_counts = int(
        horizon_all[
            "treatment_session_available"
        ].sum()
    )

    inferential_control_counts = int(
        horizon_all[
            "control_session_available"
        ].sum()
    )

    # FIX:
    # Apply the combined Boolean condition to the DataFrame.
    # The previous version accidentally used the string
    # "same_session" as part of a bitwise AND operation.

    same_session_inferential = horizon_all[
        horizon_all["same_session"]
        & horizon_all["both_sessions_inferential"]
    ]

    return {
        "threshold": threshold,
        "horizon_candles": horizon,
        "focal_valid_pairs": len(horizon_all),
        "pairs_with_inferential_treatment_session": (
            inferential_treatment_counts
        ),
        "pairs_with_inferential_control_session": (
            inferential_control_counts
        ),
        "pairs_with_both_inferential_sessions": int(
            horizon_all[
                "both_sessions_inferential"
            ].sum()
        ),
        "pairs_with_other_or_unavailable_session": int(
            (~horizon_all["both_sessions_inferential"]).sum()
        ),
        "same_session_pairs_all_labels": int(
            horizon_all["same_session"].sum()
        ),
        "same_session_pairs_inferential": len(
            same_session_inferential
        ),
        "different_session_pairs": int(
            (~horizon_all["same_session"]).sum()
        ),
        "treatment_session_counts": json.dumps(
            treatment_counts,
            sort_keys=True,
        ),
        "control_session_counts": json.dumps(
            control_counts,
            sort_keys=True,
        ),
        "same_session_counts": json.dumps(
            same_session_counts,
            sort_keys=True,
        ),
        "analysed_pairs_with_inferential_treatment_session": (
            len(horizon_available)
        ),
        "feature_timestamp_mapping_passed": True,
    }


# ============================================================
# MAIN ANALYSIS
# ============================================================

def main():

    started_at = datetime.now(timezone.utc)

    print_header(
        "ATLAS V21.3.6 - SESSION CONTEXT ANALYSIS"
    )

    print(
        "Started:",
        started_at.isoformat(),
    )

    print("Thresholds:", THRESHOLDS)

    print("Horizons:", HORIZONS)

    print("Primary threshold:", PRIMARY_THRESHOLD)

    print("Primary horizon:", PRIMARY_HORIZON)

    print("Inferential sessions:", SESSION_ORDER)

    print(
        "Non-inferential sessions:",
        NON_INFERENTIAL_SESSIONS,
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
            / f"v21_3_6_pairs_{threshold:03d}_session.csv"
        )

        prepared.to_csv(
            prepared_path,
            index=False,
        )

        # ----------------------------------------------------
        # HORIZON LOOP
        # ----------------------------------------------------

        for horizon in HORIZONS:

            horizon_all = prepared[
                prepared["horizon_candles"] == horizon
            ].copy()

            horizon_available = horizon_all[
                horizon_all["treatment_session_available"]
            ].copy()

            print_header(
                f"THRESHOLD {threshold} | HORIZON {horizon}"
            )

            print(
                "Focal valid pairs:",
                len(horizon_all),
            )

            print(
                "Pairs with inferential treatment session:",
                len(horizon_available),
            )

            if len(horizon_all) == 0:

                raise ValueError(
                    "No focal matched pairs for "
                    f"threshold={threshold}, "
                    f"horizon={horizon}."
                )

            diagnostics = build_diagnostics(
                horizon_all,
                horizon_available,
                threshold,
                horizon,
            )

            all_diagnostics.append(
                diagnostics
            )

            # -----------------------------------------------
            # PRIMARY AND SENSITIVITY ANALYSES
            # -----------------------------------------------

            for sample_type in [
                PRIMARY_SAMPLE,
                SENSITIVITY_SAMPLE,
            ]:

                (
                    estimates,
                    bootstrap,
                    analysis_data,
                ) = calculate_session_estimates(
                    horizon_all,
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
                                "session",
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
                        "No session estimates."
                    )

                if heterogeneity:

                    heterogeneity_frame = pd.DataFrame(
                        heterogeneity
                    )

                    print(
                        "\nDirect session heterogeneity comparisons:"
                    )

                    print(
                        heterogeneity_frame[
                            [
                                "session_a",
                                "session_b",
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
            "No session estimates were produced."
        )

    if heterogeneity_df.empty:

        raise RuntimeError(
            "No session heterogeneity results were produced."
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
        / "v21_3_6_session_context_estimates.csv"
    )

    heterogeneity_path = (
        RESULT_DIR
        / "v21_3_6_session_heterogeneity.csv"
    )

    diagnostics_path = (
        AUDIT_DIR
        / "v21_3_6_input_diagnostics.csv"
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
        "all_inferential_sessions_defined"
    ] = (
        set(SESSION_ORDER)
        == {
            "Asia",
            "London",
            "London_NewYork_Overlap",
            "NewYork",
        }
    )

    validation_checks[
        "no_unrecognized_estimate_sessions"
    ] = (
        set(estimates_df["session"].unique())
        .issubset(set(SESSION_ORDER))
    )

    validation_checks[
        "other_excluded_from_inference"
    ] = (
        not estimates_df["session"].isin(
            NON_INFERENTIAL_SESSIONS
        ).any()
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
        "session_diagnostics_recorded"
    ] = (
        "treatment_session_counts"
        in diagnostics_df.columns
        and "control_session_counts"
        in diagnostics_df.columns
        and "same_session_counts"
        in diagnostics_df.columns
    )

    validation_checks[
        "diagnostics_are_horizon_specific"
    ] = (
        len(diagnostics_df)
        == len(THRESHOLDS) * len(HORIZONS)
    )

    validation_checks[
        "session_pair_counts_nonnegative"
    ] = bool(
        (
            diagnostics_df[
                "focal_valid_pairs"
            ] >= 0
        ).all()
        and (
            diagnostics_df[
                "same_session_pairs_inferential"
            ] >= 0
        ).all()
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
        "direct_session_comparisons_present"
    ] = (
        not heterogeneity_df.empty
        and heterogeneity_df[
            "session_a"
        ].notna().all()
        and heterogeneity_df[
            "session_b"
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
        "analysis": "V21.3.6",
        "title": "Session Context Analysis",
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
        "session_feature": SESSION_COLUMN,
        "inferential_sessions": SESSION_ORDER,
        "non_inferential_sessions": NON_INFERENTIAL_SESSIONS,
        "session_definitions": (
            "Session labels are inherited unchanged from "
            "the V21.3.1 contextual feature file."
        ),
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
            "Direct difference between session-specific "
            "mean matched treatment-control differences."
        ),
        "heterogeneity_p_value_method": (
            "Exploratory null-centred block-bootstrap "
            "deviation test."
        ),
        "multiple_testing_correction": (
            "Holm-Bonferroni within each threshold, "
            "horizon and sample family."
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
        "eligible_session_estimates": int(
            estimates_df[
                "eligible_for_inference"
            ].sum()
        ),
        "ineligible_session_estimates": int(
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
            "Session labels are operational proxies inherited from V21.3.1.",
            "London and New York session definitions are timezone-aware and may shift with daylight-saving time.",
            "Other observations are retained in diagnostics but excluded from inferential session estimates.",
            "Same-session matching changes the analysed sample.",
            "All-pairs sensitivity groups by treatment session, not both treatment and control sessions.",
            "Bootstrap p-values are exploratory and should not be treated as definitive small-sample inference.",
            "Associations do not establish causality or trading profitability.",
            "Transaction costs and execution constraints are not evaluated.",
        ],
    }

    manifest_path = (
        MANIFEST_DIR
        / "v21_3_6_manifest.json"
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
        "ATLAS V21.3.6 COMPLETE"
    )

    print("Estimates:", estimates_path)

    print("Heterogeneity:", heterogeneity_path)

    print("Diagnostics:", diagnostics_path)

    print("Manifest:", manifest_path)

    print("Estimates rows:", len(estimates_df))

    print("Heterogeneity rows:", len(heterogeneity_df))

    print("Diagnostics rows:", len(diagnostics_df))

    print(
        "Eligible session estimates:",
        manifest["eligible_session_estimates"],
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
            "V21.3.6 validation failed."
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