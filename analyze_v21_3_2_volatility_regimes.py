from pathlib import Path
from itertools import combinations
from datetime import datetime, timezone
import json
import hashlib
import warnings

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V21.3.2
# VOLATILITY REGIME ANALYSIS
# ============================================================

VERSION = "V21.3.2"

BASE = Path("data/processed/v21")

FEATURE_FILE = (
    BASE
    / "v21_3/features/"
    / "XAUUSD_M5_contextual_features.csv"
)

PAIR_DIR = (
    BASE
    / "v21_2/"
    / "matched_controls_v21_2_6_1/audits"
)

OUTPUT_DIR = (
    BASE
    / "v21_3/"
    / "volatility_regimes"
)

RESULT_DIR = OUTPUT_DIR / "results"
AUDIT_DIR = OUTPUT_DIR / "audits"
MANIFEST_DIR = OUTPUT_DIR / "manifests"

THRESHOLDS = [25, 35]

HORIZONS = [3, 6]

EVENT_TYPE = "APPROACH_050"
EVENT_SIDE = "FROM_BELOW"
SPECIFICATION = "TOTAL_ASSOCIATION"

REGIMES = [
    "Q1_Low",
    "Q2_Lower_Middle",
    "Q3_Upper_Middle",
    "Q4_High",
]

N_BOOTSTRAP = 10_000
RANDOM_SEED = 2132001

MIN_REGIME_PAIRS = 10

CONFIDENCE_LEVEL = 0.95

EXPECTED_FEATURE_ROWS = 135_618

PAIR_COLUMNS = [
    "treatment_index",
    "control_index",
    "time_block",
    "segment_id",
    "treatment_time",
    "control_time",
    "horizon_candles",
    "valid_pair",
    "difference_forward_return_atr",
    "threshold",
    "event_type",
    "event_side",
    "specification",
]

FEATURE_COLUMNS = [
    "time",
    "volatility_regime",
    "pre_m5_context_available",
    "volatility_threshold_available",
]


# ============================================================
# DIRECTORY SETUP
# ============================================================

for directory in [
    RESULT_DIR,
    AUDIT_DIR,
    MANIFEST_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# UTILITIES
# ============================================================

def print_header(title):

    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def holm_adjust(p_values):

    """
    Holm step-down family-wise error correction.
    """

    p_values = np.asarray(
        p_values,
        dtype=float
    )

    adjusted = np.full(
        len(p_values),
        np.nan
    )

    valid = np.isfinite(p_values)

    if not valid.any():

        return adjusted

    indices = np.where(valid)[0]

    values = p_values[valid]

    order = np.argsort(values)

    sorted_values = values[order]

    m = len(sorted_values)

    corrected = np.empty(m)

    running_max = 0.0

    for rank, value in enumerate(sorted_values):

        candidate = min(
            1.0,
            (m - rank) * value
        )

        running_max = max(
            running_max,
            candidate
        )

        corrected[rank] = running_max

    original_positions = indices[order]

    adjusted[original_positions] = corrected

    return adjusted


def bootstrap_summary(values):

    values = np.asarray(
        values,
        dtype=float
    )

    values = values[np.isfinite(values)]

    if len(values) == 0:

        return {
            "count": 0,
            "mean": np.nan,
            "median": np.nan,
            "positive_fraction": np.nan,
            "std": np.nan,
        }

    return {
        "count": int(len(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "positive_fraction": float(
            np.mean(values > 0)
        ),
        "std": float(
            np.std(values, ddof=1)
        ) if len(values) > 1 else np.nan,
    }


# ============================================================
# LOAD AND VALIDATE FEATURES
# ============================================================

def load_features():

    print_header("LOADING CONTEXTUAL FEATURES")

    if not FEATURE_FILE.exists():

        raise FileNotFoundError(
            FEATURE_FILE
        )

    features = pd.read_csv(
        FEATURE_FILE,
        usecols=FEATURE_COLUMNS
    )

    print(
        "Feature observations:",
        len(features)
    )

    if len(features) != EXPECTED_FEATURE_ROWS:

        raise ValueError(
            "Unexpected feature row count."
        )

    features["time"] = pd.to_datetime(
        features["time"],
        utc=True,
        errors="raise"
    )

    if not features["time"].is_monotonic_increasing:

        raise ValueError(
            "Feature timestamps are not chronological."
        )

    if features["time"].duplicated().any():

        raise ValueError(
            "Duplicate feature timestamps detected."
        )

    if features["volatility_regime"].isna().any():

        raise ValueError(
            "Missing volatility regime labels."
        )

    if not set(
        features["volatility_regime"].unique()
    ).issubset(
        set(REGIMES + ["Unavailable"])
    ):

        raise ValueError(
            "Unexpected volatility regime labels."
        )

    print("\nRegime distribution:")

    print(
        features["volatility_regime"]
        .value_counts()
        .to_string()
    )

    print("\nContext availability:")

    print(
        features[
            "pre_m5_context_available"
        ].value_counts().to_string()
    )

    print("\nThreshold availability:")

    print(
        features[
            "volatility_threshold_available"
        ].value_counts().to_string()
    )

    return features


# ============================================================
# LOAD MATCHED PAIRS
# ============================================================

def load_pairs(threshold, features):

    print_header(
        f"LOADING MATCHED PAIRS: {threshold}"
    )

    path = (
        PAIR_DIR
        / f"v21_2_6_1_matched_pairs_{threshold:03d}.csv"
    )

    if not path.exists():

        raise FileNotFoundError(path)

    pairs = pd.read_csv(
        path,
        usecols=PAIR_COLUMNS
    )

    initial_count = len(pairs)

    pairs = pairs[
        (pairs["event_type"] == EVENT_TYPE)
        & (pairs["event_side"] == EVENT_SIDE)
        & (
            pairs["specification"]
            == SPECIFICATION
        )
        & (
            pairs["horizon_candles"].isin(
                HORIZONS
            )
        )
        & (
            pairs["valid_pair"]
            == True
        )
    ].copy()

    pairs["treatment_index"] = (
        pairs["treatment_index"].astype(int)
    )

    pairs["control_index"] = (
        pairs["control_index"].astype(int)
    )

    pairs["time_block"] = (
        pairs["time_block"].astype(int)
    )

    pairs["treatment_time"] = pd.to_datetime(
        pairs["treatment_time"],
        utc=True
    )

    pairs["control_time"] = pd.to_datetime(
        pairs["control_time"],
        utc=True
    )

    # --------------------------------------------------------
    # Positional mapping
    # --------------------------------------------------------

    feature_times = features["time"]

    treatment_indices = pairs[
        "treatment_index"
    ].to_numpy()

    control_indices = pairs[
        "control_index"
    ].to_numpy()

    if (
        treatment_indices.min() < 0
        or control_indices.min() < 0
        or treatment_indices.max() >= len(features)
        or control_indices.max() >= len(features)
    ):

        raise ValueError(
            "Matched-pair index outside feature bounds."
        )

    pairs["treatment_feature_time"] = (
        feature_times.iloc[
            treatment_indices
        ].to_numpy()
    )

    pairs["control_feature_time"] = (
        feature_times.iloc[
            control_indices
        ].to_numpy()
    )

    # --------------------------------------------------------
    # Timestamp alignment
    # --------------------------------------------------------

    treatment_mismatches = (
        pairs["treatment_time"]
        != pairs["treatment_feature_time"]
    ).sum()

    control_mismatches = (
        pairs["control_time"]
        != pairs["control_feature_time"]
    ).sum()

    if treatment_mismatches != 0:

        raise ValueError(
            "Treatment timestamp alignment failed."
        )

    if control_mismatches != 0:

        raise ValueError(
            "Control timestamp alignment failed."
        )

    # --------------------------------------------------------
    # Map regimes and context availability
    # --------------------------------------------------------

    regime_values = (
        features["volatility_regime"]
        .to_numpy()
    )

    context_values = (
        features["pre_m5_context_available"]
        .to_numpy()
    )

    threshold_values = (
        features["volatility_threshold_available"]
        .to_numpy()
    )

    pairs["treatment_regime"] = (
        regime_values[treatment_indices]
    )

    pairs["control_regime"] = (
        regime_values[control_indices]
    )

    pairs["treatment_context_available"] = (
        context_values[treatment_indices]
    )

    pairs["control_context_available"] = (
        context_values[control_indices]
    )

    pairs["treatment_threshold_available"] = (
        threshold_values[treatment_indices]
    )

    pairs["control_threshold_available"] = (
        threshold_values[control_indices]
    )

    # --------------------------------------------------------
    # Validate context
    # --------------------------------------------------------

    invalid_context = (
        (pairs["treatment_context_available"] != 1)
        | (pairs["control_context_available"] != 1)
        | (pairs["treatment_threshold_available"] != 1)
        | (pairs["control_threshold_available"] != 1)
    )

    invalid_regime = (
        ~pairs["treatment_regime"].isin(REGIMES)
        | ~pairs["control_regime"].isin(REGIMES)
    )

    invalid_outcome = (
        ~np.isfinite(
            pairs["difference_forward_return_atr"]
        )
    )

    excluded = (
        invalid_context
        | invalid_regime
        | invalid_outcome
    )

    audit = {
        "threshold": threshold,
        "input_rows": int(initial_count),
        "focal_valid_rows": int(len(pairs)),
        "excluded_invalid_context": int(
            invalid_context.sum()
        ),
        "excluded_invalid_regime": int(
            invalid_regime.sum()
        ),
        "excluded_invalid_outcome": int(
            invalid_outcome.sum()
        ),
        "timestamp_mismatches_treatment": int(
            treatment_mismatches
        ),
        "timestamp_mismatches_control": int(
            control_mismatches
        ),
    }

    pairs = pairs.loc[
        ~excluded
    ].copy()

    pairs["same_regime"] = (
        pairs["treatment_regime"]
        == pairs["control_regime"]
    )

    pairs["analysis_difference"] = (
        pairs["difference_forward_return_atr"]
    )

    print("\nPair audit:")

    for key, value in audit.items():

        print(f"{key}: {value}")

    print("\nRemaining pairs by horizon:")

    print(
        pairs.groupby(
            "horizon_candles"
        ).size().to_string()
    )

    print("\nSame-regime matching:")

    print(
        pairs.groupby(
            "horizon_candles"
        )["same_regime"]
        .agg(["count", "sum", "mean"])
        .to_string()
    )

    return pairs, audit


# ============================================================
# CLUSTER BOOTSTRAP
# ============================================================

def cluster_bootstrap(
    data,
    regime_column,
    repetitions,
    seed
):

    """
    Resample entire time blocks.

    Each bootstrap draw samples the observed number of
    unique time blocks with replacement.

    Regime-specific estimates are calculated from the
    resampled block-level sums and counts.
    """

    rng = np.random.default_rng(seed)

    data = data.copy()

    data = data[
        data[regime_column].isin(REGIMES)
    ].copy()

    data = data[
        np.isfinite(
            data["analysis_difference"]
        )
    ].copy()

    if len(data) == 0:

        raise ValueError(
            "No observations available for bootstrap."
        )

    block_table = (
        data.groupby(
            ["time_block", regime_column]
        )["analysis_difference"]
        .agg(["sum", "count"])
        .reset_index()
    )

    blocks = np.sort(
        block_table["time_block"].unique()
    )

    block_count = len(blocks)

    if block_count < 10:

        raise ValueError(
            "Insufficient time blocks for bootstrap."
        )

    sums = np.zeros(
        (block_count, len(REGIMES))
    )

    counts = np.zeros(
        (block_count, len(REGIMES))
    )

    block_lookup = {
        block: position
        for position, block in enumerate(blocks)
    }

    regime_lookup = {
        regime: position
        for position, regime in enumerate(REGIMES)
    }

    for row in block_table.itertuples(
        index=False
    ):

        block_position = block_lookup[
            row.time_block
        ]

        regime_position = regime_lookup[
            getattr(row, regime_column)
        ]

        sums[
            block_position,
            regime_position
        ] = row.sum

        counts[
            block_position,
            regime_position
        ] = row.count

    observed_sums = sums.sum(axis=0)

    observed_counts = counts.sum(axis=0)

    observed_means = np.divide(
        observed_sums,
        observed_counts,
        out=np.full(len(REGIMES), np.nan),
        where=observed_counts > 0
    )

    bootstrap_means = np.full(
        (repetitions, len(REGIMES)),
        np.nan
    )

    for iteration in range(repetitions):

        sampled_positions = rng.integers(
            0,
            block_count,
            size=block_count
        )

        sampled_sums = sums[
            sampled_positions
        ].sum(axis=0)

        sampled_counts = counts[
            sampled_positions
        ].sum(axis=0)

        bootstrap_means[iteration] = (
            np.divide(
                sampled_sums,
                sampled_counts,
                out=np.full(
                    len(REGIMES),
                    np.nan
                ),
                where=sampled_counts > 0
            )
        )

    return {
        "blocks": blocks,
        "observed_means": observed_means,
        "observed_counts": observed_counts,
        "bootstrap_means": bootstrap_means,
        "block_count": block_count,
    }


# ============================================================
# REGIME ESTIMATES
# ============================================================

def calculate_regime_estimates(
    data,
    regime_column,
    bootstrap_result,
    threshold,
    horizon,
    sample_type
):

    rows = []

    bootstrap_means = (
        bootstrap_result["bootstrap_means"]
    )

    for position, regime in enumerate(REGIMES):

        subset = data[
            data[regime_column] == regime
        ]

        values = (
            subset["analysis_difference"]
            .to_numpy(dtype=float)
        )

        stats = bootstrap_summary(values)

        regime_bootstrap = (
            bootstrap_means[:, position]
        )

        regime_bootstrap = (
            regime_bootstrap[
                np.isfinite(regime_bootstrap)
            ]
        )

        if (
            len(values) < MIN_REGIME_PAIRS
            or len(regime_bootstrap) == 0
        ):

            lower = np.nan
            upper = np.nan

        else:

            alpha = (
                1.0 - CONFIDENCE_LEVEL
            )

            lower, upper = np.quantile(
                regime_bootstrap,
                [
                    alpha / 2,
                    1 - alpha / 2
                ]
            )

        rows.append({

            "threshold": threshold,

            "horizon_candles": horizon,

            "sample_type": sample_type,

            "regime": regime,

            "matched_pairs": stats["count"],

            "unique_time_blocks": int(
                subset["time_block"].nunique()
            ),

            "mean_difference_atr": stats["mean"],

            "median_difference_atr": stats["median"],

            "positive_difference_fraction": (
                stats["positive_fraction"]
            ),

            "std_difference_atr": stats["std"],

            "bootstrap_ci_lower": lower,

            "bootstrap_ci_upper": upper,

            "bootstrap_repetitions": (
                len(regime_bootstrap)
            ),

        })

    return pd.DataFrame(rows)


# ============================================================
# DIRECT HETEROGENEITY TESTS
# ============================================================

def calculate_heterogeneity(
    data,
    bootstrap_result,
    threshold,
    horizon,
    sample_type
):

    """
    Direct pairwise tests of differences between
    regime-specific treatment-control effects.

    Contrast:
        Mean effect in regime A
        minus
        Mean effect in regime B.

    The bootstrap resamples time blocks jointly,
    preserving the dependence between regime estimates.
    """

    observed = (
        bootstrap_result["observed_means"]
    )

    boot = (
        bootstrap_result["bootstrap_means"]
    )

    rows = []

    raw_p_values = []

    pending_rows = []

    alpha = 1.0 - CONFIDENCE_LEVEL

    for first, second in combinations(
        range(len(REGIMES)),
        2
    ):

        first_regime = REGIMES[first]

        second_regime = REGIMES[second]

        first_count = int(
            (
                data["analysis_regime"]
                == first_regime
            ).sum()
        )

        second_count = int(
            (
                data["analysis_regime"]
                == second_regime
            ).sum()
        )

        first_mean = observed[first]

        second_mean = observed[second]

        contrast = (
            first_mean - second_mean
        )

        bootstrap_contrast = (
            boot[:, first] - boot[:, second]
        )

        bootstrap_contrast = (
            bootstrap_contrast[
                np.isfinite(bootstrap_contrast)
            ]
        )

        if (
            first_count < MIN_REGIME_PAIRS
            or second_count < MIN_REGIME_PAIRS
            or not np.isfinite(contrast)
            or len(bootstrap_contrast) < 100
        ):

            lower = np.nan
            upper = np.nan
            p_value = np.nan

        else:

            lower, upper = np.quantile(
                bootstrap_contrast,
                [
                    alpha / 2,
                    1 - alpha / 2
                ]
            )

            # Centered cluster-bootstrap null distribution.
            centered = (
                bootstrap_contrast - contrast
            )

            p_value = (
                1
                + np.sum(
                    np.abs(centered)
                    >= abs(contrast)
                )
            ) / (
                len(centered) + 1
            )

        row = {

            "threshold": threshold,

            "horizon_candles": horizon,

            "sample_type": sample_type,

            "regime_a": first_regime,

            "regime_b": second_regime,

            "pairs_a": first_count,

            "pairs_b": second_count,

            "effect_a": first_mean,

            "effect_b": second_mean,

            "effect_difference_a_minus_b": contrast,

            "bootstrap_ci_lower": lower,

            "bootstrap_ci_upper": upper,

            "bootstrap_p_value": p_value,

        }

        pending_rows.append(row)

        raw_p_values.append(p_value)

    adjusted = holm_adjust(
        raw_p_values
    )

    for row, adjusted_p in zip(
        pending_rows,
        adjusted
    ):

        row["holm_adjusted_p_value"] = (
            adjusted_p
        )

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# ANALYSIS DRIVER
# ============================================================

def run_analysis(
    pairs,
    threshold,
    horizon,
    sample_type,
    regime_column,
    seed
):

    data = pairs[
        pairs["horizon_candles"] == horizon
    ].copy()

    data = data[
        data[regime_column].isin(REGIMES)
    ].copy()

    if sample_type == "SAME_REGIME":

        data = data[
            data["treatment_regime"]
            == data["control_regime"]
        ].copy()

        data["analysis_regime"] = (
            data["treatment_regime"]
        )

    elif sample_type == "ALL_PAIRS":

        data["analysis_regime"] = (
            data["treatment_regime"]
        )

    else:

        raise ValueError(
            f"Unknown sample type: {sample_type}"
        )

    if data.empty:

        warnings.warn(
            f"No data for {threshold}, {horizon}, {sample_type}"
        )

        return None, None, None

    data["analysis_difference"] = (
        data["difference_forward_return_atr"]
    )

    print_header(
        f"{threshold} | HORIZON {horizon} | {sample_type}"
    )

    print(
        "Pairs:",
        len(data)
    )

    print(
        "Time blocks:",
        data["time_block"].nunique()
    )

    print("\nRegime counts:")

    print(
        data["analysis_regime"]
        .value_counts()
        .reindex(REGIMES, fill_value=0)
        .to_string()
    )

    bootstrap_result = cluster_bootstrap(
        data=data,
        regime_column="analysis_regime",
        repetitions=N_BOOTSTRAP,
        seed=seed
    )

    estimates = calculate_regime_estimates(
        data=data,
        regime_column="analysis_regime",
        bootstrap_result=bootstrap_result,
        threshold=threshold,
        horizon=horizon,
        sample_type=sample_type
    )

    heterogeneity = calculate_heterogeneity(
        data=data,
        bootstrap_result=bootstrap_result,
        threshold=threshold,
        horizon=horizon,
        sample_type=sample_type
    )

    print("\nRegime estimates:")

    print(
        estimates.to_string(index=False)
    )

    print("\nDirect regime comparisons:")

    print(
        heterogeneity.to_string(index=False)
    )

    return (
        estimates,
        heterogeneity,
        data
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print_header(
        f"ATLAS {VERSION} - VOLATILITY REGIME ANALYSIS"
    )

    print(
        "Bootstrap repetitions:",
        N_BOOTSTRAP
    )

    print(
        "Random seed:",
        RANDOM_SEED
    )

    print(
        "Primary event:",
        EVENT_TYPE,
        EVENT_SIDE
    )

    print(
        "Specification:",
        SPECIFICATION
    )

    print(
        "Thresholds:",
        THRESHOLDS
    )

    print(
        "Horizons:",
        HORIZONS
    )

    features = load_features()

    all_estimates = []

    all_heterogeneity = []

    all_diagnostics = []

    input_hashes = {
        "features": sha256_file(
            FEATURE_FILE
        )
    }

    for threshold in THRESHOLDS:

        pair_path = (
            PAIR_DIR
            / f"v21_2_6_1_matched_pairs_{threshold:03d}.csv"
        )

        input_hashes[
            f"matched_pairs_{threshold}"
        ] = sha256_file(
            pair_path
        )

        pairs, audit = load_pairs(
            threshold,
            features
        )

        all_diagnostics.append(audit)

        # ----------------------------------------------------
        # Same-regime and all-pair analyses
        # ----------------------------------------------------

        for horizon in HORIZONS:

            for sample_type in [
                "SAME_REGIME",
                "ALL_PAIRS"
            ]:

                regime_column = (
                    "treatment_regime"
                )

                seed = (
                    RANDOM_SEED
                    + threshold * 100
                    + horizon * 10
                    + (
                        1
                        if sample_type == "SAME_REGIME"
                        else 2
                    )
                )

                (
                    estimates,
                    heterogeneity,
                    analyzed_data
                ) = run_analysis(
                    pairs=pairs,
                    threshold=threshold,
                    horizon=horizon,
                    sample_type=sample_type,
                    regime_column=regime_column,
                    seed=seed
                )

                if estimates is None:

                    continue

                all_estimates.append(
                    estimates
                )

                all_heterogeneity.append(
                    heterogeneity
                )

                # Save analysed observations for audit.
                audit_path = (
                    AUDIT_DIR
                    / (
                        f"v21_3_2_analyzed_pairs_"
                        f"{threshold:03d}_"
                        f"h{horizon:02d}_"
                        f"{sample_type}.csv"
                    )
                )

                analyzed_data.to_csv(
                    audit_path,
                    index=False
                )

    # ========================================================
    # COMBINE OUTPUTS
    # ========================================================

    if not all_estimates:

        raise RuntimeError(
            "No analysis results were generated."
        )

    estimates_all = pd.concat(
        all_estimates,
        ignore_index=True
    )

    heterogeneity_all = pd.concat(
        all_heterogeneity,
        ignore_index=True
    )

    diagnostics_all = pd.DataFrame(
        all_diagnostics
    )

    estimates_path = (
        RESULT_DIR
        / "v21_3_2_volatility_regime_estimates.csv"
    )

    heterogeneity_path = (
        RESULT_DIR
        / "v21_3_2_regime_heterogeneity.csv"
    )

    diagnostics_path = (
        AUDIT_DIR
        / "v21_3_2_input_diagnostics.csv"
    )

    estimates_all.to_csv(
        estimates_path,
        index=False
    )

    heterogeneity_all.to_csv(
        heterogeneity_path,
        index=False
    )

    diagnostics_all.to_csv(
        diagnostics_path,
        index=False
    )

    # ========================================================
    # FINAL VALIDATION
    # ========================================================

    print_header(
        "FINAL OUTPUT VALIDATION"
    )

    checks = []

    checks.append((
        "All expected thresholds analysed",
        set(estimates_all["threshold"].unique())
        == set(THRESHOLDS)
    ))

    checks.append((
        "All expected horizons analysed",
        set(estimates_all["horizon_candles"].unique())
        == set(HORIZONS)
    ))

    checks.append((
        "All four regimes represented in output",
        set(estimates_all["regime"].unique())
        == set(REGIMES)
    ))

    checks.append((
        "No non-finite reported means",
        np.isfinite(
            estimates_all[
                "mean_difference_atr"
            ].dropna()
        ).all()
    ))

    checks.append((
        "No invalid adjusted p-values",
        (
            heterogeneity_all[
                "holm_adjusted_p_value"
            ].dropna().between(0, 1)
        ).all()
    ))

    checks.append((
        "All bootstrap repetitions requested",
        (
            estimates_all[
                "bootstrap_repetitions"
            ] <= N_BOOTSTRAP
        ).all()
    ))

    for name, passed in checks:

        print(
            f"{'PASS' if passed else 'FAIL'}: {name}"
        )

    failed = [
        name
        for name, passed in checks
        if not passed
    ]

    if failed:

        raise RuntimeError(
            "Final validation failed: "
            + ", ".join(failed)
        )

    # ========================================================
    # MANIFEST
    # ========================================================

    manifest = {

        "version": VERSION,

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "event_type": EVENT_TYPE,

        "event_side": EVENT_SIDE,

        "specification": SPECIFICATION,

        "thresholds": THRESHOLDS,

        "horizons": HORIZONS,

        "regimes": REGIMES,

        "bootstrap_repetitions": N_BOOTSTRAP,

        "random_seed": RANDOM_SEED,

        "bootstrap_method": (
            "Time-block cluster bootstrap with replacement"
        ),

        "primary_sample": (
            "Same-regime matched treatment-control pairs"
        ),

        "sensitivity_sample": (
            "All valid matched pairs stratified by treatment regime"
        ),

        "heterogeneity_test": (
            "Pairwise differences between regime-specific "
            "mean paired return differences"
        ),

        "multiple_testing": (
            "Holm correction across six pairwise regime comparisons "
            "within each threshold, horizon and sample"
        ),

        "confidence_level": CONFIDENCE_LEVEL,

        "minimum_regime_pairs": MIN_REGIME_PAIRS,

        "input_files": {
            "features": str(FEATURE_FILE),
            "matched_pairs_directory": str(PAIR_DIR),
        },

        "input_sha256": input_hashes,

        "outputs": {
            "regime_estimates": str(estimates_path),
            "regime_heterogeneity": str(heterogeneity_path),
            "input_diagnostics": str(diagnostics_path),
        },

        "validation_checks": {
            name: bool(passed)
            for name, passed in checks
        },

        "limitations": [

            "Exploratory conditional associations, not causal effects.",

            "The validation period has been reused in earlier V19, "
            "V20 and V21.2 analyses.",

            "The focal event was selected after earlier exploratory "
            "comparisons.",

            "Matched observations and forward outcome windows may "
            "overlap.",

            "Time-block bootstrap does not eliminate all dependence "
            "between adjacent blocks.",

            "All-pair treatment-regime estimates can contain "
            "cross-regime treatment-control comparisons.",

            "Same-regime restriction changes the matched sample "
            "and may introduce selection effects.",

            "No transaction costs or execution assumptions are "
            "included.",

        ],

    }

    manifest_path = (
        MANIFEST_DIR
        / "v21_3_2_manifest.json"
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

    # ========================================================
    # COMPLETION
    # ========================================================

    print_header(
        "V21.3.2 COMPLETE"
    )

    print(
        "Regime estimates:",
        estimates_path
    )

    print(
        "Regime heterogeneity:",
        heterogeneity_path
    )

    print(
        "Input diagnostics:",
        diagnostics_path
    )

    print(
        "Manifest:",
        manifest_path
    )

    print(
        "\nALL VALIDATION CHECKS PASSED."
    )


if __name__ == "__main__":

    main()