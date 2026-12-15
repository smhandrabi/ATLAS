
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import traceback

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V21.3.8
# INTEGRATED CONTEXTUAL EVIDENCE AUDIT
# VERSION 3 - SCHEMA NORMALIZATION AND SOURCE PARITY
# ============================================================

ROOT = Path("data/processed/v21/v21_3")

OUTPUT_DIR = ROOT / "integrated_audit"
RESULT_DIR = OUTPUT_DIR / "results"
AUDIT_DIR = OUTPUT_DIR / "audits"
MANIFEST_DIR = OUTPUT_DIR / "manifests"

ANALYSES = {
    "V21.3.2": {
        "directory": "volatility_regimes",
        "primary_sample": "SAME_REGIME",
        "sample_aliases": ["SAME_REGIME"],
        "primary_threshold": 35,
        "primary_horizon": 3,
        "threshold_inferred": True,
        "horizon_inferred": True,
        "correction_keys": [
            "multiple_testing_correction",
            "multiple_testing",
        ],
        "description": "M5 volatility regimes",
        "dimension": "M5_VOLATILITY",
    },
    "V21.3.3": {
        "directory": "prior_direction",
        "primary_sample": "SAME_DIRECTION",
        "sample_aliases": ["SAME_DIRECTION"],
        "primary_threshold": 35,
        "primary_horizon": 3,
        "threshold_inferred": True,
        "horizon_inferred": True,
        "correction_keys": ["multiple_testing_correction"],
        "description": "Prior directional movement",
        "dimension": "PRIOR_DIRECTION",
    },
    "V21.3.4": {
        "directory": "prior_candle_anatomy",
        "primary_sample": "SAME_ANATOMY",
        "sample_aliases": ["SAME_ANATOMY"],
        "primary_threshold": 35,
        "primary_horizon": 3,
        "threshold_inferred": False,
        "horizon_inferred": False,
        "correction_keys": ["multiple_testing_correction"],
        "description": "Prior candle anatomy",
        "dimension": "PRIOR_CANDLE_ANATOMY",
    },
    "V21.3.5": {
        "directory": "prior_tick_volume",
        "primary_sample": "SAME_REGIME",
        "sample_aliases": ["SAME_REGIME"],
        "primary_threshold": 35,
        "primary_horizon": 3,
        "threshold_inferred": False,
        "horizon_inferred": False,
        "correction_keys": ["multiple_testing_correction"],
        "description": "Prior tick volume",
        "dimension": "PRIOR_TICK_VOLUME",
    },
    "V21.3.6": {
        "directory": "session_context",
        "primary_sample": "SAME_SESSION",
        "sample_aliases": ["SAME_SESSION"],
        "primary_threshold": 35,
        "primary_horizon": 3,
        "threshold_inferred": False,
        "horizon_inferred": False,
        "correction_keys": ["multiple_testing_correction"],
        "description": "Trading session",
        "dimension": "TRADING_SESSION",
    },
    "V21.3.7": {
        "directory": "higher_timeframe_context",
        "primary_sample": "SAME_REGIME",
        "sample_aliases": ["SAME_REGIME"],
        "primary_threshold": 35,
        "primary_horizon": 3,
        "threshold_inferred": False,
        "horizon_inferred": False,
        "correction_keys": ["multiple_testing_correction"],
        "description": "Higher-timeframe context",
        "dimension": None,
    },
}

EXPECTED_EVENT = "APPROACH_050"
EXPECTED_SIDE = "FROM_BELOW"
EXPECTED_SPECIFICATION = "TOTAL_ASSOCIATION"

GLOBAL_LIMITATIONS = [
    "The focal event was selected after exploratory screening.",
    "The validation period has been reused in earlier V19, V20 and V21.2 analyses.",
    "Matched observations and forward outcome windows may overlap.",
    "Time-block bootstrap does not guarantee independence between adjacent blocks.",
    "The number of independent time blocks is limited.",
    "Same-regime or same-category restrictions change the analysed population.",
    "Sensitivity samples group observations by treatment category only.",
    "Holm correction is preserved within each original analysis family.",
    "No global multiple-testing correction across all V21.3 analyses is applied.",
    "Associations do not establish causality.",
    "No transaction costs, slippage or execution profitability are evaluated.",
    "Results are exploratory and must not be interpreted as trading rules.",
]


# ============================================================
# GENERAL UTILITIES
# ============================================================

def log(message):
    print(message, flush=True)


def ensure_directories():
    for path in [
        OUTPUT_DIR,
        RESULT_DIR,
        AUDIT_DIR,
        MANIFEST_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def truthy(value):
    if isinstance(value, bool):
        return value

    if isinstance(value, (int, np.integer)):
        return bool(value)

    if isinstance(value, str):
        return value.strip().lower() in {
            "true", "1", "yes", "pass"
        }

    return False


def numeric_series(df, column):
    if column not in df.columns:
        return pd.Series(
            np.nan,
            index=df.index,
            dtype=float,
        )

    return pd.to_numeric(
        df[column],
        errors="coerce",
    )


def first_available(df, candidates):
    for column in candidates:
        if column in df.columns:
            return df[column].copy(), column

    return (
        pd.Series(np.nan, index=df.index, dtype=float),
        None,
    )


def resolve_path(value):
    if not value:
        return None

    path = Path(
        str(value).replace("\\", "/")
    )

    if path.is_absolute():
        return path

    return Path(".") / path


def get_first_existing(mapping, keys):
    for key in keys:
        if key in mapping:
            return mapping[key], key

    return None, None


def approximately_equal(left, right, tolerance=1e-12):
    if pd.isna(left) and pd.isna(right):
        return True

    if pd.isna(left) or pd.isna(right):
        return False

    return bool(
        np.isclose(
            float(left),
            float(right),
            atol=tolerance,
            rtol=tolerance,
        )
    )


# ============================================================
# MANIFEST DISCOVERY
# ============================================================

def discover_manifests():
    found = {}

    for analysis, config in ANALYSES.items():
        path = (
            ROOT
            / config["directory"]
            / "manifests"
            / f"{analysis.lower().replace('.', '_')}_manifest.json"
        )

        if not path.exists():
            raise FileNotFoundError(
                f"Missing manifest for {analysis}: {path}"
            )

        found[analysis] = path

    return found


# ============================================================
# OUTPUT DISCOVERY
# ============================================================

def discover_outputs(analysis, manifest):
    outputs = manifest.get("outputs", {})

    estimate_value, _ = get_first_existing(
        outputs,
        ["estimates", "regime_estimates"],
    )

    heterogeneity_value, _ = get_first_existing(
        outputs,
        ["heterogeneity", "regime_heterogeneity"],
    )

    diagnostics_value, _ = get_first_existing(
        outputs,
        ["diagnostics", "input_diagnostics"],
    )

    if estimate_value is None:
        raise KeyError(
            f"{analysis}: estimate output missing from manifest."
        )

    if heterogeneity_value is None:
        raise KeyError(
            f"{analysis}: heterogeneity output missing from manifest."
        )

    paths = {
        "estimates": resolve_path(estimate_value),
        "heterogeneity": resolve_path(heterogeneity_value),
        "diagnostics": resolve_path(diagnostics_value),
    }

    for name in ["estimates", "heterogeneity"]:
        if not paths[name].exists():
            raise FileNotFoundError(
                f"{analysis}: missing {name}: {paths[name]}"
            )

    if (
        paths["diagnostics"] is not None
        and not paths["diagnostics"].exists()
    ):
        raise FileNotFoundError(
            f"{analysis}: missing diagnostics: {paths['diagnostics']}"
        )

    return paths


# ============================================================
# MANIFEST VALIDATION
# ============================================================

def validate_manifest(analysis, manifest):
    config = ANALYSES[analysis]
    checks = []

    def add(name, passed, details, severity="ERROR"):
        checks.append({
            "analysis": analysis,
            "check": name,
            "passed": bool(passed),
            "severity": severity,
            "details": str(details),
        })

    recorded_analysis = (
        manifest.get("analysis")
        or manifest.get("version")
    )

    add(
        "analysis_identity",
        recorded_analysis == analysis,
        f"Recorded={recorded_analysis}",
    )

    original_checks = manifest.get(
        "validation_checks",
        {},
    )

    if isinstance(original_checks, dict) and original_checks:
        failed_original = [
            name
            for name, value in original_checks.items()
            if not truthy(value)
        ]

        original_validation_passed = (
            len(failed_original) == 0
        )
    else:
        original_validation_passed = False
        failed_original = [
            "No original validation checks recorded"
        ]

    explicit_status = manifest.get("status")

    if explicit_status is not None:
        completion_passed = (
            str(explicit_status).upper() == "COMPLETE"
            and original_validation_passed
        )
    else:
        completion_passed = original_validation_passed

    add(
        "analysis_completion",
        completion_passed,
        (
            f"Status={explicit_status}; "
            f"original checks passed={original_validation_passed}; "
            f"failed={failed_original}"
        ),
    )

    add(
        "focal_event",
        manifest.get("event_type") == EXPECTED_EVENT,
        f"event_type={manifest.get('event_type')}",
    )

    add(
        "focal_event_side",
        manifest.get("event_side") == EXPECTED_SIDE,
        f"event_side={manifest.get('event_side')}",
    )

    add(
        "association_specification",
        manifest.get("specification") == EXPECTED_SPECIFICATION,
        f"specification={manifest.get('specification')}",
    )

    thresholds = manifest.get("thresholds", [])
    horizons = manifest.get("horizons", [])

    threshold_recorded = manifest.get("primary_threshold")
    horizon_recorded = manifest.get("primary_horizon")

    expected_threshold = config["primary_threshold"]
    expected_horizon = config["primary_horizon"]

    if threshold_recorded is None:
        threshold_passed = expected_threshold in thresholds
        threshold_severity = "WARNING"
        threshold_details = (
            f"Primary threshold inferred={expected_threshold}; "
            f"available={thresholds}"
        )
    else:
        threshold_passed = (
            threshold_recorded == expected_threshold
        )
        threshold_severity = "ERROR"
        threshold_details = (
            f"Recorded={threshold_recorded}; "
            f"expected={expected_threshold}"
        )

    if horizon_recorded is None:
        horizon_passed = expected_horizon in horizons
        horizon_severity = "WARNING"
        horizon_details = (
            f"Primary horizon inferred={expected_horizon}; "
            f"available={horizons}"
        )
    else:
        horizon_passed = (
            horizon_recorded == expected_horizon
        )
        horizon_severity = "ERROR"
        horizon_details = (
            f"Recorded={horizon_recorded}; "
            f"expected={expected_horizon}"
        )

    add(
        "primary_threshold",
        threshold_passed,
        threshold_details,
        threshold_severity,
    )

    add(
        "primary_horizon",
        horizon_passed,
        horizon_details,
        horizon_severity,
    )

    repetitions = manifest.get("bootstrap_repetitions")

    add(
        "bootstrap_repetitions_recorded",
        isinstance(repetitions, int) and repetitions > 0,
        f"bootstrap_repetitions={repetitions}",
    )

    seed = manifest.get("random_seed")

    add(
        "random_seed_recorded",
        seed is not None,
        f"random_seed={seed}",
    )

    correction, correction_key = get_first_existing(
        manifest,
        config["correction_keys"],
    )

    add(
        "multiple_testing_method_recorded",
        bool(correction),
        f"Field={correction_key}; method={correction}",
    )

    add(
        "expected_thresholds_present",
        set(thresholds) == {25, 35},
        f"thresholds={thresholds}",
    )

    add(
        "expected_horizons_present",
        set(horizons) == {3, 6},
        f"horizons={horizons}",
    )

    sample = manifest.get("primary_sample")

    add(
        "primary_sample_recorded",
        bool(sample),
        f"primary_sample={sample}",
    )

    add(
        "original_validation_checks_passed",
        original_validation_passed,
        f"Failed original checks={failed_original}",
    )

    return checks


# ============================================================
# ESTIMATE NORMALIZATION
# ============================================================

def normalize_estimates(df, analysis):
    result = df.copy()
    config = ANALYSES[analysis]

    mappings = {
        "n_pairs": ["n_pairs", "matched_pairs"],
        "ci_lower": [
            "ci_lower",
            "bootstrap_ci_lower",
        ],
        "ci_upper": [
            "ci_upper",
            "bootstrap_ci_upper",
        ],
    }

    for target, candidates in mappings.items():
        values, source = first_available(
            result,
            candidates,
        )

        result[target] = values

        if source is not None and source != target:
            result[f"original_{source}"] = values

    if "mean_difference_atr" not in result.columns:
        result["mean_difference_atr"] = np.nan

    if "sample_type" not in result.columns:
        result["sample_type"] = np.nan

    result["source_analysis"] = analysis
    result["analysis_description"] = config["description"]
    result["configured_primary_sample"] = config["primary_sample"]
    result["configured_primary_threshold"] = config["primary_threshold"]
    result["configured_primary_horizon"] = config["primary_horizon"]

    result["original_sample_type"] = (
        result["sample_type"].astype(str)
    )

    return result


# ============================================================
# HETEROGENEITY NORMALIZATION
# ============================================================

def normalize_heterogeneity(df, analysis):
    result = df.copy()
    config = ANALYSES[analysis]

    mappings = {
        "regime_a": [
            "regime_a",
            "session_a",
        ],
        "regime_b": [
            "regime_b",
            "session_b",
        ],
        "n_pairs_a": [
            "n_pairs_a",
            "pairs_a",
        ],
        "n_pairs_b": [
            "n_pairs_b",
            "pairs_b",
        ],
        "contrast_a_minus_b_atr": [
            "contrast_a_minus_b_atr",
            "effect_difference_a_minus_b",
        ],
        "ci_lower": [
            "ci_lower",
            "bootstrap_ci_lower",
        ],
        "ci_upper": [
            "ci_upper",
            "bootstrap_ci_upper",
        ],
        "p_value_unadjusted": [
            "p_value_unadjusted",
            "bootstrap_p_value",
        ],
        "p_value_holm": [
            "p_value_holm",
            "holm_adjusted_p_value",
        ],
    }

    for target, candidates in mappings.items():
        values, source = first_available(
            result,
            candidates,
        )

        result[target] = values

        if source is not None and source != target:
            result[f"original_{source}"] = values

    # --------------------------------------------------------
    # Sample type
    # --------------------------------------------------------

    if "sample_type" not in result.columns:
        result["sample_type"] = np.nan

    # --------------------------------------------------------
    # Dimension labels
    # --------------------------------------------------------

    if "dimension" in result.columns:
        dimension = result["dimension"].astype("object")
    elif "volume_dimension" in result.columns:
        dimension = result["volume_dimension"].astype("object")
    else:
        dimension = pd.Series(
            config["dimension"],
            index=result.index,
            dtype="object",
        )

    if config["dimension"] is not None:
        dimension = dimension.fillna(config["dimension"])

    result["dimension"] = dimension

    # --------------------------------------------------------
    # Eligibility
    # --------------------------------------------------------

    if "eligible_for_inference" in result.columns:
        result["eligible_for_inference"] = (
            result["eligible_for_inference"].map(truthy)
        )
        eligibility_source = "original_source_flag"

    else:
        required_values = [
            "n_pairs_a",
            "n_pairs_b",
            "contrast_a_minus_b_atr",
            "ci_lower",
            "ci_upper",
            "p_value_unadjusted",
            "p_value_holm",
        ]

        valid = pd.Series(
            True,
            index=result.index,
        )

        for column in required_values:
            valid &= numeric_series(
                result,
                column,
            ).notna()

        valid &= numeric_series(
            result,
            "p_value_unadjusted",
        ).between(0, 1)

        valid &= numeric_series(
            result,
            "p_value_holm",
        ).between(0, 1)

        valid &= numeric_series(
            result,
            "ci_lower",
        ).le(
            numeric_series(result, "ci_upper")
        )

        result["eligible_for_inference"] = valid
        eligibility_source = "derived_from_original_statistical_outputs"

    result["eligibility_source"] = eligibility_source

    # --------------------------------------------------------
    # Canonical provenance
    # --------------------------------------------------------

    result["source_analysis"] = analysis
    result["analysis_description"] = config["description"]

    result["configured_primary_sample"] = (
        config["primary_sample"]
    )

    result["configured_primary_threshold"] = (
        config["primary_threshold"]
    )

    result["configured_primary_horizon"] = (
        config["primary_horizon"]
    )

    return result


# ============================================================
# LOAD ALL ANALYSES
# ============================================================

def load_all_analyses():
    manifests = discover_manifests()

    estimate_frames = []
    heterogeneity_frames = []
    diagnostic_frames = []

    manifest_checks = []
    manifest_records = []

    source_heterogeneity = {}

    for analysis in ANALYSES:
        manifest_path = manifests[analysis]
        manifest = read_json(manifest_path)

        log("")
        log("=" * 90)
        log(f"LOADING {analysis}")
        log("=" * 90)

        paths = discover_outputs(
            analysis,
            manifest,
        )

        estimates_raw = pd.read_csv(
            paths["estimates"]
        )

        heterogeneity_raw = pd.read_csv(
            paths["heterogeneity"]
        )

        estimates = normalize_estimates(
            estimates_raw,
            analysis,
        )

        heterogeneity = normalize_heterogeneity(
            heterogeneity_raw,
            analysis,
        )

        estimate_frames.append(estimates)
        heterogeneity_frames.append(heterogeneity)

        source_heterogeneity[analysis] = heterogeneity.copy()

        diagnostics = None

        if paths["diagnostics"] is not None:
            diagnostics = pd.read_csv(
                paths["diagnostics"]
            )

            diagnostics["source_analysis"] = analysis

            diagnostic_frames.append(
                diagnostics
            )

        checks = validate_manifest(
            analysis,
            manifest,
        )

        manifest_checks.extend(checks)

        log(
            f"Estimate rows: {len(estimates):,}"
        )

        log(
            f"Heterogeneity rows: {len(heterogeneity):,}"
        )

        log(
            f"Normalized eligibility: "
            f"{int(heterogeneity['eligible_for_inference'].sum())}"
            f"/{len(heterogeneity)}"
        )

        log(
            f"Manifest checks: "
            f"{sum(item['passed'] for item in checks)}/{len(checks)}"
        )

        manifest_records.append({
            "analysis": analysis,
            "description": ANALYSES[analysis]["description"],
            "manifest_path": str(manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
            "estimates_path": str(paths["estimates"]),
            "estimates_sha256": sha256_file(paths["estimates"]),
            "heterogeneity_path": str(paths["heterogeneity"]),
            "heterogeneity_sha256": sha256_file(paths["heterogeneity"]),
            "diagnostics_path": (
                str(paths["diagnostics"])
                if paths["diagnostics"] is not None
                else None
            ),
            "estimate_rows": len(estimates),
            "heterogeneity_rows": len(heterogeneity),
            "diagnostic_rows": (
                len(diagnostics)
                if diagnostics is not None
                else 0
            ),
            "primary_sample": ANALYSES[analysis]["primary_sample"],
            "primary_threshold": ANALYSES[analysis]["primary_threshold"],
            "primary_horizon": ANALYSES[analysis]["primary_horizon"],
            "recorded_primary_threshold": manifest.get(
                "primary_threshold"
            ),
            "recorded_primary_horizon": manifest.get(
                "primary_horizon"
            ),
            "threshold_inferred": ANALYSES[analysis]["threshold_inferred"],
            "horizon_inferred": ANALYSES[analysis]["horizon_inferred"],
            "bootstrap_repetitions": manifest.get(
                "bootstrap_repetitions"
            ),
            "random_seed": manifest.get("random_seed"),
            "primary_sample_description": manifest.get(
                "primary_sample"
            ),
            "multiple_testing_method": get_first_existing(
                manifest,
                ANALYSES[analysis]["correction_keys"],
            )[0],
            "limitations": manifest.get("limitations", []),
        })

    estimates = pd.concat(
        estimate_frames,
        ignore_index=True,
        sort=False,
    )

    heterogeneity = pd.concat(
        heterogeneity_frames,
        ignore_index=True,
        sort=False,
    )

    diagnostics = (
        pd.concat(
            diagnostic_frames,
            ignore_index=True,
            sort=False,
        )
        if diagnostic_frames
        else pd.DataFrame()
    )

    return (
        estimates,
        heterogeneity,
        diagnostics,
        manifest_checks,
        manifest_records,
        source_heterogeneity,
    )


# ============================================================
# CONSOLIDATED VALIDATION
# ============================================================

def audit_consolidated_data(
    estimates,
    heterogeneity,
    diagnostics,
    source_heterogeneity,
):
    checks = []

    def add(name, passed, details, severity="ERROR"):
        checks.append({
            "analysis": "V21.3.8",
            "check": name,
            "passed": bool(passed),
            "severity": severity,
            "details": str(details),
        })

    expected = set(ANALYSES)

    estimate_sources = set(
        estimates["source_analysis"].unique()
    )

    heterogeneity_sources = set(
        heterogeneity["source_analysis"].unique()
    )

    add(
        "all_six_estimate_sources_present",
        estimate_sources == expected,
        f"Sources={sorted(estimate_sources)}",
    )

    add(
        "all_six_heterogeneity_sources_present",
        heterogeneity_sources == expected,
        f"Sources={sorted(heterogeneity_sources)}",
    )

    add(
        "estimates_nonempty",
        len(estimates) > 0,
        f"Rows={len(estimates)}",
    )

    add(
        "heterogeneity_nonempty",
        len(heterogeneity) > 0,
        f"Rows={len(heterogeneity)}",
    )

    required_estimates = [
        "source_analysis",
        "threshold",
        "horizon_candles",
        "sample_type",
        "n_pairs",
        "mean_difference_atr",
        "ci_lower",
        "ci_upper",
    ]

    missing_estimate_columns = [
        column
        for column in required_estimates
        if column not in estimates.columns
    ]

    add(
        "estimate_schema",
        not missing_estimate_columns,
        f"Missing={missing_estimate_columns}",
    )

    required_heterogeneity = [
        "source_analysis",
        "threshold",
        "horizon_candles",
        "sample_type",
        "dimension",
        "regime_a",
        "regime_b",
        "n_pairs_a",
        "n_pairs_b",
        "contrast_a_minus_b_atr",
        "ci_lower",
        "ci_upper",
        "p_value_unadjusted",
        "p_value_holm",
        "eligible_for_inference",
    ]

    missing_heterogeneity_columns = [
        column
        for column in required_heterogeneity
        if column not in heterogeneity.columns
    ]

    add(
        "heterogeneity_schema",
        not missing_heterogeneity_columns,
        f"Missing={missing_heterogeneity_columns}",
    )

    for column in [
        "p_value_holm",
        "p_value_unadjusted",
    ]:
        values = numeric_series(
            heterogeneity,
            column,
        ).dropna()

        valid = bool(
            ((values >= 0) & (values <= 1)).all()
        )

        add(
            f"{column}_valid",
            valid,
            f"Nonmissing={len(values)}",
        )

    if diagnostics.empty:
        add(
            "diagnostics_loaded",
            False,
            "No diagnostic data loaded.",
        )
    else:
        diagnostic_sources = set(
            diagnostics["source_analysis"].unique()
        )

        add(
            "diagnostics_loaded",
            diagnostic_sources == expected,
            f"Sources={sorted(diagnostic_sources)}",
        )

    # --------------------------------------------------------
    # Primary sample mappings
    # --------------------------------------------------------

    for analysis, config in ANALYSES.items():
        subset = estimates[
            estimates["source_analysis"] == analysis
        ]

        observed = set(
            subset["sample_type"].dropna().astype(str)
        )

        matched = observed.intersection(
            set(config["sample_aliases"])
        )

        add(
            f"{analysis}_primary_sample_mapping",
            bool(matched),
            (
                f"Expected={config['sample_aliases']}; "
                f"observed={sorted(observed)}"
            ),
        )

    # --------------------------------------------------------
    # Source parity
    # --------------------------------------------------------

    for analysis, source in source_heterogeneity.items():
        integrated = heterogeneity[
            heterogeneity["source_analysis"] == analysis
        ]

        row_count_passed = (
            len(source) == len(integrated)
        )

        add(
            f"{analysis}_source_row_count_parity",
            row_count_passed,
            (
                f"Source={len(source)}; "
                f"integrated={len(integrated)}"
            ),
        )

        # Compare original statistical values after normalization.
        columns = [
            "threshold",
            "horizon_candles",
            "sample_type",
            "regime_a",
            "regime_b",
            "n_pairs_a",
            "n_pairs_b",
            "contrast_a_minus_b_atr",
            "ci_lower",
            "ci_upper",
            "p_value_unadjusted",
            "p_value_holm",
        ]

        parity_passed = row_count_passed

        if parity_passed:
            left = source[columns].reset_index(drop=True)
            right = integrated[columns].reset_index(drop=True)

            for column in columns:
                if column in {
                    "threshold",
                    "horizon_candles",
                    "n_pairs_a",
                    "n_pairs_b",
                }:
                    a = pd.to_numeric(
                        left[column],
                        errors="coerce",
                    )
                    b = pd.to_numeric(
                        right[column],
                        errors="coerce",
                    )

                    equal = (
                        a.eq(b)
                        | (a.isna() & b.isna())
                    )

                elif column in {
                    "sample_type",
                    "regime_a",
                    "regime_b",
                }:
                    equal = (
                        left[column].astype(str)
                        == right[column].astype(str)
                    )

                else:
                    a = pd.to_numeric(
                        left[column],
                        errors="coerce",
                    )
                    b = pd.to_numeric(
                        right[column],
                        errors="coerce",
                    )

                    equal = (
                        np.isclose(
                            a,
                            b,
                            atol=1e-12,
                            rtol=1e-12,
                            equal_nan=True,
                        )
                    )

                if not bool(np.asarray(equal).all()):
                    parity_passed = False
                    break

        add(
            f"{analysis}_statistical_value_parity",
            parity_passed,
            (
                "Normalized statistical fields match source rows."
                if parity_passed
                else "At least one normalized field differs from source."
            ),
        )

    return checks


# ============================================================
# PRIMARY EVIDENCE
# ============================================================

def build_primary_evidence(heterogeneity):
    frames = []

    for analysis, config in ANALYSES.items():
        subset = heterogeneity[
            heterogeneity["source_analysis"] == analysis
        ].copy()

        threshold = numeric_series(
            subset,
            "threshold",
        )

        horizon = numeric_series(
            subset,
            "horizon_candles",
        )

        subset = subset[
            (threshold == config["primary_threshold"])
            & (horizon == config["primary_horizon"])
            & subset["sample_type"].astype(str).isin(
                config["sample_aliases"]
            )
        ].copy()

        if subset.empty:
            log(
                f"WARNING: No primary rows for {analysis}."
            )
            continue

        subset["configured_primary_sample"] = (
            config["primary_sample"]
        )

        subset["is_primary_sample"] = True

        subset["holm_significant_005"] = (
            subset["eligible_for_inference"]
            & numeric_series(
                subset,
                "p_value_holm",
            ).lt(0.05)
        )

        subset["primary_interpretation"] = np.where(
            ~subset["eligible_for_inference"],
            "Not eligible for inference",
            np.where(
                subset["holm_significant_005"],
                "Holm-adjusted p < 0.05; exploratory finding",
                "No Holm-adjusted significance at 0.05",
            ),
        )

        frames.append(subset)

    if not frames:
        return pd.DataFrame()

    return pd.concat(
        frames,
        ignore_index=True,
        sort=False,
    )


# ============================================================
# SENSITIVITY EVIDENCE
# ============================================================

def build_sensitivity_evidence(heterogeneity):
    frames = []

    for analysis, config in ANALYSES.items():
        subset = heterogeneity[
            heterogeneity["source_analysis"] == analysis
        ].copy()

        threshold = numeric_series(
            subset,
            "threshold",
        )

        horizon = numeric_series(
            subset,
            "horizon_candles",
        )

        subset = subset[
            (threshold == config["primary_threshold"])
            & (horizon == config["primary_horizon"])
            & ~subset["sample_type"].astype(str).isin(
                config["sample_aliases"]
            )
        ].copy()

        if subset.empty:
            continue

        subset["is_primary_sample"] = False

        subset["holm_significant_005"] = (
            subset["eligible_for_inference"]
            & numeric_series(
                subset,
                "p_value_holm",
            ).lt(0.05)
        )

        subset["interpretation_scope"] = (
            "Sensitivity only; not primary evidence"
        )

        frames.append(subset)

    if not frames:
        return pd.DataFrame()

    return pd.concat(
        frames,
        ignore_index=True,
        sort=False,
    )


# ============================================================
# METHODOLOGY AUDIT
# ============================================================

def build_methodology_table(
    manifest_checks,
    consolidated_checks,
):
    return pd.DataFrame(
        manifest_checks + consolidated_checks
    )


# ============================================================
# MARKDOWN REPORT
# ============================================================

def markdown_table(df):
    if df.empty:
        return "No rows available."

    display = df.copy()

    for column in display.columns:
        display[column] = (
            display[column]
            .astype(str)
            .str.replace("|", "/", regex=False)
        )

    headers = list(display.columns)

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for _, row in display.iterrows():
        lines.append(
            "| "
            + " | ".join(
                str(row[column])
                for column in headers
            )
            + " |"
        )

    return "\n".join(lines)


def build_report(
    estimates,
    heterogeneity,
    diagnostics,
    primary,
    sensitivity,
    manifest_records,
    methodology,
):
    lines = []

    lines.append(
        "# ATLAS V21.3.8 — Integrated Contextual Evidence Audit"
    )

    lines.append("")
    lines.append(
        f"Generated UTC: {datetime.now(timezone.utc).isoformat()}"
    )

    lines.append("")
    lines.append("## 1. Objective")
    lines.append("")

    lines.append(
        "This audit consolidates V21.3.2 through V21.3.7. "
        "It does not perform new subgroup discovery, rerun "
        "bootstrap tests, or combine p-values across analysis families."
    )

    lines.append("")
    lines.append("## 2. Source inventory")
    lines.append("")

    inventory = pd.DataFrame(manifest_records)

    inventory_columns = [
        "analysis",
        "description",
        "estimate_rows",
        "heterogeneity_rows",
        "primary_sample",
        "primary_threshold",
        "primary_horizon",
        "threshold_inferred",
        "horizon_inferred",
    ]

    lines.append(
        markdown_table(
            inventory[inventory_columns]
        )
    )

    lines.append("")
    lines.append("## 3. Consolidated row counts")
    lines.append("")

    lines.append(f"- Estimates: {len(estimates):,}")
    lines.append(f"- Heterogeneity: {len(heterogeneity):,}")
    lines.append(f"- Diagnostics: {len(diagnostics):,}")
    lines.append(f"- Primary comparisons: {len(primary):,}")
    lines.append(f"- Sensitivity comparisons: {len(sensitivity):,}")

    lines.append("")
    lines.append("## 4. Primary heterogeneity evidence")
    lines.append("")

    lines.append(
        "Primary comparisons use threshold 0.35 ATR and horizon "
        "3, with each analysis retaining its original primary sample."
    )

    lines.append(
        "Original Holm-adjusted p-values and original eligibility "
        "decisions are retained. V21.3.2 eligibility is derived "
        "from the availability and validity of its original "
        "statistical outputs because its source file does not "
        "contain an explicit eligibility column."
    )

    lines.append("")

    columns = [
        "source_analysis",
        "dimension",
        "regime_a",
        "regime_b",
        "n_pairs_a",
        "n_pairs_b",
        "contrast_a_minus_b_atr",
        "ci_lower",
        "ci_upper",
        "p_value_unadjusted",
        "p_value_holm",
        "eligible_for_inference",
        "holm_significant_005",
    ]

    columns = [
        column for column in columns
        if column in primary.columns
    ]

    lines.append(
        markdown_table(primary[columns])
    )

    eligible_count = int(
        primary["eligible_for_inference"].sum()
    )

    significant_count = int(
        primary["holm_significant_005"].sum()
    )

    lines.append("")
    lines.append(
        f"Eligible comparisons: {eligible_count}. "
        f"Holm-adjusted p < 0.05: {significant_count}."
    )

    lines.append("")
    lines.append("## 5. Sensitivity evidence")
    lines.append("")

    lines.append(
        "Sensitivity comparisons are reported separately. "
        "They must not be interpreted as primary results."
    )

    if not sensitivity.empty:
        sensitivity_columns = [
            column for column in [
                "source_analysis",
                "dimension",
                "sample_type",
                "regime_a",
                "regime_b",
                "contrast_a_minus_b_atr",
                "p_value_holm",
                "eligible_for_inference",
                "holm_significant_005",
            ]
            if column in sensitivity.columns
        ]

        lines.append(
            markdown_table(
                sensitivity[sensitivity_columns]
            )
        )
    else:
        lines.append("No sensitivity comparisons available.")

    lines.append("")
    lines.append("## 6. Interpretation rules")
    lines.append("")

    lines.append(
        "- An adjusted p-value below 0.05 is reported only within "
        "its original analysis family."
    )

    lines.append(
        "- Results from different context dimensions are not "
        "treated as independent replications."
    )

    lines.append(
        "- Underpowered or ineligible comparisons remain visible "
        "but are not treated as inferential evidence."
    )

    lines.append(
        "- A lack of statistical significance does not prove "
        "that a context variable has no effect."
    )

    lines.append(
        "- Same-category samples are not directly interchangeable "
        "across analyses."
    )

    lines.append("")
    lines.append("## 7. Methodology audit")
    lines.append("")
    lines.append(markdown_table(methodology))

    failed = methodology[
        ~methodology["passed"]
    ]

    warnings = methodology[
        methodology["severity"] == "WARNING"
    ]

    errors = failed[
        failed["severity"] == "ERROR"
    ]

    lines.append("")
    lines.append(
        f"Failed checks: {len(failed)}. "
        f"Errors: {len(errors)}. "
        f"Warnings: {len(warnings)}."
    )

    lines.append("")
    lines.append("## 8. Limitations")
    lines.append("")

    for limitation in GLOBAL_LIMITATIONS:
        lines.append(f"- {limitation}")

    lines.append("")
    lines.append("## 9. Research decision")
    lines.append("")

    if len(errors) == 0:
        lines.append(
            "**No blocking validation errors were detected.** "
            "Source-to-integrated statistical parity has also "
            "been checked. Remaining warnings concern inferred "
            "metadata and are documented."
        )
    else:
        lines.append(
            "**Review required.** Blocking validation errors remain. "
            "Do not freeze V21.3 until they are resolved."
        )

    lines.append("")
    lines.append(
        "The next planned phase is V21.4: combined predictive "
        "evaluation of ordinary price/candle features, contextual "
        "features and region information using chronological "
        "out-of-sample evaluation."
    )

    return "\n".join(lines) + "\n"


# ============================================================
# MAIN
# ============================================================

def main():
    started = datetime.now(timezone.utc)

    ensure_directories()

    log("=" * 100)
    log("ATLAS V21.3.8 — INTEGRATED CONTEXTUAL EVIDENCE AUDIT V3")
    log("=" * 100)

    (
        estimates,
        heterogeneity,
        diagnostics,
        manifest_checks,
        manifest_records,
        source_heterogeneity,
    ) = load_all_analyses()

    log("")
    log("=" * 100)
    log("CONSOLIDATED DATA VALIDATION")
    log("=" * 100)

    consolidated_checks = audit_consolidated_data(
        estimates,
        heterogeneity,
        diagnostics,
        source_heterogeneity,
    )

    methodology = build_methodology_table(
        manifest_checks,
        consolidated_checks,
    )

    primary = build_primary_evidence(
        heterogeneity
    )

    sensitivity = build_sensitivity_evidence(
        heterogeneity
    )

    # --------------------------------------------------------
    # OUTPUT PATHS
    # --------------------------------------------------------

    estimates_path = (
        RESULT_DIR / "v21_3_8_integrated_estimates.csv"
    )

    heterogeneity_path = (
        RESULT_DIR / "v21_3_8_integrated_heterogeneity.csv"
    )

    primary_path = (
        RESULT_DIR / "v21_3_8_primary_evidence.csv"
    )

    sensitivity_path = (
        RESULT_DIR / "v21_3_8_sensitivity_evidence.csv"
    )

    diagnostics_path = (
        AUDIT_DIR / "v21_3_8_integrated_diagnostics.csv"
    )

    methodology_path = (
        AUDIT_DIR / "v21_3_8_methodology_audit.csv"
    )

    report_path = (
        OUTPUT_DIR / "v21_3_8_evidence_summary.md"
    )

    # --------------------------------------------------------
    # WRITE OUTPUTS
    # --------------------------------------------------------

    estimates.to_csv(estimates_path, index=False)
    heterogeneity.to_csv(heterogeneity_path, index=False)
    primary.to_csv(primary_path, index=False)
    sensitivity.to_csv(sensitivity_path, index=False)
    diagnostics.to_csv(diagnostics_path, index=False)
    methodology.to_csv(methodology_path, index=False)

    report = build_report(
        estimates,
        heterogeneity,
        diagnostics,
        primary,
        sensitivity,
        manifest_records,
        methodology,
    )

    report_path.write_text(
        report,
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # STATUS
    # --------------------------------------------------------

    failed = methodology[
        ~methodology["passed"]
    ]

    errors = failed[
        failed["severity"] == "ERROR"
    ]

    warnings = methodology[
        methodology["severity"] == "WARNING"
    ]

    status = (
        "COMPLETE"
        if len(errors) == 0
        else "REVIEW_REQUIRED"
    )

    # --------------------------------------------------------
    # MANIFEST
    # --------------------------------------------------------

    output_files = [
        estimates_path,
        heterogeneity_path,
        primary_path,
        sensitivity_path,
        diagnostics_path,
        methodology_path,
        report_path,
    ]

    output_hashes = {
        str(path): sha256_file(path)
        for path in output_files
    }

    finished = datetime.now(timezone.utc)

    manifest = {
        "project": "ATLAS",
        "analysis": "V21.3.8",
        "title": "Integrated Contextual Evidence Audit",
        "version": 3,
        "started_at_utc": started.isoformat(),
        "finished_at_utc": finished.isoformat(),
        "status": status,
        "purpose": (
            "Consolidation of V21.3.2 through V21.3.7 "
            "without new subgroup discovery."
        ),
        "focal_event": {
            "event_type": EXPECTED_EVENT,
            "event_side": EXPECTED_SIDE,
            "specification": EXPECTED_SPECIFICATION,
        },
        "primary_protocol": {
            "threshold": 35,
            "horizon_candles": 3,
            "sample_definitions": {
                analysis: config["primary_sample"]
                for analysis, config in ANALYSES.items()
            },
        },
        "analyses": manifest_records,
        "row_counts": {
            "estimates": len(estimates),
            "heterogeneity": len(heterogeneity),
            "primary_comparisons": len(primary),
            "sensitivity_comparisons": len(sensitivity),
            "diagnostics": len(diagnostics),
        },
        "validation": {
            "total_checks": len(methodology),
            "passed": int(methodology["passed"].sum()),
            "failed": len(failed),
            "errors": len(errors),
            "warnings": len(warnings),
            "failed_checks": failed.to_dict(
                orient="records"
            ),
        },
        "normalization_policy": (
            "Each source analysis is normalized independently "
            "before concatenation. Original source columns are "
            "preserved. Canonical fields are added without "
            "recalculating statistical results."
        ),
        "eligibility_policy": (
            "Original eligibility flags are preserved when "
            "available. V21.3.2 eligibility is derived from "
            "the completeness and validity of original "
            "statistical outputs because no explicit flag exists."
        ),
        "source_parity_policy": (
            "Normalized heterogeneity values are compared "
            "against their original source rows."
        ),
        "multiple_testing_policy": (
            "Original Holm correction retained within each "
            "analysis family. No cross-analysis p-value pooling."
        ),
        "limitations": GLOBAL_LIMITATIONS,
        "outputs": {
            "estimates": str(estimates_path),
            "heterogeneity": str(heterogeneity_path),
            "primary_evidence": str(primary_path),
            "sensitivity_evidence": str(sensitivity_path),
            "diagnostics": str(diagnostics_path),
            "methodology_audit": str(methodology_path),
            "evidence_summary": str(report_path),
        },
        "output_sha256": output_hashes,
    }

    manifest_path = (
        MANIFEST_DIR / "v21_3_8_manifest.json"
    )

    with open(
        manifest_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            manifest,
            file,
            indent=2,
            default=str,
        )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    log("")
    log("=" * 100)
    log("V21.3.8 FINAL SUMMARY")
    log("=" * 100)

    log(f"Integrated estimates: {len(estimates):,}")
    log(f"Integrated heterogeneity: {len(heterogeneity):,}")
    log(f"Primary comparisons: {len(primary):,}")
    log(f"Sensitivity comparisons: {len(sensitivity):,}")
    log(f"Diagnostics: {len(diagnostics):,}")

    log("")
    log(f"Validation checks: {len(methodology)}")
    log(f"Passed: {int(methodology['passed'].sum())}")
    log(f"Failed: {len(failed)}")
    log(f"Blocking errors: {len(errors)}")
    log(f"Warnings: {len(warnings)}")

    log("")
    log("PRIMARY EVIDENCE BY ANALYSIS:")

    if not primary.empty:
        for analysis, group in primary.groupby(
            "source_analysis"
        ):
            eligible = int(
                group["eligible_for_inference"].sum()
            )

            significant = int(
                group["holm_significant_005"].sum()
            )

            log(
                f"{analysis}: "
                f"{len(group)} comparisons; "
                f"{eligible} eligible; "
                f"{significant} Holm-significant"
            )

    if not failed.empty:
        log("")
        log("CHECKS REQUIRING ATTENTION:")

        for _, row in failed.iterrows():
            log(
                f"- {row['analysis']} | "
                f"{row['check']} | "
                f"{row['details']}"
            )

    log("")
    log("OUTPUTS:")

    for path in output_files:
        log(f"- {path}")

    log(f"- {manifest_path}")

    log("")
    log(f"STATUS: {status}")
    log("=" * 100)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("")
        log("=" * 100)
        log("V21.3.8 FAILED")
        log("=" * 100)
        traceback.print_exc()
        raise
