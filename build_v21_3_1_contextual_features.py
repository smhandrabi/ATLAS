
from pathlib import Path
from datetime import timedelta
from zoneinfo import ZoneInfo
import json
import sys

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V21.3.1
# CONTEXTUAL FEATURE CONSTRUCTION
# ============================================================

VERSION = "V21.3.1"

ROOT = Path("data/processed/v21")

M5_FILE = (
    ROOT
    / "v21_1/features/XAUUSD_M5_candlestick_features.csv"
)

M15_FILE = (
    ROOT
    / "v21_1/features/XAUUSD_M15_candlestick_features.csv"
)

H1_FILE = (
    ROOT
    / "v21_1/features/XAUUSD_H1_candlestick_features.csv"
)

OUTPUT_DIR = ROOT / "v21_3"

FEATURE_DIR = OUTPUT_DIR / "features"
AUDIT_DIR = OUTPUT_DIR / "audits"
MANIFEST_DIR = OUTPUT_DIR / "manifests"

FEATURE_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

TIMEFRAME_MINUTES = {
    "M5": 5,
    "M15": 15,
    "H1": 60,
}

VOLATILITY_LOOKBACK = {
    "M5": 5760,
    "M15": 1920,
    "H1": 480,
}

VOLATILITY_MIN_PERIODS = {
    "M5": 288,
    "M15": 96,
    "H1": 24,
}

VOLATILITY_QUANTILES = {
    "Q25": 0.25,
    "Q50": 0.50,
    "Q75": 0.75,
}

MAX_HTF_AGE_MINUTES = {
    "M15": 20,
    "H1": 65,
}

TOKYO = ZoneInfo("Asia/Tokyo")
LONDON = ZoneInfo("Europe/London")
NEW_YORK = ZoneInfo("America/New_York")


# ============================================================
# FEATURE SELECTION
# ============================================================

M5_PREVIOUS_FEATURES = [
    "atr14_wilder",
    "atr14_previous",
    "range_atr",
    "body_atr",
    "upper_wick_atr",
    "lower_wick_atr",
    "body_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "closing_position",
    "candle_direction",
    "is_bullish",
    "is_bearish",
    "is_neutral",
    "body_strength",
    "strong_body",
    "small_body",
    "long_upper_wick",
    "long_lower_wick",
    "wick_dominance",
    "doji_like",
    "hammer_like",
    "shooting_star_like",
    "bullish_engulfing",
    "bearish_engulfing",
    "inside_bar",
    "outside_bar",
    "consecutive_bullish_2",
    "consecutive_bearish_2",
    "alternating_candles_2",
    "return_2_bars",
    "directional_return_atr_2",
    "consecutive_bullish_3",
    "consecutive_bearish_3",
    "alternating_candles_3",
    "return_3_bars",
    "directional_return_atr_3",
    "consecutive_bullish_5",
    "consecutive_bearish_5",
    "alternating_candles_5",
    "return_5_bars",
    "directional_return_atr_5",
    "previous_body_ratio",
    "body_ratio_mean_5",
    "range_mean_5",
    "relative_tick_volume",
    "tick_volume_change",
    "zero_tick_volume",
    "spread",
    "spread_anomaly",
]

HTF_FEATURES = [
    "atr14_wilder",
    "range_atr",
    "body_atr",
    "body_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "closing_position",
    "candle_direction",
    "is_bullish",
    "is_bearish",
    "is_neutral",
    "strong_body",
    "small_body",
    "return_2_bars",
    "return_3_bars",
    "return_5_bars",
    "directional_return_atr_2",
    "directional_return_atr_3",
    "directional_return_atr_5",
    "relative_tick_volume",
]


# ============================================================
# UTILITIES
# ============================================================

def log(message=""):
    print(message, flush=True)


def load_feature_file(path, timeframe):

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = {
        "time",
        "open",
        "high",
        "low",
        "close",
        "atr14_wilder",
        "segment_id",
        "is_contiguous",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{timeframe}: Missing required columns: "
            f"{sorted(missing)}"
        )

    df["time"] = pd.to_datetime(
        df["time"],
        utc=True,
        errors="coerce",
    )

    if df["time"].isna().any():
        raise ValueError(
            f"{timeframe}: Invalid timestamps detected."
        )

    if df["time"].duplicated().any():
        raise ValueError(
            f"{timeframe}: Duplicate timestamps detected."
        )

    df = df.sort_values("time").reset_index(drop=True)

    if not df["time"].is_monotonic_increasing:
        raise ValueError(
            f"{timeframe}: Timestamps are not chronological."
        )

    return df


# ============================================================
# CAUSAL VOLATILITY REGIMES
# ============================================================

def add_volatility_regimes(
    df,
    timeframe,
    classification_atr=None,
    historical_shift=1,
):

    df = df.copy()

    lookback = VOLATILITY_LOOKBACK[timeframe]
    min_periods = VOLATILITY_MIN_PERIODS[timeframe]

    if classification_atr is None:
        classification_atr = df["atr14_wilder"]

    classification_atr = pd.Series(
        classification_atr,
        index=df.index,
    )

    historical_atr = df["atr14_wilder"].shift(
        historical_shift
    )

    rolling = historical_atr.rolling(
        window=lookback,
        min_periods=min_periods,
    )

    df["volatility_q25"] = rolling.quantile(
        VOLATILITY_QUANTILES["Q25"]
    )

    df["volatility_q50"] = rolling.quantile(
        VOLATILITY_QUANTILES["Q50"]
    )

    df["volatility_q75"] = rolling.quantile(
        VOLATILITY_QUANTILES["Q75"]
    )

    available = (
        classification_atr.notna()
        & df["volatility_q75"].notna()
    )

    df["volatility_regime"] = np.select(
        [
            ~available,
            classification_atr <= df["volatility_q25"],
            classification_atr <= df["volatility_q50"],
            classification_atr <= df["volatility_q75"],
        ],
        [
            "Unavailable",
            "Q1_Low",
            "Q2_Lower_Middle",
            "Q3_Upper_Middle",
        ],
        default="Q4_High",
    )

    df["volatility_threshold_available"] = (
        df["volatility_q75"].notna()
    ).astype(int)

    df["volatility_classification_atr"] = (
        classification_atr
    )

    return df


# ============================================================
# SESSION CLASSIFICATION
# ============================================================

def classify_session(timestamp):

    timestamp = timestamp.to_pydatetime()

    tokyo_time = timestamp.astimezone(TOKYO)
    london_time = timestamp.astimezone(LONDON)
    new_york_time = timestamp.astimezone(NEW_YORK)

    tokyo_active = (
        9 <= tokyo_time.hour < 18
    )

    london_active = (
        8 <= london_time.hour < 17
    )

    new_york_active = (
        8 <= new_york_time.hour < 17
    )

    if london_active and new_york_active:
        return "London_NewYork_Overlap"

    if london_active:
        return "London"

    if new_york_active:
        return "NewYork"

    if tokyo_active:
        return "Asia"

    return "Other"


# ============================================================
# M5 PRE-INTERACTION CONTEXT
# ============================================================

def build_m5_context(m5):

    log("\nBuilding M5 pre-interaction context...")

    df = m5.copy()

    for column in M5_PREVIOUS_FEATURES:

        if column not in df.columns:
            raise ValueError(
                f"Missing M5 feature: {column}"
            )

        df[f"pre_m5_{column}"] = (
            df[column].shift(1)
        )

    contiguous = (
        df["is_contiguous"].fillna(False)
    )

    previous_columns = [
        f"pre_m5_{column}"
        for column in M5_PREVIOUS_FEATURES
    ]

    df.loc[
        ~contiguous,
        previous_columns
    ] = np.nan

    df["pre_m5_context_available"] = (
        contiguous
    ).astype(int)

    pre_interaction_atr = (
        df["atr14_wilder"].shift(1)
    )

    df["pre_interaction_atr"] = (
        pre_interaction_atr
    )

    df.loc[
        ~contiguous,
        "pre_interaction_atr"
    ] = np.nan

    df = add_volatility_regimes(
        df,
        "M5",
        classification_atr=pre_interaction_atr,
        historical_shift=2,
    )

    df["session"] = df["time"].apply(
        classify_session
    )

    df["utc_hour"] = df["time"].dt.hour

    df["utc_minute"] = df["time"].dt.minute

    return df


# ============================================================
# HIGHER-TIMEFRAME CONTEXT
# ============================================================

def prepare_higher_timeframe(df, timeframe):

    df = add_volatility_regimes(
        df,
        timeframe,
        classification_atr=df["atr14_wilder"],
        historical_shift=1,
    )

    duration = timedelta(
        minutes=TIMEFRAME_MINUTES[timeframe]
    )

    completion_column = (
        f"{timeframe.lower()}_completed_at"
    )

    df[completion_column] = (
        df["time"] + duration
    )

    selected = [
        completion_column,
        "time",
        "segment_id",
        "atr14_wilder",
        "volatility_q25",
        "volatility_q50",
        "volatility_q75",
        "volatility_regime",
        "volatility_threshold_available",
        "volatility_classification_atr",
    ]

    for column in HTF_FEATURES:

        if column in df.columns:
            selected.append(column)

    selected = list(dict.fromkeys(selected))

    result = df[selected].copy()

    rename = {}

    for column in result.columns:

        if column == completion_column:
            continue

        rename[column] = (
            f"{timeframe.lower()}_{column}"
        )

    result = result.rename(
        columns=rename
    )

    result = result.sort_values(
        completion_column
    ).reset_index(drop=True)

    # Correct uniqueness check:
    # perform this on the original HTF observations,
    # before they are repeated across M5 rows.

    if result[completion_column].duplicated().any():

        raise ValueError(
            f"{timeframe}: Duplicate source completion timestamps."
        )

    return result


def merge_higher_timeframe(
    m5_context,
    higher_timeframe,
    timeframe,
):

    log(
        f"\nAligning completed {timeframe} candles..."
    )

    htf = prepare_higher_timeframe(
        higher_timeframe,
        timeframe,
    )

    completion_column = (
        f"{timeframe.lower()}_completed_at"
    )

    age_column = (
        f"{timeframe.lower()}_age_minutes"
    )

    available_column = (
        f"{timeframe.lower()}_context_available"
    )

    left = m5_context.sort_values(
        "time"
    ).copy()

    right = htf.sort_values(
        completion_column
    ).copy()

    if completion_column in left.columns:
        raise ValueError(
            f"Column collision detected: {completion_column}"
        )

    merged = pd.merge_asof(
        left,
        right,
        left_on="time",
        right_on=completion_column,
        direction="backward",
        allow_exact_matches=True,
    )

    merged[age_column] = (
        merged["time"]
        - merged[completion_column]
    ).dt.total_seconds() / 60.0

    fresh = (
        merged[age_column].notna()
        & (
            merged[age_column] >= 0
        )
        & (
            merged[age_column]
            <= MAX_HTF_AGE_MINUTES[timeframe]
        )
    )

    merged[available_column] = (
        fresh
    ).astype(int)

    return merged


# ============================================================
# FEATURE AVAILABILITY AUDIT
# ============================================================

def build_feature_availability_audit(df):

    rows = []

    for column in df.columns:

        rows.append({
            "feature": column,
            "dtype": str(df[column].dtype),
            "available_count": int(
                df[column].notna().sum()
            ),
            "missing_count": int(
                df[column].isna().sum()
            ),
            "missing_percentage": (
                df[column].isna().mean() * 100
            ),
            "unique_values": int(
                df[column].nunique(dropna=True)
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# TEMPORAL ALIGNMENT AUDIT
# ============================================================

def build_temporal_alignment_audit(df):

    rows = []

    for timeframe in ["M15", "H1"]:

        prefix = timeframe.lower()

        completed_column = (
            f"{prefix}_completed_at"
        )

        age_column = (
            f"{prefix}_age_minutes"
        )

        available_column = (
            f"{prefix}_context_available"
        )

        available = (
            df[available_column] == 1
        )

        matched = (
            df[completed_column].notna()
        )

        future_leaks = (
            matched
            & (
                df[completed_column]
                > df["time"]
            )
        )

        rows.append({
            "timeframe": timeframe,
            "total_m5_rows": len(df),
            "matched_rows": int(
                matched.sum()
            ),
            "usable_rows": int(
                available.sum()
            ),
            "stale_rows": int(
                (matched & ~available).sum()
            ),
            "missing_rows": int(
                (~matched).sum()
            ),
            "future_timestamp_matches": int(
                future_leaks.sum()
            ),
            "maximum_age_minutes": (
                df.loc[
                    available,
                    age_column
                ].max()
                if available.any()
                else np.nan
            ),
            "minimum_age_minutes": (
                df.loc[
                    available,
                    age_column
                ].min()
                if available.any()
                else np.nan
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# MISSINGNESS AUDIT
# ============================================================

def build_missingness_audit(df):

    rows = []

    for column in df.columns:

        missing = df[column].isna()

        if missing.any():

            rows.append({
                "feature": column,
                "missing_count": int(
                    missing.sum()
                ),
                "missing_percentage": (
                    missing.mean() * 100
                ),
            })

    return pd.DataFrame(rows)


# ============================================================
# VALIDATION
# ============================================================

def validate_dataset(df, original_m5):

    checks = []

    def record(name, passed, details=""):

        checks.append({
            "check": name,
            "passed": bool(passed),
            "details": str(details),
        })

    record(
        "M5 row count preserved",
        len(df) == len(original_m5),
        f"{len(df)} rows",
    )

    record(
        "M5 timestamps preserved",
        df["time"].equals(original_m5["time"]),
    )

    record(
        "M5 OHLC preserved",
        all(
            np.array_equal(
                df[column].to_numpy(),
                original_m5[column].to_numpy(),
                equal_nan=True,
            )
            for column in [
                "open",
                "high",
                "low",
                "close",
            ]
        ),
    )

    record(
        "No duplicate M5 timestamps",
        not df["time"].duplicated().any(),
    )

    record(
        "M5 timestamps chronological",
        df["time"].is_monotonic_increasing,
    )

    for timeframe in ["M15", "H1"]:

        prefix = timeframe.lower()

        completed = (
            f"{prefix}_completed_at"
        )

        available = (
            f"{prefix}_context_available"
        )

        age = (
            f"{prefix}_age_minutes"
        )

        future_matches = (
            df[completed].notna()
            & (
                df[completed] > df["time"]
            )
        )

        record(
            f"{timeframe} no future candle leakage",
            not future_matches.any(),
            f"{future_matches.sum()} future matches",
        )

        valid_age = df.loc[
            df[available] == 1,
            age
        ]

        record(
            f"{timeframe} usable ages nonnegative",
            (
                valid_age.ge(0).all()
                if len(valid_age)
                else True
            ),
        )

        record(
            f"{timeframe} usable ages within limit",
            (
                valid_age.le(
                    MAX_HTF_AGE_MINUTES[timeframe]
                ).all()
                if len(valid_age)
                else True
            ),
        )

    record(
        "No missing session classifications",
        df["session"].notna().all(),
    )

    record(
        "Pre-interaction context unavailable across gaps",
        (
            df.loc[
                ~df["is_contiguous"].fillna(False),
                "pre_m5_context_available"
            ] == 0
        ).all(),
    )

    expected_pre_atr = (
        original_m5["atr14_wilder"].shift(1)
    )

    expected_pre_atr = expected_pre_atr.where(
        original_m5["is_contiguous"].fillna(False)
    )

    actual_pre_atr = df["pre_interaction_atr"]

    atr_equal = np.allclose(
        actual_pre_atr.to_numpy(dtype=float),
        expected_pre_atr.to_numpy(dtype=float),
        equal_nan=True,
    )

    record(
        "Pre-interaction ATR uses previous candle",
        atr_equal,
    )

    expected_thresholds = (
        original_m5["atr14_wilder"]
        .shift(2)
        .rolling(
            window=VOLATILITY_LOOKBACK["M5"],
            min_periods=VOLATILITY_MIN_PERIODS["M5"],
        )
        .quantile(0.75)
    )

    threshold_equal = np.allclose(
        df["volatility_q75"].to_numpy(dtype=float),
        expected_thresholds.to_numpy(dtype=float),
        equal_nan=True,
    )

    record(
        "M5 volatility thresholds exclude classified observation",
        threshold_equal,
    )

    return pd.DataFrame(checks)


# ============================================================
# MAIN
# ============================================================

def main():

    log("=" * 90)
    log("ATLAS V21.3.1")
    log("CONTEXTUAL FEATURE CONSTRUCTION")
    log("=" * 90)

    # --------------------------------------------------------
    # LOAD
    # --------------------------------------------------------

    log("\nLoading feature datasets...")

    m5 = load_feature_file(
        M5_FILE,
        "M5",
    )

    m15 = load_feature_file(
        M15_FILE,
        "M15",
    )

    h1 = load_feature_file(
        H1_FILE,
        "H1",
    )

    log(f"M5 rows:  {len(m5):,}")
    log(f"M15 rows: {len(m15):,}")
    log(f"H1 rows:  {len(h1):,}")

    # --------------------------------------------------------
    # BUILD M5
    # --------------------------------------------------------

    context = build_m5_context(m5)

    # --------------------------------------------------------
    # MERGE M15
    # --------------------------------------------------------

    context = merge_higher_timeframe(
        context,
        m15,
        "M15",
    )

    # --------------------------------------------------------
    # MERGE H1
    # --------------------------------------------------------

    context = merge_higher_timeframe(
        context,
        h1,
        "H1",
    )

    # --------------------------------------------------------
    # SAVE FEATURE DATASET
    # --------------------------------------------------------

    output_file = (
        FEATURE_DIR
        / "XAUUSD_M5_contextual_features.csv"
    )

    context.to_csv(
        output_file,
        index=False,
    )

    log(
        f"\nSaved contextual features: {output_file}"
    )

    # --------------------------------------------------------
    # AUDITS
    # --------------------------------------------------------

    availability = build_feature_availability_audit(
        context
    )

    availability.to_csv(
        AUDIT_DIR
        / "v21_3_1_feature_availability.csv",
        index=False,
    )

    alignment = build_temporal_alignment_audit(
        context
    )

    alignment.to_csv(
        AUDIT_DIR
        / "v21_3_1_temporal_alignment.csv",
        index=False,
    )

    missingness = build_missingness_audit(
        context
    )

    missingness.to_csv(
        AUDIT_DIR
        / "v21_3_1_missingness.csv",
        index=False,
    )

    validation = validate_dataset(
        context,
        m5,
    )

    validation.to_csv(
        AUDIT_DIR
        / "v21_3_1_validation.csv",
        index=False,
    )

    # --------------------------------------------------------
    # VALIDATION STATUS
    # --------------------------------------------------------

    validation_passed = int(
        validation["passed"].sum()
    )

    validation_failed = int(
        (~validation["passed"]).sum()
    )

    all_checks_passed = (
        validation_failed == 0
    )

    # --------------------------------------------------------
    # MANIFEST
    # --------------------------------------------------------

    manifest = {
        "project": "ATLAS",
        "version": VERSION,
        "description": (
            "Leakage-conscious M5 contextual feature construction"
        ),
        "created_utc": (
            pd.Timestamp.now(tz="UTC").isoformat()
        ),
        "input_files": {
            "M5": str(M5_FILE),
            "M15": str(M15_FILE),
            "H1": str(H1_FILE),
        },
        "output_file": str(output_file),
        "rows": len(context),
        "columns": len(context.columns),
        "volatility_lookback": VOLATILITY_LOOKBACK,
        "volatility_min_periods": VOLATILITY_MIN_PERIODS,
        "volatility_quantiles": VOLATILITY_QUANTILES,
        "maximum_htf_age_minutes": MAX_HTF_AGE_MINUTES,
        "session_timezones": {
            "Asia": "Asia/Tokyo",
            "London": "Europe/London",
            "NewYork": "America/New_York",
        },
        "real_volume_used": False,
        "future_outcome_labels_created": False,
        "m5_preinteraction_features_shifted": True,
        "m5_volatility_classification": (
            "Previous candle ATR with historical thresholds "
            "excluding the classified observation"
        ),
        "higher_timeframe_alignment": (
            "Latest candle completed at or before M5 opening time"
        ),
        "higher_timeframe_completion_columns": [
            "m15_completed_at",
            "h1_completed_at",
        ],
        "missing_values_filled": False,
        "validation_checks": len(validation),
        "validation_passed": validation_passed,
        "validation_failed": validation_failed,
        "validation_status": (
            "PASS" if all_checks_passed else "FAIL"
        ),
    }

    manifest_file = (
        MANIFEST_DIR
        / "v21_3_1_manifest.json"
    )

    with open(
        manifest_file,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    log("\n" + "=" * 90)
    log("VALIDATION RESULTS")
    log("=" * 90)

    log(
        validation.to_string(index=False)
    )

    log("\n" + "=" * 90)
    log("HIGHER-TIMEFRAME ALIGNMENT")
    log("=" * 90)

    log(
        alignment.to_string(index=False)
    )

    log("\n" + "=" * 90)
    log("FINAL SUMMARY")
    log("=" * 90)

    log(f"Rows: {len(context):,}")
    log(f"Columns: {len(context.columns)}")

    log(
        f"Validation passed: {validation_passed}"
    )

    log(
        f"Validation failed: {validation_failed}"
    )

    log(f"Feature file: {output_file}")
    log(f"Manifest: {manifest_file}")

    if all_checks_passed:

        log("\nV21.3.1 COMPLETE. ALL VALIDATION CHECKS PASSED.")

    else:

        log("\nV21.3.1 VALIDATION FAILED.")

        sys.exit(1)


if __name__ == "__main__":
    main()