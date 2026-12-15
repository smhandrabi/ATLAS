from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V21.1
# CANDLESTICK FEATURE ENGINEERING
# ============================================================

PROJECT_DIR = Path(".")
RAW_DIR = PROJECT_DIR / "data" / "raw"

OUTPUT_DIR = PROJECT_DIR / "data" / "processed" / "v21" / "v21_1"
FEATURE_DIR = OUTPUT_DIR / "features"
AUDIT_DIR = OUTPUT_DIR / "audits"
MANIFEST_DIR = OUTPUT_DIR / "manifests"

TIMEFRAMES = {
    "M5": {"file": "XAUUSD_M5.csv", "minutes": 5},
    "M15": {"file": "XAUUSD_M15.csv", "minutes": 15},
    "H1": {"file": "XAUUSD_H1.csv", "minutes": 60},
}

ATR_PERIOD = 14
VOLUME_LOOKBACK = 288
SPREAD_LOOKBACK = 288
SPREAD_QUANTILE = 0.99
SEQUENCE_LENGTHS = [2, 3, 5]

REQUIRED_COLUMNS = [
    "time", "open", "high", "low", "close",
    "tick_volume", "spread", "real_volume",
]


def create_directories():
    for directory in [FEATURE_DIR, AUDIT_DIR, MANIFEST_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def load_source_data(timeframe, config):
    path = RAW_DIR / config["file"]
    if not path.exists():
        raise FileNotFoundError(f"Source file not found: {path}")

    df = pd.read_csv(path)

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(
            f"{timeframe}: Missing columns: {missing_columns}"
        )

    df = df[REQUIRED_COLUMNS].copy()
    df["time"] = pd.to_datetime(
        df["time"], utc=True, errors="coerce"
    )

    numeric_columns = [
        "open", "high", "low", "close",
        "tick_volume", "spread", "real_volume",
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    return df


def audit_source_data(df, timeframe, interval_minutes):
    interval = pd.Timedelta(minutes=interval_minutes)
    differences = df["time"].diff()
    valid_differences = differences.dropna()

    return {
        "timeframe": timeframe,
        "rows": int(len(df)),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_timestamps": int(df["time"].duplicated().sum()),
        "invalid_timestamps": int(df["time"].isna().sum()),
        "chronological": bool(
            df["time"].dropna().is_monotonic_increasing
        ),
        "invalid_ohlc": int((
            (df["high"] < df["low"])
            | (df["open"] > df["high"])
            | (df["open"] < df["low"])
            | (df["close"] > df["high"])
            | (df["close"] < df["low"])
        ).sum()),
        "zero_range_candles": int(
            (df["high"] == df["low"]).sum()
        ),
        "zero_real_volume_rows": int(
            (df["real_volume"] == 0).sum()
        ),
        "off_grid_intervals": int(
            (valid_differences.mod(interval) != pd.Timedelta(0)).sum()
        ),
        "normal_intervals": int(
            (valid_differences == interval).sum()
        ),
        "longer_intervals": int(
            (valid_differences > interval).sum()
        ),
        "first_timestamp": (
            str(df["time"].min())
            if df["time"].notna().any() else None
        ),
        "last_timestamp": (
            str(df["time"].max())
            if df["time"].notna().any() else None
        ),
    }


def build_gap_analysis(df, timeframe, interval_minutes):
    result = pd.DataFrame({"time": df["time"]})
    result["previous_time"] = result["time"].shift(1)
    result["interval_minutes"] = (
        result["time"] - result["previous_time"]
    ).dt.total_seconds() / 60
    result["expected_interval_minutes"] = interval_minutes
    result["is_first_observation"] = result["previous_time"].isna()
    result["is_contiguous"] = (
        result["interval_minutes"] == interval_minutes
    )
    result["is_gap"] = (
        result["interval_minutes"] > interval_minutes
    )
    result["timeframe"] = timeframe
    return result


def assign_continuity_segments(df, interval_minutes):
    expected_interval = pd.Timedelta(minutes=interval_minutes)
    differences = df["time"].diff()

    segment_break = (
        differences.notna()
        & (differences != expected_interval)
    )

    df["segment_id"] = segment_break.cumsum().astype(int)
    df["is_contiguous"] = differences == expected_interval
    df["is_first_observation"] = differences.isna()
    df["gap_before_candle"] = (
        differences.notna()
        & (differences > expected_interval)
    )
    return df


def calculate_atr(df, period=14):
    previous_close = df["close"].shift(1)

    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    return true_range, atr


def safe_divide(numerator, denominator):
    denominator = denominator.replace(0, np.nan)
    return numerator / denominator


def build_candle_anatomy(df):
    df["candle_range"] = df["high"] - df["low"]
    df["candle_body"] = (
        df["close"] - df["open"]
    ).abs()
    df["upper_wick"] = (
        df["high"] - df[["open", "close"]].max(axis=1)
    )
    df["lower_wick"] = (
        df[["open", "close"]].min(axis=1) - df["low"]
    )

    df["body_ratio"] = safe_divide(
        df["candle_body"], df["candle_range"]
    )
    df["upper_wick_ratio"] = safe_divide(
        df["upper_wick"], df["candle_range"]
    )
    df["lower_wick_ratio"] = safe_divide(
        df["lower_wick"], df["candle_range"]
    )
    df["closing_position"] = safe_divide(
        df["close"] - df["low"], df["candle_range"]
    )
    df["opening_position"] = safe_divide(
        df["open"] - df["low"], df["candle_range"]
    )

    df["candle_direction"] = np.select(
        [df["close"] > df["open"], df["close"] < df["open"]],
        ["Bullish", "Bearish"],
        default="Neutral",
    )
    df["is_bullish"] = (df["close"] > df["open"]).astype(int)
    df["is_bearish"] = (df["close"] < df["open"]).astype(int)
    df["is_neutral"] = (df["close"] == df["open"]).astype(int)
    df["zero_range"] = (df["candle_range"] == 0).astype(int)

    anatomy_sum = (
        df["candle_body"] + df["upper_wick"] + df["lower_wick"]
    )
    df["anatomy_residual"] = df["candle_range"] - anatomy_sum
    df["anatomy_valid"] = (
        df["anatomy_residual"].abs() < 1e-9
    ).astype(int)

    return df


def build_candle_characteristics(df):
    df["body_strength"] = np.select(
        [df["body_ratio"] >= 0.70, df["body_ratio"] <= 0.30],
        ["Strong", "Small"],
        default="Intermediate",
    )
    df["strong_body"] = (df["body_ratio"] >= 0.70).astype(int)
    df["small_body"] = (df["body_ratio"] <= 0.30).astype(int)
    df["long_upper_wick"] = (
        df["upper_wick_ratio"] >= 0.50
    ).astype(int)
    df["long_lower_wick"] = (
        df["lower_wick_ratio"] >= 0.50
    ).astype(int)

    df["wick_dominance"] = np.select(
        [
            df["upper_wick"] > df["lower_wick"],
            df["lower_wick"] > df["upper_wick"],
        ],
        ["Upper", "Lower"],
        default="Equal",
    )
    df["upper_wick_to_body"] = safe_divide(
        df["upper_wick"], df["candle_body"]
    )
    df["lower_wick_to_body"] = safe_divide(
        df["lower_wick"], df["candle_body"]
    )

    df["doji_like"] = (
        (df["body_ratio"] <= 0.10)
        & (df["zero_range"] == 0)
    ).astype(int)

    positive_body = df["candle_body"] > 0
    df["hammer_like"] = (
        positive_body
        & (df["lower_wick"] >= 2 * df["candle_body"])
        & (df["upper_wick"] <= df["candle_body"])
        & (df["body_ratio"] <= 0.40)
    ).astype(int)
    df["shooting_star_like"] = (
        positive_body
        & (df["upper_wick"] >= 2 * df["candle_body"])
        & (df["lower_wick"] <= df["candle_body"])
        & (df["body_ratio"] <= 0.40)
    ).astype(int)

    return df


def build_atr_features(df):
    df["true_range"], df["atr14_wilder"] = calculate_atr(
        df, ATR_PERIOD
    )
    df["atr14_previous"] = df["atr14_wilder"].shift(1)

    df["range_atr"] = safe_divide(
        df["candle_range"], df["atr14_previous"]
    )
    df["body_atr"] = safe_divide(
        df["candle_body"], df["atr14_previous"]
    )
    df["upper_wick_atr"] = safe_divide(
        df["upper_wick"], df["atr14_previous"]
    )
    df["lower_wick_atr"] = safe_divide(
        df["lower_wick"], df["atr14_previous"]
    )
    return df


def grouped_shift(df, column, periods=1):
    return df.groupby("segment_id", sort=False)[column].shift(periods)


def build_two_candle_patterns(df):
    previous_open = grouped_shift(df, "open")
    previous_close = grouped_shift(df, "close")
    previous_high = grouped_shift(df, "high")
    previous_low = grouped_shift(df, "low")

    valid_previous = (
        df["is_contiguous"] & ~df["is_first_observation"]
    )

    df["bullish_engulfing"] = (
        valid_previous
        & (previous_close < previous_open)
        & (df["close"] > df["open"])
        & (df["open"] <= previous_close)
        & (df["close"] >= previous_open)
    ).astype(int)

    df["bearish_engulfing"] = (
        valid_previous
        & (previous_close > previous_open)
        & (df["close"] < df["open"])
        & (df["open"] >= previous_close)
        & (df["close"] <= previous_open)
    ).astype(int)

    df["inside_bar"] = (
        valid_previous
        & (df["high"] < previous_high)
        & (df["low"] > previous_low)
    ).astype(int)

    df["outside_bar"] = (
        valid_previous
        & (df["high"] > previous_high)
        & (df["low"] < previous_low)
    ).astype(int)

    df["inside_or_equal_bar"] = (
        valid_previous
        & (df["high"] <= previous_high)
        & (df["low"] >= previous_low)
        & (
            (df["high"] < previous_high)
            | (df["low"] > previous_low)
        )
    ).astype(int)

    df["outside_or_equal_bar"] = (
        valid_previous
        & (df["high"] >= previous_high)
        & (df["low"] <= previous_low)
        & (
            (df["high"] > previous_high)
            | (df["low"] < previous_low)
        )
    ).astype(int)

    return df


def build_sequence_features(df):
    grouped = df.groupby("segment_id", sort=False)

    for length in SEQUENCE_LENGTHS:
        bullish_columns = []
        bearish_columns = []
        direction_columns = []

        for lag in range(length):
            if lag == 0:
                bullish = df["is_bullish"]
                bearish = df["is_bearish"]
                direction = df["candle_direction"]
            else:
                bullish = grouped["is_bullish"].shift(lag)
                bearish = grouped["is_bearish"].shift(lag)
                direction = grouped["candle_direction"].shift(lag)

            bullish_columns.append(bullish)
            bearish_columns.append(bearish)
            direction_columns.append(direction)

        bullish_sum = pd.concat(
            bullish_columns, axis=1
        ).sum(axis=1, min_count=length)
        bearish_sum = pd.concat(
            bearish_columns, axis=1
        ).sum(axis=1, min_count=length)

        df[f"bullish_count_{length}"] = bullish_sum
        df[f"bearish_count_{length}"] = bearish_sum

        df[f"consecutive_bullish_{length}"] = (
            bullish_sum == length
        ).fillna(False).astype(int)
        df[f"consecutive_bearish_{length}"] = (
            bearish_sum == length
        ).fillna(False).astype(int)

        # True alternation requires every adjacent pair to switch
        # between Bullish and Bearish. Neutral candles do not qualify.
        alternating = pd.Series(True, index=df.index)
        enough_history = pd.Series(True, index=df.index)

        for position in range(length):
            direction = direction_columns[position]
            valid_direction = direction.isin(["Bullish", "Bearish"])
            enough_history &= valid_direction

            if position > 0:
                previous_direction = direction_columns[position - 1]
                alternating &= direction.ne(previous_direction)

        df[f"alternating_candles_{length}"] = (
            alternating & enough_history
        ).astype(int)

        previous_close = grouped["close"].shift(length)
        df[f"return_{length}_bars"] = (
            safe_divide(df["close"], previous_close) - 1
        )
        df[f"directional_return_atr_{length}"] = safe_divide(
            df["close"] - previous_close,
            df["atr14_previous"],
        )

    df["previous_body_ratio"] = grouped["body_ratio"].shift(1)

    df["body_ratio_mean_5"] = grouped["body_ratio"].transform(
        lambda x: x.rolling(5, min_periods=5).mean()
    )
    df["range_mean_5"] = grouped["candle_range"].transform(
        lambda x: x.rolling(5, min_periods=5).mean()
    )

    return df


def build_volume_features(df):
    df["tick_volume"] = df["tick_volume"].astype(float)

    # Historical volume baselines may span market closures:
    # they use only previously observed candles, not future data.
    # Sequence features remain segmented and never cross gaps.
    df["tick_volume_median_previous"] = (
        df["tick_volume"]
        .shift(1)
        .rolling(VOLUME_LOOKBACK, min_periods=30)
        .median()
    )

    df["relative_tick_volume"] = safe_divide(
        df["tick_volume"], df["tick_volume_median_previous"]
    )
    # A one-candle change is a sequence feature, so do not compare
    # volume across a market/session gap.
    df["tick_volume_change"] = (
        df.groupby("segment_id")["tick_volume"].pct_change()
    )
    df["zero_tick_volume"] = (
        df["tick_volume"] == 0
    ).astype(int)

    return df


def build_spread_features(df):
    df["spread"] = df["spread"].astype(float)

    # Historical spread baselines may span market closures:
    # the comparison uses only earlier observed candles.
    # This is not a candle sequence or pattern, so it does not
    # need to reset at a session gap.
    df["spread_q99_previous"] = (
        df["spread"]
        .shift(1)
        .rolling(
            SPREAD_LOOKBACK,
            min_periods=30,
        )
        .quantile(SPREAD_QUANTILE)
    )

    df["spread_anomaly"] = (
        df["spread"] > df["spread_q99_previous"]
    ).fillna(False).astype(int)

    return df


def validate_features(df, timeframe):
    anatomy_error = df["anatomy_residual"].abs() > 1e-9

    negative_components = (
        (df["candle_range"] < 0)
        | (df["candle_body"] < 0)
        | (df["upper_wick"] < 0)
        | (df["lower_wick"] < 0)
    )

    invalid_body_ratios = (
        (df["body_ratio"] < 0) | (df["body_ratio"] > 1)
    ).fillna(False)
    invalid_upper_ratios = (
        (df["upper_wick_ratio"] < 0)
        | (df["upper_wick_ratio"] > 1)
    ).fillna(False)
    invalid_lower_ratios = (
        (df["lower_wick_ratio"] < 0)
        | (df["lower_wick_ratio"] > 1)
    ).fillna(False)

    return {
        "timeframe": timeframe,
        "rows": int(len(df)),
        "anatomy_errors": int(anatomy_error.sum()),
        "negative_components": int(negative_components.sum()),
        "invalid_body_ratios": int(invalid_body_ratios.sum()),
        "invalid_upper_wick_ratios": int(invalid_upper_ratios.sum()),
        "invalid_lower_wick_ratios": int(invalid_lower_ratios.sum()),
        "zero_range_candles": int(df["zero_range"].sum()),
        "zero_range_body_ratios_not_null": int((
            (df["zero_range"] == 1) & df["body_ratio"].notna()
        ).sum()),
        "bullish_engulfing_count": int(df["bullish_engulfing"].sum()),
        "bearish_engulfing_count": int(df["bearish_engulfing"].sum()),
        "inside_bar_count": int(df["inside_bar"].sum()),
        "outside_bar_count": int(df["outside_bar"].sum()),
        "spread_anomaly_count": int(df["spread_anomaly"].sum()),
        "spread_threshold_available_rows": int(
            df["spread_q99_previous"].notna().sum()
        ),
        "alternating_2_count": int(
            df["alternating_candles_2"].sum()
        ),
        "alternating_3_count": int(
            df["alternating_candles_3"].sum()
        ),
        "alternating_5_count": int(
            df["alternating_candles_5"].sum()
        ),
        "gap_count": int(df["gap_before_candle"].sum()),
        "atr_available_rows": int(df["atr14_wilder"].notna().sum()),
    }


def build_features(df, timeframe, interval_minutes):
    df = df.copy()
    df = assign_continuity_segments(df, interval_minutes)
    df = build_candle_anatomy(df)
    df = build_candle_characteristics(df)
    df = build_atr_features(df)
    df = build_two_candle_patterns(df)
    df = build_sequence_features(df)
    df = build_volume_features(df)
    df = build_spread_features(df)
    df["timeframe"] = timeframe
    return df


def main():
    print("=" * 72)
    print("ATLAS V21.1 - CANDLESTICK FEATURE ENGINEERING")
    print("=" * 72)

    create_directories()

    source_audits = []
    feature_validations = []
    gap_analyses = []

    manifest = {
        "project": "ATLAS",
        "version": "V21.1",
        "description": "Candlestick feature engineering",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "atr_method": "Wilder smoothing",
        "atr_period": ATR_PERIOD,
        "atr_normalization": (
            "Current candle measurements divided by previous candle ATR14"
        ),
        "sequence_lengths": SEQUENCE_LENGTHS,
        "volume_lookback": VOLUME_LOOKBACK,
        "spread_lookback": SPREAD_LOOKBACK,
        "spread_anomaly_method": (
            "Current spread greater than previous 288-observation "
            "rolling 99th percentile across prior observed candles; "
            "minimum 30 prior observations; may span market closures"
        ),
        "real_volume_used_as_feature": False,
        "future_outcome_labels_created": False,
        "source_files": {},
        "output_files": {},
    }

    for timeframe, config in TIMEFRAMES.items():
        print()
        print("-" * 72)
        print(f"PROCESSING {timeframe}")
        print("-" * 72)

        interval_minutes = config["minutes"]
        source_df = load_source_data(timeframe, config)
        print(f"Source rows: {len(source_df):,}")

        source_audit = audit_source_data(
            source_df, timeframe, interval_minutes
        )
        source_audits.append(source_audit)

        if source_audit["invalid_timestamps"] > 0:
            raise ValueError(f"{timeframe}: Invalid timestamps found.")
        if source_audit["missing_values"] > 0:
            raise ValueError(f"{timeframe}: Missing values found.")
        if source_audit["duplicate_timestamps"] > 0:
            raise ValueError(f"{timeframe}: Duplicate timestamps found.")
        if not source_audit["chronological"]:
            raise ValueError(f"{timeframe}: Data is not chronological.")
        if source_audit["invalid_ohlc"] > 0:
            raise ValueError(f"{timeframe}: Invalid OHLC records found.")
        if source_audit["off_grid_intervals"] > 0:
            raise ValueError(f"{timeframe}: Off-grid intervals found.")

        gap_df = build_gap_analysis(
            source_df, timeframe, interval_minutes
        )
        gap_analyses.append(gap_df)

        features = build_features(
            source_df, timeframe, interval_minutes
        )

        validation = validate_features(features, timeframe)
        feature_validations.append(validation)

        output_path = (
            FEATURE_DIR
            / f"XAUUSD_{timeframe}_candlestick_features.csv"
        )
        features.to_csv(output_path, index=False)

        print(f"Features saved: {output_path}")
        print(f"Feature rows: {len(features):,}")
        print("Zero-range candles:", validation["zero_range_candles"])
        print("Anatomy errors:", validation["anatomy_errors"])
        print("Gap count:", validation["gap_count"])
        print("ATR available rows:", validation["atr_available_rows"])
        print("Spread anomalies:", validation["spread_anomaly_count"])
        print(
            "Spread thresholds available:",
            validation["spread_threshold_available_rows"],
        )

        manifest["source_files"][timeframe] = {
            "path": str(RAW_DIR / config["file"]),
            "rows": int(len(source_df)),
        }
        manifest["output_files"][timeframe] = {
            "path": str(output_path),
            "rows": int(len(features)),
            "columns": int(len(features.columns)),
        }

    source_audit_df = pd.DataFrame(source_audits)
    validation_df = pd.DataFrame(feature_validations)
    gap_analysis_df = pd.concat(gap_analyses, ignore_index=True)

    source_audit_path = AUDIT_DIR / "v21_1_data_quality_audit.csv"
    validation_path = AUDIT_DIR / "v21_1_feature_validation.csv"
    gap_path = AUDIT_DIR / "v21_1_gap_analysis.csv"

    source_audit_df.to_csv(source_audit_path, index=False)
    validation_df.to_csv(validation_path, index=False)
    gap_analysis_df.to_csv(gap_path, index=False)

    manifest["audit_files"] = {
        "source_quality": str(source_audit_path),
        "feature_validation": str(validation_path),
        "gap_analysis": str(gap_path),
    }
    manifest["total_source_rows"] = int(
        sum(item["rows"] for item in source_audits)
    )
    manifest["total_feature_rows"] = int(
        sum(item["rows"] for item in feature_validations)
    )

    manifest_path = MANIFEST_DIR / "v21_1_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    print()
    print("=" * 72)
    print("V21.1 FEATURE ENGINEERING COMPLETE")
    print("=" * 72)
    print()
    print("SOURCE AUDIT")
    print(source_audit_df.to_string(index=False))
    print()
    print("FEATURE VALIDATION")
    print(validation_df.to_string(index=False))
    print()
    print("TOTAL SOURCE ROWS:", f"{manifest['total_source_rows']:,}")
    print("TOTAL FEATURE ROWS:", f"{manifest['total_feature_rows']:,}")
    print()
    print("OUTPUT DIRECTORY:")
    print(OUTPUT_DIR)
    print()
    print("MANIFEST:")
    print(manifest_path)
    print()
    print("=" * 72)


if __name__ == "__main__":
    main()
