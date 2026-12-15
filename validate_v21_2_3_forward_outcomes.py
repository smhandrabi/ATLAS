
from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V21.2.4
# FORWARD OUTCOME INTEGRITY VALIDATION
# ============================================================

BASE_DIR = Path("data/processed")

FEATURE_DIR = (
    BASE_DIR
    / "v21"
    / "v21_1"
    / "features"
)

V21_2_DIR = (
    BASE_DIR
    / "v21"
    / "v21_2"
)

EVENT_DIR = V21_2_DIR / "interaction_events"

OUTCOME_DIR = V21_2_DIR / "forward_outcomes"

AUDIT_DIR = V21_2_DIR / "audits"

MANIFEST_DIR = V21_2_DIR / "manifests"


# ============================================================
# CONFIGURATION
# ============================================================

THRESHOLDS = [
    "015",
    "025",
    "035",
]

HORIZONS = [
    3,
    6,
    12,
    24,
]

TIMEFRAME_MINUTES = 5

FLOAT_ATOL = 1e-8
FLOAT_RTOL = 1e-8


# ============================================================
# REQUIRED COLUMNS
# ============================================================

MARKET_COLUMNS = [
    "time",
    "high",
    "low",
    "close",
    "segment_id",
    "is_contiguous",
    "atr14_wilder",
]

EVENT_COLUMNS = [
    "target_index",
    "interaction_time",
    "interaction_close",
    "interaction_atr14",
    "region_id",
]

OUTCOME_COLUMNS = [
    "horizon_candles",
    "horizon_minutes",
    "future_end_index",
    "future_time",
    "future_close",
    "future_candle_high",
    "future_candle_low",
    "future_window_max_high",
    "future_window_min_low",
    "outcome_valid",
    "outcome_invalid_reason",
    "forward_return_price",
    "forward_return_atr",
    "forward_direction",
    "upward_excursion_price",
    "downward_excursion_price",
    "upward_excursion_atr",
    "downward_excursion_atr",
    "long_mfe_price",
    "long_mae_price",
    "long_mfe_atr",
    "long_mae_atr",
    "short_mfe_price",
    "short_mae_price",
    "short_mfe_atr",
    "short_mae_atr",
]

NUMERIC_OUTCOME_COLUMNS = [
    "future_close",
    "future_candle_high",
    "future_candle_low",
    "future_window_max_high",
    "future_window_min_low",
    "forward_return_price",
    "forward_return_atr",
    "upward_excursion_price",
    "downward_excursion_price",
    "upward_excursion_atr",
    "downward_excursion_atr",
    "long_mfe_price",
    "long_mae_price",
    "long_mfe_atr",
    "long_mae_atr",
    "short_mfe_price",
    "short_mae_price",
    "short_mfe_atr",
    "short_mae_atr",
]


# ============================================================
# DIRECTORY SETUP
# ============================================================

def create_directories():

    AUDIT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MANIFEST_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# BOOLEAN CONVERSION
# ============================================================

def convert_boolean(series):

    if series.dtype == bool:

        return series

    if pd.api.types.is_numeric_dtype(series):

        result = series.map({
            1: True,
            0: False,
        })

    else:

        values = (
            series.astype(str)
            .str.strip()
            .str.lower()
        )

        result = values.map({
            "true": True,
            "false": False,
            "1": True,
            "0": False,
        })

    if result.isna().any():

        raise ValueError(
            "Invalid boolean values encountered."
        )

    return result.astype(bool)


# ============================================================
# ASSERTION FRAMEWORK
# ============================================================

class Validator:

    def __init__(self, threshold):

        self.threshold = threshold

        self.checks = []

    def record(
        self,
        name,
        passed,
        failures=0,
        details=""
    ):

        self.checks.append({

            "threshold": self.threshold,

            "check": name,

            "passed": bool(passed),

            "failures": int(failures),

            "details": str(details),

        })

        status = "PASS" if passed else "FAIL"

        print(
            f"  [{status}] {name}"
            f" | failures={failures}"
        )

    def check_equal(
        self,
        name,
        actual,
        expected,
        details=""
    ):

        passed = actual == expected

        self.record(
            name,
            passed,
            0 if passed else 1,
            details
        )

    def check_mask(
        self,
        name,
        mask,
        details=""
    ):

        failures = int(
            (~np.asarray(mask, dtype=bool)).sum()
        )

        self.record(
            name,
            failures == 0,
            failures,
            details
        )

    def check_numeric(
        self,
        name,
        actual,
        expected,
        details=""
    ):

        actual = np.asarray(
            actual,
            dtype=float
        )

        expected = np.asarray(
            expected,
            dtype=float
        )

        equal = np.isclose(
            actual,
            expected,
            rtol=FLOAT_RTOL,
            atol=FLOAT_ATOL,
            equal_nan=True
        )

        self.check_mask(
            name,
            equal,
            details
        )

    def check_null(
        self,
        name,
        series,
        should_be_null,
        details=""
    ):

        actual = series.isna().to_numpy()

        expected = np.asarray(
            should_be_null,
            dtype=bool
        )

        self.check_mask(
            name,
            actual == expected,
            details
        )


# ============================================================
# LOAD MARKET DATA
# ============================================================

def load_market():

    path = (
        FEATURE_DIR
        / "XAUUSD_M5_candlestick_features.csv"
    )

    print("\nLoading market data...")

    df = pd.read_csv(path)

    missing = [
        column
        for column in MARKET_COLUMNS
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing market columns: {missing}"
        )

    df["time"] = pd.to_datetime(
        df["time"],
        utc=True,
        errors="coerce"
    )

    if df["time"].isna().any():

        raise ValueError(
            "Invalid market timestamps."
        )

    df["is_contiguous"] = convert_boolean(
        df["is_contiguous"]
    )

    df = df.reset_index(drop=True)

    print(
        f"Market rows: {len(df):,}"
    )

    return df


# ============================================================
# LOAD EVENTS
# ============================================================

def load_events(threshold):

    path = (
        EVENT_DIR
        / f"v21_2_1_interaction_events_{threshold}.csv"
    )

    df = pd.read_csv(
        path,
        dtype={
            "region_id": str,
        }
    )

    missing = [
        column
        for column in EVENT_COLUMNS
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing event columns: {missing}"
        )

    df["interaction_time"] = pd.to_datetime(
        df["interaction_time"],
        utc=True,
        errors="coerce"
    )

    df["target_index"] = pd.to_numeric(
        df["target_index"],
        errors="raise"
    ).astype(np.int64)

    return df


# ============================================================
# LOAD OUTCOMES
# ============================================================

def load_outcomes(threshold):

    path = (
        OUTCOME_DIR
        / f"v21_2_3_forward_outcomes_{threshold}.csv"
    )

    df = pd.read_csv(
        path,
        dtype={
            "region_id": str,
            "outcome_invalid_reason": str,
            "forward_direction": str,
        }
    )

    missing = [
        column
        for column in OUTCOME_COLUMNS
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing outcome columns: {missing}"
        )

    df["interaction_time"] = pd.to_datetime(
        df["interaction_time"],
        utc=True
    )

    df["future_time"] = pd.to_datetime(
        df["future_time"],
        utc=True,
        errors="coerce"
    )

    df["outcome_valid"] = convert_boolean(
        df["outcome_valid"]
    )

    return df


# ============================================================
# VALIDATE EVENT PRESERVATION
# ============================================================

def validate_event_preservation(
    validator,
    events,
    outcomes
):

    print("\nValidating event preservation...")

    event_keys = [
        "target_index",
        "region_id",
    ]

    original = events[
        event_keys
    ].copy()

    produced = outcomes[
        event_keys
    ].drop_duplicates()

    original_index = pd.MultiIndex.from_frame(
        original
    )

    produced_index = pd.MultiIndex.from_frame(
        produced
    )

    validator.check_equal(
        "Unique event observations preserved",
        len(produced_index),
        len(original_index)
    )

    missing = original_index.difference(
        produced_index
    )

    extra = produced_index.difference(
        original_index
    )

    validator.check_equal(
        "Missing original event observations",
        len(missing),
        0
    )

    validator.check_equal(
        "Unexpected event observations",
        len(extra),
        0
    )

    expected_rows = (
        len(events) * len(HORIZONS)
    )

    validator.check_equal(
        "Total outcome row count",
        len(outcomes),
        expected_rows
    )

    duplicate_keys = outcomes.duplicated(
        event_keys + ["horizon_candles"]
    )

    validator.check_equal(
        "Duplicate event-horizon observations",
        int(duplicate_keys.sum()),
        0
    )

    counts = (
        outcomes.groupby(event_keys)
        ["horizon_candles"]
        .agg(list)
    )

    expected_horizons = sorted(HORIZONS)

    complete = counts.apply(
        lambda values: sorted(values)
        == expected_horizons
    )

    validator.check_mask(
        "Every event has exactly four horizons",
        complete.to_numpy()
    )


# ============================================================
# EXPECTED OUTCOME VALIDITY
# ============================================================

def expected_invalid_reason(
    start,
    horizon,
    market
):

    n = len(market)

    end = start + horizon

    if start < 0 or end >= n:

        return "OUT_OF_BOUNDS"

    future_indices = np.arange(
        start + 1,
        end + 1
    )

    segments = market[
        "segment_id"
    ].to_numpy()

    if not np.all(
        segments[future_indices]
        == segments[start]
    ):

        return "CROSSES_MARKET_SEGMENT"

    contiguous = market[
        "is_contiguous"
    ].to_numpy(dtype=bool)

    if not np.all(
        contiguous[future_indices]
    ):

        return "NON_CONTIGUOUS_FUTURE_WINDOW"

    times = market[
        "time"
    ].to_numpy(dtype="datetime64[ns]")

    expected_times = (
        times[start]
        + np.arange(
            1,
            horizon + 1
        ) * np.timedelta64(
            TIMEFRAME_MINUTES,
            "m"
        )
    )

    if not np.array_equal(
        times[future_indices],
        expected_times
    ):

        return "INVALID_FUTURE_TIMESTAMPS"

    atr = market[
        "atr14_wilder"
    ].iloc[start]

    if (
        pd.isna(atr)
        or not np.isfinite(atr)
        or atr <= 0
    ):

        return "INVALID_INTERACTION_ATR"

    return "VALID"


# ============================================================
# VALIDATE ONE HORIZON
# ============================================================

def validate_horizon(
    validator,
    subset,
    market,
    horizon
):

    print(
        f"\nValidating horizon {horizon}..."
    )

    n_market = len(market)

    market_high = market[
        "high"
    ].to_numpy(dtype=float)

    market_low = market[
        "low"
    ].to_numpy(dtype=float)

    market_close = market[
        "close"
    ].to_numpy(dtype=float)

    market_time = market[
        "time"
    ].to_numpy(dtype="datetime64[ns]")

    event_index = subset[
        "target_index"
    ].to_numpy(dtype=np.int64)

    event_close = subset[
        "interaction_close"
    ].to_numpy(dtype=float)

    event_atr = subset[
        "interaction_atr14"
    ].to_numpy(dtype=float)

    future_end = subset[
        "future_end_index"
    ].to_numpy(dtype=np.int64)

    # --------------------------------------------------------
    # HORIZON IDENTIFIERS
    # --------------------------------------------------------

    validator.check_mask(
        "Correct horizon candle count",
        subset["horizon_candles"].to_numpy() == horizon
    )

    validator.check_mask(
        "Correct horizon duration",
        subset["horizon_minutes"].to_numpy()
        == horizon * TIMEFRAME_MINUTES
    )

    validator.check_mask(
        "Correct future endpoint index",
        future_end == event_index + horizon
    )

    # --------------------------------------------------------
    # EXPECTED VALIDITY
    # --------------------------------------------------------

    expected_reasons = np.array([
        expected_invalid_reason(
            int(index),
            horizon,
            market
        )
        for index in event_index
    ])

    actual_reasons = subset[
        "outcome_invalid_reason"
    ].astype(str).to_numpy()

    validator.check_mask(
        "Invalid reason independently reconstructed",
        actual_reasons == expected_reasons
    )

    expected_valid = (
        expected_reasons == "VALID"
    )

    actual_valid = subset[
        "outcome_valid"
    ].to_numpy(dtype=bool)

    validator.check_mask(
        "Outcome validity independently reconstructed",
        actual_valid == expected_valid
    )

    # --------------------------------------------------------
    # INDEX BOUNDS
    # --------------------------------------------------------

    in_bounds = (
        (event_index >= 0)
        & (future_end < n_market)
    )

    validator.check_mask(
        "All valid outcomes are within market bounds",
        (~actual_valid) | in_bounds
    )

    # --------------------------------------------------------
    # INVALID OUTCOME NULLS
    # --------------------------------------------------------

    for column in NUMERIC_OUTCOME_COLUMNS:

        validator.check_null(
            f"Invalid outcomes null: {column}",
            subset[column],
            ~actual_valid
        )

    validator.check_null(
        "Invalid outcomes have null future timestamp",
        subset["future_time"],
        ~actual_valid
    )

    validator.check_mask(
        "Invalid outcomes have INVALID direction",
        (
            ~actual_valid
        ) == (
            subset["forward_direction"].to_numpy()
            == "INVALID"
        )
    )

    # --------------------------------------------------------
    # RECONSTRUCT VALID OUTCOMES
    # --------------------------------------------------------

    positions = np.flatnonzero(
        actual_valid
    )

    expected_future_close = np.full(
        len(subset),
        np.nan
    )

    expected_future_high = np.full(
        len(subset),
        np.nan
    )

    expected_future_low = np.full(
        len(subset),
        np.nan
    )

    expected_window_high = np.full(
        len(subset),
        np.nan
    )

    expected_window_low = np.full(
        len(subset),
        np.nan
    )

    expected_future_time = np.full(
        len(subset),
        np.datetime64("NaT", "ns"),
        dtype="datetime64[ns]"
    )

    for position in positions:

        start = event_index[position]

        end = start + horizon

        future_indices = np.arange(
            start + 1,
            end + 1
        )

        window_high = market_high[
            future_indices
        ]

        window_low = market_low[
            future_indices
        ]

        expected_future_close[position] = (
            market_close[end]
        )

        expected_future_high[position] = (
            window_high[-1]
        )

        expected_future_low[position] = (
            window_low[-1]
        )

        expected_window_high[position] = (
            np.max(window_high)
        )

        expected_window_low[position] = (
            np.min(window_low)
        )

        expected_future_time[position] = (
            market_time[end]
        )

    validator.check_numeric(
        "Future close independently reconstructed",
        subset["future_close"],
        expected_future_close
    )

    validator.check_numeric(
        "Future candle high independently reconstructed",
        subset["future_candle_high"],
        expected_future_high
    )

    validator.check_numeric(
        "Future candle low independently reconstructed",
        subset["future_candle_low"],
        expected_future_low
    )

    validator.check_numeric(
        "Maximum future high independently reconstructed",
        subset["future_window_max_high"],
        expected_window_high
    )

    validator.check_numeric(
        "Minimum future low independently reconstructed",
        subset["future_window_min_low"],
        expected_window_low
    )

    # --------------------------------------------------------
    # FUTURE TIMESTAMP
    # --------------------------------------------------------

    actual_future_time = (
        subset["future_time"]
        .to_numpy(dtype="datetime64[ns]")
    )

    # NaT does not compare equal to NaT.
    # Invalid timestamps are independently checked
    # by the null validation above.
    # Therefore reconstruct timestamps only for
    # valid outcomes.

    validator.check_mask(
        "Future endpoint timestamps reconstructed",
        (
            actual_future_time[actual_valid]
            == expected_future_time[actual_valid]
        )
    )

    # --------------------------------------------------------
    # FORWARD RETURN
    # --------------------------------------------------------

    expected_return = (
        expected_future_close - event_close
    )

    expected_return[~actual_valid] = np.nan

    validator.check_numeric(
        "Forward return in price units",
        subset["forward_return_price"],
        expected_return
    )

    expected_return_atr = (
        expected_return / event_atr
    )

    validator.check_numeric(
        "ATR-normalized forward return",
        subset["forward_return_atr"],
        expected_return_atr
    )

    # --------------------------------------------------------
    # DIRECTION
    # --------------------------------------------------------

    expected_direction = np.full(
        len(subset),
        "INVALID",
        dtype=object
    )

    expected_direction[
        actual_valid & (expected_return > 0)
    ] = "UP"

    expected_direction[
        actual_valid & (expected_return < 0)
    ] = "DOWN"

    expected_direction[
        actual_valid & (expected_return == 0)
    ] = "FLAT"

    validator.check_mask(
        "Forward direction classification",
        subset["forward_direction"].to_numpy()
        == expected_direction
    )

    # --------------------------------------------------------
    # EXCURSIONS
    # --------------------------------------------------------

    # MFE and MAE represent excursion magnitudes.
    # They cannot be negative.

    expected_upward = np.maximum(
        0.0,
        expected_window_high - event_close
    )

    expected_downward = np.maximum(
        0.0,
        event_close - expected_window_low
    )

    expected_upward[~actual_valid] = np.nan

    expected_downward[~actual_valid] = np.nan

    expected_upward_atr = (
        expected_upward / event_atr
    )

    expected_downward_atr = (
        expected_downward / event_atr
    )

    validator.check_numeric(
        "Upward excursion price",
        subset["upward_excursion_price"],
        expected_upward
    )

    validator.check_numeric(
        "Downward excursion price",
        subset["downward_excursion_price"],
        expected_downward
    )

    validator.check_numeric(
        "Upward excursion ATR",
        subset["upward_excursion_atr"],
        expected_upward_atr
    )

    validator.check_numeric(
        "Downward excursion ATR",
        subset["downward_excursion_atr"],
        expected_downward_atr
    )

    # --------------------------------------------------------
    # LONG MFE / MAE
    # --------------------------------------------------------

    validator.check_numeric(
        "Long MFE price",
        subset["long_mfe_price"],
        expected_upward
    )

    validator.check_numeric(
        "Long MAE price",
        subset["long_mae_price"],
        expected_downward
    )

    validator.check_numeric(
        "Long MFE ATR",
        subset["long_mfe_atr"],
        expected_upward_atr
    )

    validator.check_numeric(
        "Long MAE ATR",
        subset["long_mae_atr"],
        expected_downward_atr
    )

    # --------------------------------------------------------
    # SHORT MFE / MAE
    # --------------------------------------------------------

    validator.check_numeric(
        "Short MFE price",
        subset["short_mfe_price"],
        expected_downward
    )

    validator.check_numeric(
        "Short MAE price",
        subset["short_mae_price"],
        expected_upward
    )

    validator.check_numeric(
        "Short MFE ATR",
        subset["short_mfe_atr"],
        expected_downward_atr
    )

    validator.check_numeric(
        "Short MAE ATR",
        subset["short_mae_atr"],
        expected_upward_atr
    )

    # --------------------------------------------------------
    # GEOMETRY / SIGN CONSISTENCY
    # --------------------------------------------------------

    valid_subset = subset.loc[
        actual_valid
    ]

    if not valid_subset.empty:

        validator.check_mask(
            "Long MFE equals short MAE",
            np.isclose(
                valid_subset["long_mfe_atr"],
                valid_subset["short_mae_atr"],
                rtol=FLOAT_RTOL,
                atol=FLOAT_ATOL
            )
        )

        validator.check_mask(
            "Long MAE equals short MFE",
            np.isclose(
                valid_subset["long_mae_atr"],
                valid_subset["short_mfe_atr"],
                rtol=FLOAT_RTOL,
                atol=FLOAT_ATOL
            )
        )

        validator.check_mask(
            "Future maximum high is not below future minimum low",
            (
                valid_subset["future_window_max_high"]
                >= valid_subset["future_window_min_low"]
            ).to_numpy()
        )

        validator.check_mask(
            "Upward excursion is non-negative",
            (
                valid_subset["upward_excursion_price"]
                >= -FLOAT_ATOL
            ).to_numpy()
        )

        validator.check_mask(
            "Downward excursion is non-negative",
            (
                valid_subset["downward_excursion_price"]
                >= -FLOAT_ATOL
            ).to_numpy()
        )


# ============================================================
# VALIDATE HORIZON NESTING
# ============================================================

def validate_horizon_nesting(
    validator,
    outcomes
):

    print("\nValidating horizon nesting...")

    keys = [
        "target_index",
        "region_id",
    ]

    validity = outcomes.pivot(
        index=keys,
        columns="horizon_candles",
        values="outcome_valid"
    )

    for short_h, long_h in [
        (3, 6),
        (6, 12),
        (12, 24),
    ]:

        # A longer valid window must imply
        # a shorter valid window.

        valid = (
            (~validity[long_h])
            | validity[short_h]
        )

        validator.check_mask(
            f"{long_h}-bar validity implies {short_h}-bar validity",
            valid.to_numpy()
        )

    # Invalid reasons must also be nested
    # when the longer window crosses a gap.

    reasons = outcomes.pivot(
        index=keys,
        columns="horizon_candles",
        values="outcome_invalid_reason"
    )

    for short_h, long_h in [
        (3, 6),
        (6, 12),
        (12, 24),
    ]:

        long_valid = (
            validity[long_h]
        )

        short_valid = (
            validity[short_h]
        )

        validator.check_mask(
            f"Validity monotonicity {short_h}->{long_h}",
            (
                (~long_valid)
                | short_valid
            ).to_numpy()
        )

    # Every event must have the same
    # original event identity at all horizons.

    validator.check_equal(
        "Horizon nesting event count",
        len(validity),
        outcomes[
            keys
        ].drop_duplicates().shape[0]
    )


# ============================================================
# VALIDATE ONE THRESHOLD
# ============================================================

def validate_threshold(
    threshold,
    market
):

    print("\n" + "=" * 76)

    print(
        f"VALIDATING THRESHOLD {threshold}"
    )

    print("=" * 76)

    validator = Validator(
        threshold
    )

    events = load_events(
        threshold
    )

    outcomes = load_outcomes(
        threshold
    )

    validate_event_preservation(
        validator,
        events,
        outcomes
    )

    # --------------------------------------------------------
    # EVENT-LEVEL ALIGNMENT
    # --------------------------------------------------------

    print("\nValidating event alignment...")

    event_lookup = events[
        [
            "target_index",
            "region_id",
            "interaction_time",
            "interaction_close",
            "interaction_atr14",
        ]
    ]

    merged = outcomes.merge(
        event_lookup,
        on=[
            "target_index",
            "region_id",
        ],
        how="left",
        suffixes=("", "_original"),
        validate="many_to_one",
        indicator=True
    )

    validator.check_equal(
        "All outcomes matched to original events",
        int((merged["_merge"] == "both").sum()),
        len(outcomes)
    )

    validator.check_mask(
        "Interaction timestamps preserved",
        (
            merged["interaction_time"]
            == merged["interaction_time_original"]
        ).to_numpy()
    )

    validator.check_numeric(
        "Interaction closes preserved",
        merged["interaction_close"],
        merged["interaction_close_original"]
    )

    validator.check_numeric(
        "Interaction ATR preserved",
        merged["interaction_atr14"],
        merged["interaction_atr14_original"]
    )

    # --------------------------------------------------------
    # MARKET TIMESTAMP ALIGNMENT
    # --------------------------------------------------------

    indices = outcomes[
        "target_index"
    ].to_numpy(dtype=np.int64)

    in_bounds = (
        (indices >= 0)
        & (indices < len(market))
    )

    expected_times = np.full(
        len(outcomes),
        np.datetime64("NaT", "ns"),
        dtype="datetime64[ns]"
    )

    positions = np.flatnonzero(
        in_bounds
    )

    expected_times[positions] = (
        market["time"]
        .to_numpy(dtype="datetime64[ns]")[indices[positions]]
    )

    actual_times = (
        outcomes["interaction_time"]
        .to_numpy(dtype="datetime64[ns]")
    )

    validator.check_mask(
        "Interaction timestamps align with market index",
        actual_times == expected_times
    )

    # --------------------------------------------------------
    # HORIZON CHECKS
    # --------------------------------------------------------

    for horizon in HORIZONS:

        subset = outcomes.loc[
            outcomes["horizon_candles"] == horizon
        ].reset_index(drop=True)

        validate_horizon(
            validator,
            subset,
            market,
            horizon
        )

    validate_horizon_nesting(
        validator,
        outcomes
    )

    # --------------------------------------------------------
    # FINAL THRESHOLD RESULT
    # --------------------------------------------------------

    checks = pd.DataFrame(
        validator.checks
    )

    failures = checks.loc[
        ~checks["passed"]
    ]

    passed = len(failures) == 0

    valid_counts = (
        outcomes.groupby("horizon_candles")
        ["outcome_valid"]
        .sum()
        .to_dict()
    )

    result = {

        "threshold": threshold,

        "event_observations": len(events),

        "outcome_observations": len(outcomes),

        "checks": len(checks),

        "passed_checks": int(
            checks["passed"].sum()
        ),

        "failed_checks": len(failures),

        "status": (
            "PASS" if passed else "FAIL"
        ),

        "valid_outcomes_by_horizon": {
            str(key): int(value)
            for key, value in valid_counts.items()
        },
    }

    if not failures.empty:

        print("\nFAILED CHECKS:")

        print(
            failures.to_string(index=False)
        )

    print("\nTHRESHOLD RESULT:")

    print(
        json.dumps(
            result,
            indent=4
        )
    )

    return checks, result


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 76)

    print(
        "ATLAS V21.2.4 - FORWARD OUTCOME INTEGRITY VALIDATION"
    )

    print("=" * 76)

    create_directories()

    market = load_market()

    all_checks = []

    threshold_results = []

    for threshold in THRESHOLDS:

        checks, result = validate_threshold(
            threshold,
            market
        )

        all_checks.append(checks)

        threshold_results.append(result)

    # --------------------------------------------------------
    # COMBINED AUDIT
    # --------------------------------------------------------

    combined_checks = pd.concat(
        all_checks,
        ignore_index=True
    )

    checks_path = (
        AUDIT_DIR
        / "v21_2_4_integrity_checks.csv"
    )

    combined_checks.to_csv(
        checks_path,
        index=False
    )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    total_checks = len(
        combined_checks
    )

    passed_checks = int(
        combined_checks["passed"].sum()
    )

    failed_checks = (
        total_checks - passed_checks
    )

    overall_pass = (
        failed_checks == 0
    )

    report = {

        "project": "ATLAS",

        "version": "V21.2.4",

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "market_observations": len(market),

        "thresholds": THRESHOLDS,

        "horizons": HORIZONS,

        "total_checks": total_checks,

        "passed_checks": passed_checks,

        "failed_checks": failed_checks,

        "status": (
            "PASS" if overall_pass else "FAIL"
        ),

        "threshold_results": threshold_results,

        "validation_scope": [

            "Event preservation",

            "Event-horizon uniqueness",

            "Horizon completeness",

            "Market index alignment",

            "Future endpoint alignment",

            "Future close reconstruction",

            "Future high reconstruction",

            "Future low reconstruction",

            "Forward return reconstruction",

            "ATR normalization",

            "Directional classification",

            "MFE and MAE reconstruction",

            "Invalid outcome null handling",

            "Invalid reason reconstruction",

            "Horizon validity nesting",
        ],
    }

    report_path = (
        MANIFEST_DIR
        / "v21_2_4_validation_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            default=str
        )

    # --------------------------------------------------------
    # FINAL OUTPUT
    # --------------------------------------------------------

    print("\n" + "=" * 76)

    print(
        "V21.2.4 VALIDATION SUMMARY"
    )

    print("=" * 76)

    print(
        f"Total checks: {total_checks:,}"
    )

    print(
        f"Passed: {passed_checks:,}"
    )

    print(
        f"Failed: {failed_checks:,}"
    )

    print(
        f"Status: {report['status']}"
    )

    print("\nThreshold results:")

    for result in threshold_results:

        print(
            f"  {result['threshold']}: "
            f"{result['status']} "
            f"({result['passed_checks']}/"
            f"{result['checks']})"
        )

    print("\nSaved integrity checks:")
    print(checks_path)

    print("\nSaved validation report:")
    print(report_path)

    print("=" * 76)


if __name__ == "__main__":

    main()
