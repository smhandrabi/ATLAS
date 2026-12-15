from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V21.2.3
# FORWARD OUTCOME CONSTRUCTION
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

OUTPUT_DIR = V21_2_DIR / "forward_outcomes"

AUDIT_DIR = V21_2_DIR / "audits"

MANIFEST_DIR = V21_2_DIR / "manifests"


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

MARKET = "XAUUSD"

TIMEFRAME_MINUTES = 5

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


# ------------------------------------------------------------
# REQUIRED INPUT COLUMNS
# ------------------------------------------------------------

MARKET_COLUMNS = [
    "time",
    "open",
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
    "interaction_open",
    "interaction_high",
    "interaction_low",
    "interaction_close",
    "interaction_atr14",
    "region_id",
    "interaction_class",
]


# ============================================================
# DIRECTORY SETUP
# ============================================================

def create_directories():

    for directory in [
        OUTPUT_DIR,
        AUDIT_DIR,
        MANIFEST_DIR,
    ]:

        directory.mkdir(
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
# LOAD MARKET DATA
# ============================================================

def load_market_data():

    path = (
        FEATURE_DIR
        / "XAUUSD_M5_candlestick_features.csv"
    )

    print("\nLoading M5 market features...")

    if not path.exists():

        raise FileNotFoundError(path)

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

    # Positional index corresponds to original M5 row index.

    df["index"] = np.arange(
        len(df),
        dtype=np.int64
    )

    if df["time"].duplicated().any():

        raise ValueError(
            "Duplicate market timestamps."
        )

    if not df["time"].is_monotonic_increasing:

        raise ValueError(
            "Market data is not chronological."
        )

    print(
        f"Market observations: {len(df):,}"
    )

    print(
        f"First timestamp: {df['time'].iloc[0]}"
    )

    print(
        f"Last timestamp: {df['time'].iloc[-1]}"
    )

    return df


# ============================================================
# VALIDATE MARKET DATA
# ============================================================

def validate_market_data(df):

    invalid_ohlc = (
        (df["high"] < df["low"])
        | (df["high"] < df["open"])
        | (df["high"] < df["close"])
        | (df["low"] > df["open"])
        | (df["low"] > df["close"])
    )

    if invalid_ohlc.any():

        raise ValueError(
            f"Invalid OHLC rows: {invalid_ohlc.sum()}"
        )

    invalid_atr = (
        df["atr14_wilder"].notna()
        & (df["atr14_wilder"] <= 0)
    )

    if invalid_atr.any():

        raise ValueError(
            "Non-positive ATR values detected."
        )


# ============================================================
# LOAD INTERACTION EVENTS
# ============================================================

def load_interaction_events(threshold):

    path = (
        EVENT_DIR
        / f"v21_2_1_interaction_events_{threshold}.csv"
    )

    print(
        f"\nLoading interaction events: {threshold}"
    )

    if not path.exists():

        raise FileNotFoundError(path)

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

    if df["interaction_time"].isna().any():

        raise ValueError(
            "Invalid interaction timestamps."
        )

    df["target_index"] = pd.to_numeric(
        df["target_index"],
        errors="raise"
    ).astype(np.int64)

    if df.duplicated(
        ["target_index", "region_id"]
    ).any():

        raise ValueError(
            "Duplicate interaction observations detected."
        )

    return df


# ============================================================
# ALIGN EVENTS WITH MARKET DATA
# ============================================================

def align_events_with_market(events, market):

    market_lookup = market[
        [
            "index",
            "time",
            "close",
            "atr14_wilder",
        ]
    ].rename(
        columns={
            "index": "market_index",
            "time": "market_interaction_time",
            "close": "market_interaction_close",
            "atr14_wilder": "market_interaction_atr",
        }
    )

    aligned = events.merge(
        market_lookup,
        left_on="target_index",
        right_on="market_index",
        how="left",
        validate="many_to_one",
        indicator=True
    )

    unmatched = aligned["_merge"] != "both"

    if unmatched.any():

        raise ValueError(
            f"Unmatched event observations: {unmatched.sum()}"
        )

    aligned = aligned.drop(
        columns=["_merge"]
    )

    timestamp_match = (
        aligned["interaction_time"]
        == aligned["market_interaction_time"]
    )

    if not timestamp_match.all():

        raise ValueError(
            "Event timestamps do not match market data."
        )

    close_match = np.isclose(
        aligned["interaction_close"],
        aligned["market_interaction_close"],
        rtol=1e-10,
        atol=1e-10
    )

    if not close_match.all():

        raise ValueError(
            "Interaction closes do not match market data."
        )

    atr_match = np.isclose(
        aligned["interaction_atr14"],
        aligned["market_interaction_atr"],
        rtol=1e-8,
        atol=1e-8,
        equal_nan=True
    )

    if not atr_match.all():

        raise ValueError(
            "Interaction ATR does not match market features."
        )

    aligned = aligned.drop(
        columns=[
            "market_index",
            "market_interaction_time",
            "market_interaction_close",
            "market_interaction_atr",
        ]
    )

    return aligned


# ============================================================
# CONSTRUCT FORWARD OUTCOMES
# ============================================================

def construct_forward_outcomes(
    events,
    market,
    horizon
):

    print(
        f"  Calculating horizon: {horizon} candles"
    )

    n_market = len(market)

    event_index = (
        events["target_index"]
        .to_numpy(dtype=np.int64)
    )

    start_close = (
        events["interaction_close"]
        .to_numpy(dtype=float)
    )

    start_atr = (
        events["interaction_atr14"]
        .to_numpy(dtype=float)
    )

    future_end_index = (
        event_index + horizon
    )

    # --------------------------------------------------------
    # INDEX BOUNDS
    # --------------------------------------------------------

    in_bounds = (
        (event_index >= 0)
        & (future_end_index < n_market)
    )

    # --------------------------------------------------------
    # PREPARE ARRAYS
    # --------------------------------------------------------

    future_close = np.full(
        len(events),
        np.nan
    )

    future_high = np.full(
        len(events),
        np.nan
    )

    future_low = np.full(
        len(events),
        np.nan
    )

    future_time = np.full(
        len(events),
        np.datetime64("NaT", "ns"),
        dtype="datetime64[ns]"
    )

    max_future_high = np.full(
        len(events),
        np.nan
    )

    min_future_low = np.full(
        len(events),
        np.nan
    )

    outcome_valid = np.zeros(
        len(events),
        dtype=bool
    )

    invalid_reason = np.full(
        len(events),
        "OUT_OF_BOUNDS",
        dtype=object
    )

    # --------------------------------------------------------
    # MARKET ARRAYS
    # --------------------------------------------------------

    market_high = market["high"].to_numpy(
        dtype=float
    )

    market_low = market["low"].to_numpy(
        dtype=float
    )

    market_close = market["close"].to_numpy(
        dtype=float
    )

    market_time = market["time"].to_numpy(
        dtype="datetime64[ns]"
    )

    market_segment = market["segment_id"].to_numpy()

    market_contiguous = market["is_contiguous"].to_numpy(
        dtype=bool
    )

    # --------------------------------------------------------
    # PROCESS EACH OBSERVATION
    # --------------------------------------------------------

    for row in range(len(events)):

        if not in_bounds[row]:

            continue

        start = event_index[row]

        end = future_end_index[row]

        future_indices = np.arange(
            start + 1,
            end + 1
        )

        # All future candles must belong to
        # the same uninterrupted market segment.

        same_segment = np.all(
            market_segment[future_indices]
            == market_segment[start]
        )

        if not same_segment:

            invalid_reason[row] = (
                "CROSSES_MARKET_SEGMENT"
            )

            continue

        # Every future candle must be contiguous
        # with its preceding candle.

        contiguous = np.all(
            market_contiguous[future_indices]
        )

        if not contiguous:

            invalid_reason[row] = (
                "NON_CONTIGUOUS_FUTURE_WINDOW"
            )

            continue

        # Verify exact five-minute intervals.

        expected_times = (
            market_time[start]
            + np.arange(
                1,
                horizon + 1
            ) * np.timedelta64(
                TIMEFRAME_MINUTES,
                "m"
            )
        )

        actual_times = market_time[
            future_indices
        ]

        if not np.array_equal(
            actual_times,
            expected_times
        ):

            invalid_reason[row] = (
                "INVALID_FUTURE_TIMESTAMPS"
            )

            continue

        # ATR must be positive and finite.

        if (
            not np.isfinite(start_atr[row])
            or start_atr[row] <= 0
        ):

            invalid_reason[row] = (
                "INVALID_INTERACTION_ATR"
            )

            continue

        # ----------------------------------------------------
        # VALID FUTURE WINDOW
        # ----------------------------------------------------

        window_high = market_high[
            future_indices
        ]

        window_low = market_low[
            future_indices
        ]

        end_index = end

        future_close[row] = market_close[
            end_index
        ]

        future_high[row] = window_high[-1]

        future_low[row] = window_low[-1]

        max_future_high[row] = np.max(
            window_high
        )

        min_future_low[row] = np.min(
            window_low
        )

        future_time[row] = market_time[
            end_index
        ]

        outcome_valid[row] = True

        invalid_reason[row] = "VALID"

    # --------------------------------------------------------
    # BUILD OUTPUT
    # --------------------------------------------------------

    result = events.copy()

    result["horizon_candles"] = horizon

    result["horizon_minutes"] = (
        horizon * TIMEFRAME_MINUTES
    )

    result["future_end_index"] = (
        future_end_index
    )

    result["future_time"] = pd.to_datetime(
        future_time,
        utc=True
    )

    result["future_close"] = future_close

    result["future_candle_high"] = future_high

    result["future_candle_low"] = future_low

    result["future_window_max_high"] = (
        max_future_high
    )

    result["future_window_min_low"] = (
        min_future_low
    )

    result["outcome_valid"] = outcome_valid

    result["outcome_invalid_reason"] = (
        invalid_reason
    )

    # --------------------------------------------------------
    # FORWARD RETURN
    # --------------------------------------------------------

    result["forward_return_price"] = (
        result["future_close"]
        - result["interaction_close"]
    )

    result["forward_return_atr"] = (
        result["forward_return_price"]
        / result["interaction_atr14"]
    )

    result["forward_direction"] = np.select(
        [
            result["forward_return_price"] > 0,
            result["forward_return_price"] < 0,
        ],
        [
            "UP",
            "DOWN",
        ],
        default="FLAT"
    )

    # --------------------------------------------------------
    # EXCURSIONS
    # --------------------------------------------------------

    # Excursions represent maximum favourable/adverse
    # movement from the interaction candle close.
    #
    # They are magnitudes, not signed price differences.
    # Therefore, their minimum possible value is zero.

    result["upward_excursion_price"] = np.maximum(
        0.0,
        (
            result["future_window_max_high"]
            - result["interaction_close"]
        )
    )

    result["downward_excursion_price"] = np.maximum(
        0.0,
        (
            result["interaction_close"]
            - result["future_window_min_low"]
        )
    )

    result["upward_excursion_atr"] = (
        result["upward_excursion_price"]
        / result["interaction_atr14"]
    )

    result["downward_excursion_atr"] = (
        result["downward_excursion_price"]
        / result["interaction_atr14"]
    )

    # --------------------------------------------------------
    # LONG-SIDE MFE AND MAE
    # --------------------------------------------------------

    result["long_mfe_price"] = (
        result["upward_excursion_price"]
    )

    result["long_mae_price"] = (
        result["downward_excursion_price"]
    )

    result["long_mfe_atr"] = (
        result["upward_excursion_atr"]
    )

    result["long_mae_atr"] = (
        result["downward_excursion_atr"]
    )

    # --------------------------------------------------------
    # SHORT-SIDE MFE AND MAE
    # --------------------------------------------------------

    result["short_mfe_price"] = (
        result["downward_excursion_price"]
    )

    result["short_mae_price"] = (
        result["upward_excursion_price"]
    )

    result["short_mfe_atr"] = (
        result["downward_excursion_atr"]
    )

    result["short_mae_atr"] = (
        result["upward_excursion_atr"]
    )

    # --------------------------------------------------------
    # INVALID OUTCOMES MUST REMAIN NULL
    # --------------------------------------------------------

    outcome_columns = [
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

    result.loc[
        ~result["outcome_valid"],
        outcome_columns
    ] = np.nan

    result.loc[
        ~result["outcome_valid"],
        "forward_direction"
    ] = "INVALID"

    return result


# ============================================================
# OUTCOME SUMMARY
# ============================================================

def build_outcome_summary(
    outcomes,
    threshold
):

    rows = []

    for horizon in HORIZONS:

        subset = outcomes.loc[
            outcomes["horizon_candles"] == horizon
        ]

        valid = subset.loc[
            subset["outcome_valid"]
        ]

        if valid.empty:

            rows.append({
                "threshold": threshold,
                "horizon_candles": horizon,
                "horizon_minutes": horizon * TIMEFRAME_MINUTES,
                "observations": len(subset),
                "valid_observations": 0,
                "invalid_observations": len(subset),
            })

            continue

        rows.append({

            "threshold": threshold,

            "horizon_candles": horizon,

            "horizon_minutes": (
                horizon * TIMEFRAME_MINUTES
            ),

            "observations": len(subset),

            "valid_observations": len(valid),

            "invalid_observations": (
                len(subset) - len(valid)
            ),

            "valid_rate": (
                len(valid) / len(subset)
            ),

            "mean_forward_return_price": (
                valid["forward_return_price"].mean()
            ),

            "median_forward_return_price": (
                valid["forward_return_price"].median()
            ),

            "mean_forward_return_atr": (
                valid["forward_return_atr"].mean()
            ),

            "median_forward_return_atr": (
                valid["forward_return_atr"].median()
            ),

            "positive_return_rate": (
                (valid["forward_return_price"] > 0).mean()
            ),

            "negative_return_rate": (
                (valid["forward_return_price"] < 0).mean()
            ),

            "mean_upward_excursion_atr": (
                valid["upward_excursion_atr"].mean()
            ),

            "mean_downward_excursion_atr": (
                valid["downward_excursion_atr"].mean()
            ),

            "mean_long_mfe_atr": (
                valid["long_mfe_atr"].mean()
            ),

            "mean_long_mae_atr": (
                valid["long_mae_atr"].mean()
            ),

            "mean_short_mfe_atr": (
                valid["short_mfe_atr"].mean()
            ),

            "mean_short_mae_atr": (
                valid["short_mae_atr"].mean()
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# INVALID OUTCOME AUDIT
# ============================================================

def build_invalid_audit(
    outcomes,
    threshold
):

    rows = []

    for horizon in HORIZONS:

        subset = outcomes.loc[
            outcomes["horizon_candles"] == horizon
        ]

        counts = (
            subset["outcome_invalid_reason"]
            .value_counts()
        )

        for reason, count in counts.items():

            rows.append({

                "threshold": threshold,

                "horizon_candles": horizon,

                "invalid_reason": reason,

                "count": int(count),

                "rate": (
                    count / len(subset)
                    if len(subset) > 0
                    else np.nan
                ),
            })

    return pd.DataFrame(rows)


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_threshold_outputs(
    outcomes,
    summary,
    invalid_audit,
    threshold
):

    output_path = (
        OUTPUT_DIR
        / f"v21_2_3_forward_outcomes_{threshold}.csv"
    )

    outcomes.to_csv(
        output_path,
        index=False
    )

    print(
        f"\nSaved outcomes: {output_path}"
    )

    return output_path


# ============================================================
# MANIFEST
# ============================================================

def save_manifest(
    market,
    results
):

    manifest = {

        "project": "ATLAS",

        "version": "V21.2.3",

        "description": (
            "Forward market outcome construction for "
            "V21.2.1 region interaction observations."
        ),

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "market": MARKET,

        "timeframe": "M5",

        "timeframe_minutes": TIMEFRAME_MINUTES,

        "market_observations": len(market),

        "first_market_time": str(
            market["time"].iloc[0]
        ),

        "last_market_time": str(
            market["time"].iloc[-1]
        ),

        "horizons_candles": HORIZONS,

        "horizons_minutes": [
            h * TIMEFRAME_MINUTES
            for h in HORIZONS
        ],

        "thresholds": THRESHOLDS,

        "temporal_convention": {

            "interaction_candle": "t",

            "outcome_window": "t+1 through t+h",

            "forward_return_start": (
                "Close of interaction candle t"
            ),

            "forward_return_end": (
                "Close of candle t+h"
            ),

            "atr_normalization": (
                "ATR14 Wilder of completed interaction candle t"
            ),

            "future_market_gap_policy": (
                "Exclude windows crossing a market-data gap "
                "or segment boundary."
            ),

            "invalid_observations_retained": True,

            "future_data_used_in_event_definition": False,
        },

        "outcome_definitions": {

            "forward_return_price": (
                "Future close minus interaction close."
            ),

            "forward_return_atr": (
                "Forward return divided by interaction ATR."
            ),

            "upward_excursion": (
                "Maximum of zero and (maximum future high "
                "minus interaction close)."
            ),

            "downward_excursion": (
                "Maximum of zero and (interaction close "
                "minus minimum future low)."
            ),

            "long_mfe": (
                "Non-negative upward excursion."
            ),

            "long_mae": (
                "Non-negative downward excursion."
            ),

            "short_mfe": (
                "Non-negative downward excursion."
            ),

            "short_mae": (
                "Non-negative upward excursion."
            ),
        },

        "results": results,

        "limitations": [

            (
                "OHLC data cannot identify the exact intrabar "
                "sequence of maximum favourable and adverse excursions."
            ),

            (
                "MFE and MAE are price-path measurements, "
                "not realized trade outcomes."
            ),

            (
                "No spread, slippage, commission, or execution "
                "costs are deducted."
            ),

            (
                "Observations from multiple regions on the same "
                "candle may overlap and are not independent."
            ),

            (
                "Forward outcome windows may overlap across "
                "different interaction observations."
            ),

            (
                "Existing validation-period data has already "
                "been used in earlier research."
            ),
        ],
    }

    path = (
        MANIFEST_DIR
        / "v21_2_3_manifest.json"
    )

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
            default=str
        )

    print(
        f"\nManifest saved: {path}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 76)

    print(
        "ATLAS V21.2.3 - FORWARD OUTCOME CONSTRUCTION"
    )

    print("=" * 76)

    create_directories()

    market = load_market_data()

    validate_market_data(market)

    all_summaries = []

    all_invalid_audits = []

    results = {}

    for threshold in THRESHOLDS:

        print("\n" + "=" * 76)

        print(
            f"PROCESSING THRESHOLD {threshold}"
        )

        print("=" * 76)

        events = load_interaction_events(
            threshold
        )

        events = align_events_with_market(
            events,
            market
        )

        print(
            f"Interaction observations: {len(events):,}"
        )

        horizon_results = []

        for horizon in HORIZONS:

            outcomes = construct_forward_outcomes(
                events,
                market,
                horizon
            )

            horizon_results.append(
                outcomes
            )

        combined = pd.concat(
            horizon_results,
            ignore_index=True
        )

        # ----------------------------------------------------
        # SUMMARY
        # ----------------------------------------------------

        summary = build_outcome_summary(
            combined,
            threshold
        )

        invalid_audit = build_invalid_audit(
            combined,
            threshold
        )

        all_summaries.append(summary)

        all_invalid_audits.append(
            invalid_audit
        )

        # ----------------------------------------------------
        # SAVE
        # ----------------------------------------------------

        output_path = save_threshold_outputs(
            combined,
            summary,
            invalid_audit,
            threshold
        )

        results[threshold] = {

            "input_observations": len(events),

            "output_observations": len(combined),

            "horizons": HORIZONS,

            "valid_outcomes": int(
                combined["outcome_valid"].sum()
            ),

            "invalid_outcomes": int(
                (~combined["outcome_valid"]).sum()
            ),

            "output_file": str(output_path),

            "summary": summary.to_dict(
                orient="records"
            ),
        }

        print("\nOUTCOME SUMMARY")

        print(
            summary.to_string(index=False)
        )

        print("\nINVALID OUTCOME REASONS")

        print(
            invalid_audit.to_string(index=False)
        )

    # --------------------------------------------------------
    # COMBINED AUDITS
    # --------------------------------------------------------

    combined_summary = pd.concat(
        all_summaries,
        ignore_index=True
    )

    combined_invalid_audit = pd.concat(
        all_invalid_audits,
        ignore_index=True
    )

    summary_path = (
        AUDIT_DIR
        / "v21_2_3_outcome_summary.csv"
    )

    invalid_path = (
        AUDIT_DIR
        / "v21_2_3_invalid_outcome_audit.csv"
    )

    combined_summary.to_csv(
        summary_path,
        index=False
    )

    combined_invalid_audit.to_csv(
        invalid_path,
        index=False
    )

    print("\nSaved combined summary:")
    print(summary_path)

    print("\nSaved invalid outcome audit:")
    print(invalid_path)

    # ----------------------------------------------------
    # MANIFEST
    # ----------------------------------------------------

    save_manifest(
        market,
        results
    )

    # ----------------------------------------------------
    # FINAL SUMMARY
    # ----------------------------------------------------

    print("\n" + "=" * 76)

    print(
        "V21.2.3 COMPLETED"
    )

    print("=" * 76)

    print("\nOUTPUT DIRECTORY:")
    print(OUTPUT_DIR)

    print("\nAUDIT DIRECTORY:")
    print(AUDIT_DIR)

    print("\nMANIFEST DIRECTORY:")
    print(MANIFEST_DIR)

    print("=" * 76)


if __name__ == "__main__":

    main()