from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V21.2.1
# CORRECTED REGION INTERACTION EVENT CONSTRUCTION
# ============================================================

BASE_DIR = Path("data/processed")

REGION_DIR = (
    BASE_DIR
    / "v19"
    / "v20_11"
    / "regions"
)

FEATURE_DIR = (
    BASE_DIR
    / "v21"
    / "v21_1"
    / "features"
)

OUTPUT_DIR = (
    BASE_DIR
    / "v21"
    / "v21_2"
)

EVENT_DIR = OUTPUT_DIR / "interaction_events"
AUDIT_DIR = OUTPUT_DIR / "audits"
MANIFEST_DIR = OUTPUT_DIR / "manifests"

TIMEFRAME_MINUTES = 5

THRESHOLDS = {
    "015": 0.15,
    "025": 0.25,
    "035": 0.35,
}

APPROACH_DISTANCES_ATR = {
    "025": 0.25,
    "050": 0.50,
    "100": 1.00,
}

OHLC_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
]

REGION_COLUMNS = [
    "index",
    "time",
    "region_id",
    "proximity_threshold_atr",
    "zone_count",
    "zone_ids",
    "composition",
    "support_count",
    "resistance_count",
    "lower",
    "upper",
    "middle",
    "width",
    "width_atr",
    "atr",
    "total_touches",
    "average_touches",
    "centre_distance_max_atr",
    "interval_overlap_count",
]

FEATURE_COLUMNS = [
    "time",
    "open",
    "high",
    "low",
    "close",
    "tick_volume",
    "spread",
    "segment_id",
    "is_contiguous",
    "gap_before_candle",
    "atr14_wilder",
    "atr14_previous",
    "range_atr",
    "body_atr",
    "candle_direction",
    "body_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "closing_position",
    "relative_tick_volume",
    "spread_anomaly",
]


# ============================================================
# DIRECTORY SETUP
# ============================================================

def create_directories():

    for directory in [
        EVENT_DIR,
        AUDIT_DIR,
        MANIFEST_DIR,
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )


# ============================================================
# LOAD M5 CANDLE FEATURES
# ============================================================

def load_market_features():

    path = (
        FEATURE_DIR
        / "XAUUSD_M5_candlestick_features.csv"
    )

    print("\nLoading M5 candlestick features...")

    if not path.exists():

        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    missing = [
        column
        for column in FEATURE_COLUMNS
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing feature columns: {missing}"
        )

    df["time"] = pd.to_datetime(
        df["time"],
        utc=True,
        errors="coerce"
    )

    if df["time"].isna().any():

        raise ValueError(
            "Invalid timestamps in M5 features."
        )

    df = df.reset_index(drop=True)

    # The feature file preserves original raw-data row order.
    # Its positional index is the original market-data index.

    df["index"] = np.arange(
        len(df),
        dtype=np.int64
    )

    if df["time"].duplicated().any():

        raise ValueError(
            "Duplicate M5 timestamps detected."
        )

    if not df["time"].is_monotonic_increasing:

        raise ValueError(
            "M5 timestamps are not chronological."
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

def validate_market_features(df):

    errors = []

    invalid_ohlc = (
        (df["high"] < df["low"])
        | (df["high"] < df["open"])
        | (df["high"] < df["close"])
        | (df["low"] > df["open"])
        | (df["low"] > df["close"])
    )

    if invalid_ohlc.any():

        errors.append(
            f"Invalid OHLC rows: {invalid_ohlc.sum()}"
        )

    missing_ohlc = df[OHLC_COLUMNS].isna().any(axis=1)

    if missing_ohlc.any():

        errors.append(
            f"Missing OHLC rows: {missing_ohlc.sum()}"
        )

    if errors:

        raise ValueError(
            "\n".join(errors)
        )


# ============================================================
# PREPARE TEMPORAL MARKET DATA
# ============================================================

def prepare_temporal_market_data(df):

    previous = df[
        [
            "index",
            "time",
            "close",
            "atr14_wilder",
            "is_contiguous",
            "segment_id",
        ]
    ].copy()

    previous = previous.rename(
        columns={
            "index": "previous_index",
            "time": "previous_time",
            "close": "previous_close",
            "atr14_wilder": "previous_atr14",
            "is_contiguous": "previous_is_contiguous",
            "segment_id": "previous_segment_id",
        }
    )

    previous["target_index"] = (
        previous["previous_index"] + 1
    )

    current_columns = [
        "index",
        "time",
        "open",
        "high",
        "low",
        "close",
        "tick_volume",
        "spread",
        "segment_id",
        "is_contiguous",
        "gap_before_candle",
        "atr14_wilder",
        "atr14_previous",
        "range_atr",
        "body_atr",
        "candle_direction",
        "body_ratio",
        "upper_wick_ratio",
        "lower_wick_ratio",
        "closing_position",
        "relative_tick_volume",
        "spread_anomaly",
    ]

    current = df[current_columns].copy()

    current = current.rename(
        columns={
            "index": "target_index",
            "time": "interaction_time",
            "open": "interaction_open",
            "high": "interaction_high",
            "low": "interaction_low",
            "close": "interaction_close",
            "tick_volume": "interaction_tick_volume",
            "spread": "interaction_spread",
            "segment_id": "interaction_segment_id",
            "is_contiguous": "interaction_is_contiguous",
            "gap_before_candle": "interaction_gap_before",
            "atr14_wilder": "interaction_atr14",
            "atr14_previous": "interaction_atr14_previous",
            "range_atr": "interaction_range_atr",
            "body_atr": "interaction_body_atr",
            "candle_direction": "interaction_candle_direction",
            "body_ratio": "interaction_body_ratio",
            "upper_wick_ratio": "interaction_upper_wick_ratio",
            "lower_wick_ratio": "interaction_lower_wick_ratio",
            "closing_position": "interaction_closing_position",
            "relative_tick_volume": "interaction_relative_tick_volume",
            "spread_anomaly": "interaction_spread_anomaly",
        }
    )

    return previous, current


# ============================================================
# LOAD REGION SNAPSHOTS
# ============================================================

def load_region_snapshots(threshold_key, threshold):

    path = (
        REGION_DIR
        / f"validation_regions_{threshold_key}.csv"
    )

    print(
        f"\nLoading region snapshots: {threshold_key}"
    )

    if not path.exists():

        raise FileNotFoundError(path)

    regions = pd.read_csv(
        path,
        dtype={
            "region_id": str,
            "zone_ids": str,
        }
    )

    missing = [
        column
        for column in REGION_COLUMNS
        if column not in regions.columns
    ]

    if missing:

        raise ValueError(
            f"Region file missing columns: {missing}"
        )

    regions["time"] = pd.to_datetime(
        regions["time"],
        utc=True,
        errors="coerce"
    )

    if regions["time"].isna().any():

        raise ValueError(
            "Invalid timestamps in region file."
        )

    regions["index"] = pd.to_numeric(
        regions["index"],
        errors="raise"
    ).astype(np.int64)

    for column in [
        "lower",
        "upper",
        "middle",
        "width",
        "width_atr",
        "atr",
    ]:

        regions[column] = pd.to_numeric(
            regions[column],
            errors="coerce"
        )

    if not np.allclose(
        regions["proximity_threshold_atr"],
        threshold,
        rtol=0,
        atol=1e-10
    ):

        raise ValueError(
            f"Unexpected threshold values in {path}"
        )

    if regions.duplicated(
        ["index", "region_id"]
    ).any():

        raise ValueError(
            "Duplicate region snapshots detected."
        )

    invalid_geometry = (
        regions["lower"].isna()
        | regions["upper"].isna()
        | regions["atr"].isna()
        | (regions["lower"] > regions["upper"])
        | (regions["atr"] <= 0)
    )

    if invalid_geometry.any():

        raise ValueError(
            "Invalid region geometry detected."
        )

    regions = regions.sort_values(
        ["index", "region_id"]
    ).reset_index(drop=True)

    print(
        f"Region observations: {len(regions):,}"
    )

    print(
        f"Unique region timestamps: "
        f"{regions['index'].nunique():,}"
    )

    print(
        f"Zero-width regions: "
        f"{(regions['upper'] == regions['lower']).sum():,}"
    )

    return regions


# ============================================================
# TEMPORAL ALIGNMENT
# ============================================================

def align_regions_with_interaction_candles(
    regions,
    previous,
    current
):

    # Attach the candle immediately preceding
    # the interaction candle.

    aligned = regions.merge(
        previous,
        left_on="index",
        right_on="previous_index",
        how="inner",
        validate="many_to_one"
    )

    # Attach the interaction candle.

    aligned = aligned.merge(
        current,
        on="target_index",
        how="inner",
        validate="many_to_one"
    )

    if aligned.empty:

        raise ValueError(
            "No region-interaction observations after alignment."
        )

    # Region timestamp must equal previous-candle timestamp.

    timestamp_match = (
        aligned["time"].to_numpy()
        ==
        aligned["previous_time"].to_numpy()
    )

    if not timestamp_match.all():

        raise ValueError(
            "Region and previous-candle timestamps do not match."
        )

    # Verify exact five-minute continuity.

    elapsed = (
        aligned["interaction_time"]
        - aligned["previous_time"]
    )

    expected = pd.Timedelta(
        minutes=TIMEFRAME_MINUTES
    )

    exact_interval = elapsed.eq(expected)

    contiguous_flag = (
        aligned["interaction_is_contiguous"]
        .fillna(False)
        .astype(bool)
    )

    # Verify both candles belong to the same segment.
    # previous_segment_id is supplied by the previous
    # candle; interaction_segment_id belongs to candle t.

    same_segment = (
        aligned["interaction_segment_id"]
        == aligned["previous_segment_id"]
    )

    valid_continuity = (
        exact_interval
        & contiguous_flag
        & same_segment
    )

    excluded = int(
        (~valid_continuity).sum()
    )

    aligned = aligned.loc[
        valid_continuity
    ].copy()

    if aligned.empty:

        raise ValueError(
            "No temporally contiguous interaction observations."
        )

    aligned["bars_after_snapshot"] = 1

    # Signed distances normalized by the ATR belonging
    # to the previous region snapshot.

    aligned["previous_close_distance_lower_atr"] = (
        (
            aligned["previous_close"]
            - aligned["lower"]
        )
        / aligned["atr"]
    )

    aligned["previous_close_distance_upper_atr"] = (
        (
            aligned["previous_close"]
            - aligned["upper"]
        )
        / aligned["atr"]
    )

    aligned["previous_close_distance_to_region_atr"] = np.where(
        aligned["previous_close"] < aligned["lower"],
        (
            aligned["lower"]
            - aligned["previous_close"]
        ) / aligned["atr"],
        np.where(
            aligned["previous_close"] > aligned["upper"],
            (
                aligned["previous_close"]
                - aligned["upper"]
            ) / aligned["atr"],
            0.0
        )
    )

    print(
        f"Aligned region-candle pairs: {len(aligned):,}"
    )

    print(
        f"Excluded non-contiguous pairs: {excluded:,}"
    )

    return aligned, excluded


# ============================================================
# BUILD INTERACTION EVENTS
# ============================================================

def calculate_interaction_events(df):

    lower = df["lower"].to_numpy(dtype=float)
    upper = df["upper"].to_numpy(dtype=float)

    previous_close = (
        df["previous_close"].to_numpy(dtype=float)
    )

    high = (
        df["interaction_high"].to_numpy(dtype=float)
    )

    low = (
        df["interaction_low"].to_numpy(dtype=float)
    )

    close = (
        df["interaction_close"].to_numpy(dtype=float)
    )

    atr = df["atr"].to_numpy(dtype=float)

    width = upper - lower

    # --------------------------------------------------------
    # 1. PREVIOUS PRICE POSITION
    # --------------------------------------------------------

    previous_below = previous_close < lower
    previous_above = previous_close > upper

    previous_inside = (
        (previous_close >= lower)
        & (previous_close <= upper)
    )

    # --------------------------------------------------------
    # 2. CANDLE-RANGE RELATIONSHIP
    # --------------------------------------------------------

    range_overlap = (
        (high >= lower)
        & (low <= upper)
    )

    # --------------------------------------------------------
    # 3. DISTANCE FROM REGION
    # --------------------------------------------------------

    distance_below_atr = np.where(
        previous_below,
        (lower - previous_close) / atr,
        np.nan
    )

    distance_above_atr = np.where(
        previous_above,
        (previous_close - upper) / atr,
        np.nan
    )

    # --------------------------------------------------------
    # 4. MEANINGFUL APPROACH EVENTS
    # --------------------------------------------------------

    moving_closer_from_below = (
        previous_below
        & (high > previous_close)
        & (high < lower)
    )

    moving_closer_from_above = (
        previous_above
        & (low < previous_close)
        & (low > upper)
    )

    approach_events = {}

    for distance_key, max_distance in (
        APPROACH_DISTANCES_ATR.items()
    ):

        approach_events[
            f"approach_{distance_key}_from_below"
        ] = (
            moving_closer_from_below
            & (distance_below_atr <= max_distance)
        )

        approach_events[
            f"approach_{distance_key}_from_above"
        ] = (
            moving_closer_from_above
            & (distance_above_atr <= max_distance)
        )

    # --------------------------------------------------------
    # 5. TOUCH AND ENTRY EVENTS
    # --------------------------------------------------------

    touch = range_overlap

    entry_from_below = (
        previous_below
        & range_overlap
    )

    entry_from_above = (
        previous_above
        & range_overlap
    )

    started_inside_touch = (
        previous_inside
        & range_overlap
    )

    # --------------------------------------------------------
    # 6. CLOSING POSITION
    # --------------------------------------------------------

    close_above_region = close > upper
    close_below_region = close < lower

    close_inside_region = (
        (close >= lower)
        & (close <= upper)
    )

    # --------------------------------------------------------
    # 7. REJECTION PROXIES
    # --------------------------------------------------------

    rejection_from_below = (
        entry_from_below
        & close_below_region
    )

    rejection_from_above = (
        entry_from_above
        & close_above_region
    )

    # --------------------------------------------------------
    # 8. FAR-BOUNDARY REACH
    # --------------------------------------------------------

    reaches_far_boundary_from_below = (
        entry_from_below
        & (high >= upper)
    )

    reaches_far_boundary_from_above = (
        entry_from_above
        & (low <= lower)
    )

    # --------------------------------------------------------
    # 9. ENTIRE REGION SPANNED BY CANDLE RANGE
    # --------------------------------------------------------

    spans_entire_region_from_below = (
        entry_from_below
        & (high >= upper)
        & (low <= lower)
    )

    spans_entire_region_from_above = (
        entry_from_above
        & (low <= lower)
        & (high >= upper)
    )

    # --------------------------------------------------------
    # 10. CLOSE-THROUGH EVENTS
    # --------------------------------------------------------

    close_through_from_below = (
        entry_from_below
        & close_above_region
    )

    close_through_from_above = (
        entry_from_above
        & close_below_region
    )

    # --------------------------------------------------------
    # 11. PENETRATION MEASUREMENTS
    # --------------------------------------------------------

    range_intersection_lower = np.maximum(
        low,
        lower
    )

    range_intersection_upper = np.minimum(
        high,
        upper
    )

    intersection_width = np.maximum(
        0.0,
        range_intersection_upper
        - range_intersection_lower
    )

    penetration_fraction = np.divide(
        intersection_width,
        width,
        out=np.full(len(df), np.nan),
        where=width > 0
    )

    penetration_depth_from_below = np.where(
        previous_below,
        np.maximum(0.0, high - lower) / atr,
        np.nan
    )

    penetration_depth_from_above = np.where(
        previous_above,
        np.maximum(0.0, upper - low) / atr,
        np.nan
    )

    # --------------------------------------------------------
    # 12. STORE BOOLEAN EVENTS
    # --------------------------------------------------------

    events = {
        "previous_close_below": previous_below,
        "previous_close_above": previous_above,
        "previous_close_inside": previous_inside,

        "moving_closer_from_below": (
            moving_closer_from_below
        ),

        "moving_closer_from_above": (
            moving_closer_from_above
        ),

        "touch": touch,

        "started_inside_touch": started_inside_touch,

        "entry_from_below": entry_from_below,
        "entry_from_above": entry_from_above,

        "rejection_from_below": rejection_from_below,
        "rejection_from_above": rejection_from_above,

        "reaches_far_boundary_from_below": (
            reaches_far_boundary_from_below
        ),

        "reaches_far_boundary_from_above": (
            reaches_far_boundary_from_above
        ),

        "spans_entire_region_from_below": (
            spans_entire_region_from_below
        ),

        "spans_entire_region_from_above": (
            spans_entire_region_from_above
        ),

        "close_above_region": close_above_region,
        "close_below_region": close_below_region,
        "close_inside_region": close_inside_region,

        "close_through_from_below": (
            close_through_from_below
        ),

        "close_through_from_above": (
            close_through_from_above
        ),
    }

    events.update(approach_events)

    for name, values in events.items():

        df[name] = np.asarray(
            values,
            dtype=bool
        )

    df["penetration_fraction"] = penetration_fraction

    df["penetration_depth_from_below_atr"] = (
        penetration_depth_from_below
    )

    df["penetration_depth_from_above_atr"] = (
        penetration_depth_from_above
    )

    df["zero_width_region"] = width == 0

    # --------------------------------------------------------
    # 13. SECONDARY INTERACTION CLASSIFICATION
    # --------------------------------------------------------

    classification = np.full(
        len(df),
        "NO_INTERACTION",
        dtype=object
    )

    classification[previous_inside] = (
        "STARTED_INSIDE_REGION"
    )

    classification[moving_closer_from_below] = (
        "MOVING_CLOSER_FROM_BELOW"
    )

    classification[moving_closer_from_above] = (
        "MOVING_CLOSER_FROM_ABOVE"
    )

    classification[entry_from_below] = (
        "ENTRY_FROM_BELOW"
    )

    classification[entry_from_above] = (
        "ENTRY_FROM_ABOVE"
    )

    classification[rejection_from_below] = (
        "SAME_SIDE_CLOSE_AFTER_ENTRY_FROM_BELOW"
    )

    classification[rejection_from_above] = (
        "SAME_SIDE_CLOSE_AFTER_ENTRY_FROM_ABOVE"
    )

    classification[close_through_from_below] = (
        "CLOSE_THROUGH_FROM_BELOW"
    )

    classification[close_through_from_above] = (
        "CLOSE_THROUGH_FROM_ABOVE"
    )

    df["interaction_class"] = classification

    return df


# ============================================================
# AUDIT RESULTS
# ============================================================

def build_audit(df, threshold_key, excluded):

    event_columns = [
        "moving_closer_from_below",
        "moving_closer_from_above",
        "approach_025_from_below",
        "approach_025_from_above",
        "approach_050_from_below",
        "approach_050_from_above",
        "approach_100_from_below",
        "approach_100_from_above",
        "touch",
        "started_inside_touch",
        "entry_from_below",
        "entry_from_above",
        "rejection_from_below",
        "rejection_from_above",
        "reaches_far_boundary_from_below",
        "reaches_far_boundary_from_above",
        "spans_entire_region_from_below",
        "spans_entire_region_from_above",
        "close_through_from_below",
        "close_through_from_above",
    ]

    rows = []

    for column in event_columns:

        rows.append({
            "threshold": threshold_key,
            "event": column,
            "observations": len(df),
            "event_count": int(df[column].sum()),
            "event_rate": float(df[column].mean()),
        })

    audit = pd.DataFrame(rows)

    audit["excluded_non_contiguous_pairs"] = excluded

    return audit


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_outputs(
    df,
    audit,
    threshold_key,
    threshold
):

    output_file = (
        EVENT_DIR
        / f"v21_2_1_interaction_events_{threshold_key}.csv"
    )

    audit_file = (
        AUDIT_DIR
        / f"v21_2_1_event_audit_{threshold_key}.csv"
    )

    df.to_csv(
        output_file,
        index=False
    )

    audit.to_csv(
        audit_file,
        index=False
    )

    print(
        f"\nSaved events: {output_file}"
    )

    print(
        f"Saved audit: {audit_file}"
    )

    print(
        f"Output observations: {len(df):,}"
    )


# ============================================================
# MANIFEST
# ============================================================

def save_manifest(market, results):

    manifest = {
        "project": "ATLAS",
        "version": "V21.2.1",

        "description": (
            "Corrected region interaction event construction "
            "using previous-candle region snapshots."
        ),

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "timeframe": "M5",
        "timeframe_minutes": TIMEFRAME_MINUTES,
        "market": "XAUUSD",

        "market_observations": len(market),

        "first_market_time": str(
            market["time"].iloc[0]
        ),

        "last_market_time": str(
            market["time"].iloc[-1]
        ),

        "region_thresholds_atr": THRESHOLDS,

        "approach_distances_atr": (
            APPROACH_DISTANCES_ATR
        ),

        "temporal_definition": {
            "region_snapshot": "t-1",
            "interaction_candle": "t",

            "region_snapshot_available_before_interaction": True,

            "approach_distance_atr": (
                "Previous region snapshot ATR"
            ),

            "future_data_used_in_event_features": False,
            "cross_gap_interactions_excluded": True,
            "segment_continuity_verified": True,
        },

        "event_definition": {
            "approach": (
                "Previous close outside region, within a "
                "specified ATR distance, moving closer without "
                "the current candle touching the region."
            ),

            "approach_thresholds": (
                "0.25, 0.50 and 1.00 ATR."
            ),

            "touch": (
                "Current candle high-low range overlaps region."
            ),

            "entry_from_below": (
                "Previous close below region and current "
                "candle range overlaps region."
            ),

            "entry_from_above": (
                "Previous close above region and current "
                "candle range overlaps region."
            ),

            "rejection_proxy": (
                "Entry followed by a close on the original "
                "side of the region. This is an observable "
                "OHLC proxy, not proof of reversal."
            ),

            "reaches_far_boundary": (
                "Entry from one side and current candle reaches "
                "the opposite region boundary."
            ),

            "spans_entire_region": (
                "Current candle high-low range covers both "
                "region boundaries. Intrabar sequence unknown."
            ),

            "close_through": (
                "Entry from one side followed by a close "
                "beyond the opposite region boundary."
            ),

            "penetration_fraction": (
                "Candle range intersection width divided by "
                "region width. Undefined for zero-width regions."
            ),
        },

        "results": results,

        "important_limitations": [
            (
                "OHLC data does not reveal the exact intrabar "
                "sequence of price movements."
            ),
            (
                "A close-through event is not automatically "
                "a confirmed breakout."
            ),
            (
                "A same-side close after entry is an observable "
                "rejection proxy, not proof of a causal response."
            ),
            (
                "Approach events describe movement toward a "
                "region, not confirmed market reactions."
            ),
            (
                "Approach thresholds are nested indicators, "
                "not mutually exclusive categories."
            ),
            (
                "Zero-width regions are retained, but their "
                "penetration fraction is undefined."
            ),
            (
                "Regions are built from active zone snapshots "
                "whose geometry may include swings confirmed "
                "at the snapshot candle close."
            ),
            (
                "The event dataset does not contain forward "
                "returns or future outcome labels."
            ),
        ],
    }

    path = (
        MANIFEST_DIR
        / "v21_2_1_manifest.json"
    )

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4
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
        "ATLAS V21.2.1 - CORRECTED REGION INTERACTION EVENTS"
    )

    print("=" * 76)

    create_directories()

    market = load_market_features()

    validate_market_features(market)

    previous, current = prepare_temporal_market_data(
        market
    )

    results = {}

    for threshold_key, threshold in THRESHOLDS.items():

        print("\n" + "=" * 76)

        print(
            f"PROCESSING REGION THRESHOLD "
            f"{threshold_key} ({threshold} ATR)"
        )

        print("=" * 76)

        regions = load_region_snapshots(
            threshold_key,
            threshold
        )

        aligned, excluded = (
            align_regions_with_interaction_candles(
                regions,
                previous,
                current
            )
        )

        aligned = calculate_interaction_events(
            aligned
        )

        audit = build_audit(
            aligned,
            threshold_key,
            excluded
        )

        save_outputs(
            aligned,
            audit,
            threshold_key,
            threshold
        )

        results[threshold_key] = {
            "region_threshold_atr": threshold,

            "region_observations": len(regions),

            "interaction_observations": len(aligned),

            "excluded_non_contiguous_pairs": excluded,

            "unique_interaction_candles": int(
                aligned["target_index"].nunique()
            ),

            "unique_regions": int(
                aligned["region_id"].nunique()
            ),

            "touch_events": int(
                aligned["touch"].sum()
            ),

            "approach_025_below": int(
                aligned["approach_025_from_below"].sum()
            ),

            "approach_025_above": int(
                aligned["approach_025_from_above"].sum()
            ),

            "approach_050_below": int(
                aligned["approach_050_from_below"].sum()
            ),

            "approach_050_above": int(
                aligned["approach_050_from_above"].sum()
            ),

            "approach_100_below": int(
                aligned["approach_100_from_below"].sum()
            ),

            "approach_100_above": int(
                aligned["approach_100_from_above"].sum()
            ),

            "rejections_from_below": int(
                aligned["rejection_from_below"].sum()
            ),

            "rejections_from_above": int(
                aligned["rejection_from_above"].sum()
            ),

            "close_through_from_below": int(
                aligned["close_through_from_below"].sum()
            ),

            "close_through_from_above": int(
                aligned["close_through_from_above"].sum()
            ),

            "zero_width_regions": int(
                aligned["zero_width_region"].sum()
            ),
        }

        print("\nEVENT SUMMARY")

        print(
            audit[
                [
                    "event",
                    "event_count",
                    "event_rate",
                ]
            ].to_string(index=False)
        )

        print("\nINTERACTION CLASS COUNTS")

        print(
            aligned["interaction_class"]
            .value_counts()
            .to_string()
        )

    save_manifest(
        market,
        results
    )

    print("\n" + "=" * 76)

    print(
        "V21.2.1 COMPLETED"
    )

    print("=" * 76)


if __name__ == "__main__":

    main()