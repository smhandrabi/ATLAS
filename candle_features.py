import pandas as pd
import numpy as np

from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

DATA_FILE = Path("data/raw/XAUUSD_M5.csv")

LEFT_BARS = 3
RIGHT_BARS = 3

SR_LOOKBACK_BARS = 100

ZONE_TOLERANCE_ATR = 0.5

MIN_ZONE_TOUCHES = 2

MAX_ZONE_WIDTH_MULTIPLIER = 2.0

# Breakout detection
BREAKOUT_BUFFER_ATR = 0.2

BREAKOUT_CONFIRMATION_CANDLES = 2

# False breakout detection
FALSE_BREAKOUT_MONITOR_CANDLES = 3

# Retest detection
RETEST_MONITOR_CANDLES = 20

# Diagnostic reports
MAX_BREAKOUT_EVENTS_DISPLAYED = 50
MAX_FALSE_BREAKOUT_EVENTS_DISPLAYED = 50
MAX_RETEST_EVENTS_DISPLAYED = 50


# ==========================================
# LOAD DATA
# ==========================================

def load_data():

    df = pd.read_csv(DATA_FILE)

    df["time"] = pd.to_datetime(
        df["time"],
        utc=True
    )

    df = df.sort_values(
        "time"
    ).reset_index(drop=True)

    return df


# ==========================================
# CANDLE FEATURES
# ==========================================

def calculate_candle_features(df):

    df["range"] = df["high"] - df["low"]

    df["body"] = abs(df["close"] - df["open"])

    df["body_top"] = df[["open", "close"]].max(axis=1)

    df["body_bottom"] = df[["open", "close"]].min(axis=1)

    df["upper_wick"] = df["high"] - df["body_top"]

    df["lower_wick"] = df["body_bottom"] - df["low"]

    df["direction"] = "Doji"

    df.loc[df["close"] > df["open"], "direction"] = "Bullish"

    df.loc[df["close"] < df["open"], "direction"] = "Bearish"

    valid_range = df["range"].replace(0, np.nan)

    df["body_ratio"] = df["body"] / valid_range

    df["upper_wick_ratio"] = df["upper_wick"] / valid_range

    df["lower_wick_ratio"] = df["lower_wick"] / valid_range

    return df


# ==========================================
# CLASSIFY CANDLES
# ==========================================

def classify_candles(df):

    df["candle_type"] = "Normal"

    df.loc[
        (df["direction"] == "Bullish") &
        (df["body_ratio"] >= 0.70),
        "candle_type"
    ] = "Strong Bullish"

    df.loc[
        (df["direction"] == "Bearish") &
        (df["body_ratio"] >= 0.70),
        "candle_type"
    ] = "Strong Bearish"

    df.loc[
        df["body_ratio"] <= 0.30,
        "candle_type"
    ] = "Small Body"

    df.loc[
        df["upper_wick_ratio"] >= 0.50,
        "candle_type"
    ] = "Long Upper Wick"

    df.loc[
        df["lower_wick_ratio"] >= 0.50,
        "candle_type"
    ] = "Long Lower Wick"

    return df


# ==========================================
# TRUE RANGE AND ATR
# ==========================================

def calculate_atr(df, period=14):

    previous_close = df["close"].shift(1)

    high_low = df["high"] - df["low"]

    high_previous_close = (
        df["high"] - previous_close
    ).abs()

    low_previous_close = (
        df["low"] - previous_close
    ).abs()

    df["true_range"] = pd.concat(
        [
            high_low,
            high_previous_close,
            low_previous_close
        ],
        axis=1
    ).max(axis=1)

    df["atr_14"] = df["true_range"].ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    return df


# ==========================================
# RANGE / ATR RATIO
# ==========================================

def calculate_range_atr_ratio(df):

    valid_atr = df["atr_14"].replace(0, np.nan)

    df["range_atr_ratio"] = df["range"] / valid_atr

    return df


# ==========================================
# MOVING AVERAGES
# ==========================================

def calculate_moving_averages(df):

    df["sma_20"] = df["close"].rolling(
        window=20,
        min_periods=20
    ).mean()

    df["sma_50"] = df["close"].rolling(
        window=50,
        min_periods=50
    ).mean()

    return df


# ==========================================
# DISTANCE FROM MOVING AVERAGES
# ==========================================

def calculate_ma_distances(df):

    valid_atr = df["atr_14"].replace(0, np.nan)

    df["close_sma20_distance"] = (
        df["close"] - df["sma_20"]
    ) / valid_atr

    df["close_sma50_distance"] = (
        df["close"] - df["sma_50"]
    ) / valid_atr

    return df


# ==========================================
# MOVING AVERAGE SLOPES
# ==========================================

def calculate_ma_slopes(df):

    df["sma_20_slope_5"] = (
        df["sma_20"] - df["sma_20"].shift(5)
    )

    df["sma_50_slope_5"] = (
        df["sma_50"] - df["sma_50"].shift(5)
    )

    return df


# ==========================================
# NORMALIZE MOVING AVERAGE SLOPES
# ==========================================

def normalize_ma_slopes(df):

    valid_atr = df["atr_14"].replace(0, np.nan)

    df["sma_20_slope_5_atr"] = (
        df["sma_20_slope_5"] / valid_atr
    )

    df["sma_50_slope_5_atr"] = (
        df["sma_50_slope_5"] / valid_atr
    )

    return df


# ==========================================
# RSI
# ==========================================

def calculate_rsi(df, period=14):

    price_change = df["close"].diff()

    gains = price_change.clip(lower=0)

    losses = -price_change.clip(upper=0)

    average_gain = gains.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    average_loss = losses.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    relative_strength = average_gain / average_loss

    df["rsi_14"] = 100 - (
        100 / (1 + relative_strength)
    )

    df.loc[
        (average_gain > 0) & (average_loss == 0),
        "rsi_14"
    ] = 100

    df.loc[
        (average_gain == 0) & (average_loss == 0),
        "rsi_14"
    ] = 50

    return df


# ==========================================
# MACD
# ==========================================

def calculate_macd(
    df,
    fast_period=12,
    slow_period=26,
    signal_period=9
):

    fast_ema = df["close"].ewm(
        span=fast_period,
        adjust=False,
        min_periods=fast_period
    ).mean()

    slow_ema = df["close"].ewm(
        span=slow_period,
        adjust=False,
        min_periods=slow_period
    ).mean()

    df["macd"] = fast_ema - slow_ema

    df["macd_signal"] = df["macd"].ewm(
        span=signal_period,
        adjust=False,
        min_periods=signal_period
    ).mean()

    df["macd_histogram"] = (
        df["macd"] - df["macd_signal"]
    )

    return df


# ==========================================
# BOLLINGER BANDS
# ==========================================

def calculate_bollinger_bands(df, period=20, deviations=2):

    df["bb_middle"] = df["close"].rolling(
        window=period,
        min_periods=period
    ).mean()

    rolling_std = df["close"].rolling(
        window=period,
        min_periods=period
    ).std(ddof=0)

    df["bb_upper"] = (
        df["bb_middle"] + deviations * rolling_std
    )

    df["bb_lower"] = (
        df["bb_middle"] - deviations * rolling_std
    )

    return df


# ==========================================
# BOLLINGER BAND FEATURES
# ==========================================

def calculate_bollinger_features(df):

    valid_middle = df["bb_middle"].replace(0, np.nan)

    valid_band_width = (
        df["bb_upper"] - df["bb_lower"]
    ).replace(0, np.nan)

    df["bb_bandwidth"] = (
        (df["bb_upper"] - df["bb_lower"]) /
        valid_middle
    )

    df["bb_percent_b"] = (
        (df["close"] - df["bb_lower"]) /
        valid_band_width
    )

    return df


# ==========================================
# IDENTIFY SWING HIGHS AND LOWS
# ==========================================

def calculate_swings(
    df,
    left_bars=LEFT_BARS,
    right_bars=RIGHT_BARS
):

    is_swing_high = pd.Series(True, index=df.index)

    is_swing_low = pd.Series(True, index=df.index)

    for i in range(1, left_bars + 1):

        is_swing_high &= (
            df["high"] > df["high"].shift(i)
        )

        is_swing_low &= (
            df["low"] < df["low"].shift(i)
        )

    for i in range(1, right_bars + 1):

        is_swing_high &= (
            df["high"] > df["high"].shift(-i)
        )

        is_swing_low &= (
            df["low"] < df["low"].shift(-i)
        )

    df["swing_high_price"] = df["high"].where(is_swing_high)

    df["swing_low_price"] = df["low"].where(is_swing_low)

    df["confirmed_swing_high_price"] = (
        df["swing_high_price"].shift(right_bars)
    )

    df["confirmed_swing_low_price"] = (
        df["swing_low_price"].shift(right_bars)
    )

    return df


# ==========================================
# CLASSIFY SWING HIGHS AND LOWS
# ==========================================

def classify_market_structure(df):

    df["swing_high_type"] = None

    df["swing_low_type"] = None

    previous_high = None

    previous_low = None

    for i in range(len(df)):

        current_high = df.at[
            i,
            "confirmed_swing_high_price"
        ]

        current_low = df.at[
            i,
            "confirmed_swing_low_price"
        ]

        if pd.notna(current_high):

            if previous_high is None:
                df.at[i, "swing_high_type"] = "Initial High"

            elif current_high > previous_high:
                df.at[i, "swing_high_type"] = "HH"

            elif current_high < previous_high:
                df.at[i, "swing_high_type"] = "LH"

            else:
                df.at[i, "swing_high_type"] = "Equal High"

            previous_high = current_high

        if pd.notna(current_low):

            if previous_low is None:
                df.at[i, "swing_low_type"] = "Initial Low"

            elif current_low > previous_low:
                df.at[i, "swing_low_type"] = "HL"

            elif current_low < previous_low:
                df.at[i, "swing_low_type"] = "LL"

            else:
                df.at[i, "swing_low_type"] = "Equal Low"

            previous_low = current_low

    return df


# ==========================================
# DETERMINE OVERALL MARKET STRUCTURE
# ==========================================

def calculate_market_condition(df):

    df["latest_swing_high_type"] = (
        df["swing_high_type"].ffill()
    )

    df["latest_swing_low_type"] = (
        df["swing_low_type"].ffill()
    )

    df["market_structure"] = "Unknown"

    bullish = (
        (df["latest_swing_high_type"] == "HH") &
        (df["latest_swing_low_type"] == "HL")
    )

    bearish = (
        (df["latest_swing_high_type"] == "LH") &
        (df["latest_swing_low_type"] == "LL")
    )

    mixed = (
        df["latest_swing_high_type"].notna() &
        df["latest_swing_low_type"].notna() &
        ~bullish &
        ~bearish
    )

    df.loc[bullish, "market_structure"] = "Bullish"

    df.loc[bearish, "market_structure"] = "Bearish"

    df.loc[mixed, "market_structure"] = "Mixed"

    return df


# ==========================================
# SUPPORT AND RESISTANCE REFERENCE LEVELS
# ==========================================

def calculate_support_resistance(df):

    df["last_confirmed_swing_high"] = (
        df["confirmed_swing_high_price"].ffill()
    )

    df["last_confirmed_swing_low"] = (
        df["confirmed_swing_low_price"].ffill()
    )

    valid_atr = df["atr_14"].replace(0, np.nan)

    df["distance_to_last_swing_high_atr"] = (
        df["last_confirmed_swing_high"] - df["close"]
    ) / valid_atr

    df["distance_to_last_swing_low_atr"] = (
        df["close"] - df["last_confirmed_swing_low"]
    ) / valid_atr

    return df


# ==========================================
# RECALCULATE ZONE STATISTICS
# ==========================================

def recalculate_zone(zone):

    events = zone["events"]

    prices = [
        event["price"]
        for event in events
    ]

    tolerances = [
        event["tolerance"]
        for event in events
    ]

    zone["prices"] = prices

    zone["tolerances"] = tolerances

    zone["lower"] = min(prices)

    zone["upper"] = max(prices)

    zone["middle"] = float(
        np.median(prices)
    )

    zone["touches"] = len(prices)

    zone["last_event_index"] = max(
        event["index"]
        for event in events
    )

    zone["tolerance"] = float(
        np.median(tolerances)
    )


# ==========================================
# RESET BREAKOUT CANDIDATE
# ==========================================

def reset_breakout_candidate(zone):

    zone["breakout_closes"] = 0

    zone["breakout_threshold"] = None

    zone["breakout_buffer"] = None

    zone["breakout_zone_lower"] = None

    zone["breakout_zone_upper"] = None

    zone["breakout_direction"] = None

    zone["breakout_start_index"] = None


# ==========================================
# CREATE A NEW ZONE
# ==========================================

def create_zone(zone_id, index, price, tolerance, zone_type):

    zone = {

        "id": zone_id,

        "type": zone_type,

        "status": "active",

        "created_index": index,

        "breakout_closes": 0,

        "breakout_threshold": None,

        "breakout_buffer": None,

        "breakout_zone_lower": None,

        "breakout_zone_upper": None,

        "breakout_direction": None,

        "breakout_start_index": None,

        # False-breakout monitoring
        "breakout_confirmation_index": None,

        "breakout_monitor_status": None,

        "breakout_monitor_candles": 0,

        "breakout_monitor_events": [],

        # Retest monitoring
        "retest_status": None,

        "retest_confirmation_index": None,

        "retest_candles_checked": 0,

        "retest_touch_index": None,

        "retest_touch_time": None,

        "retest_events": [],

        "events": [

            {
                "index": index,
                "price": price,
                "tolerance": tolerance
            }

        ],

        "prices": [price],

        "tolerances": [tolerance],

        "lower": price,

        "upper": price,

        "middle": price,

        "touches": 1,

        "last_event_index": index,

        "tolerance": tolerance

    }

    return zone


# ==========================================
# UPDATE AN EXISTING ZONE
# ==========================================

def update_zone(zone, index, price, tolerance):

    zone["events"].append({

        "index": index,

        "price": price,

        "tolerance": tolerance

    })

    recalculate_zone(zone)


# ==========================================
# ADD A SWING POINT TO THE BEST ZONE
# ==========================================

def add_event_to_zones(
    zones,
    index,
    price,
    tolerance,
    zone_type,
    next_zone_id
):

    matching_zones = []

    for zone in zones:

        if zone["status"] != "active":
            continue

        distance = abs(
            price - zone["middle"]
        )

        allowed_distance = max(
            tolerance,
            zone["tolerance"]
        )

        maximum_width = (
            allowed_distance *
            MAX_ZONE_WIDTH_MULTIPLIER
        )

        proposed_lower = min(
            zone["lower"],
            price
        )

        proposed_upper = max(
            zone["upper"],
            price
        )

        proposed_width = (
            proposed_upper - proposed_lower
        )

        if (
            distance <= allowed_distance and
            proposed_width <= maximum_width
        ):

            matching_zones.append(
                (zone, distance)
            )

    if matching_zones:

        matching_zones.sort(
            key=lambda item: item[1]
        )

        selected_zone = matching_zones[0][0]

        update_zone(
            selected_zone,
            index,
            price,
            tolerance
        )

        return next_zone_id

    new_zone = create_zone(
        next_zone_id,
        index,
        price,
        tolerance,
        zone_type
    )

    zones.append(new_zone)

    return next_zone_id + 1


# ==========================================
# REMOVE EXPIRED SWING EVENTS
# ==========================================

def remove_expired_zones(zones, oldest_allowed_index):

    active_zones = []

    for zone in zones:

        zone["events"] = [

            event

            for event in zone["events"]

            if event["index"] >= oldest_allowed_index

        ]

        # Preserve zones while their retest is still being monitored.
        retest_in_progress = zone["retest_status"] in [
            "Waiting for Retest",
            "Retest Detected"
        ]

        false_breakout_in_progress = (
            zone["breakout_monitor_status"] == "Monitoring"
        )

        if not zone["events"]:

            if (
                retest_in_progress or
                false_breakout_in_progress
            ):

                active_zones.append(zone)

            continue

        recalculate_zone(zone)

        active_zones.append(zone)

    zones[:] = active_zones


# ==========================================
# DETECT BREAKOUTS
# ==========================================

def detect_zone_breakouts(
    zones,
    current_index,
    current_close,
    current_atr
):

    candidates = []

    confirmations = []

    all_events = []

    if (
        not np.isfinite(current_close) or
        not np.isfinite(current_atr) or
        current_atr <= 0
    ):

        return None, None, None, np.nan, 0, np.nan, np.nan, np.nan, []

    current_buffer = (
        current_atr * BREAKOUT_BUFFER_ATR
    )

    for zone in zones:

        if zone["status"] != "active":
            continue

        if zone["touches"] < MIN_ZONE_TOUCHES:

            reset_breakout_candidate(zone)

            continue

        if current_index <= zone["created_index"]:

            reset_breakout_candidate(zone)

            continue

        if zone["type"] == "resistance":

            direction = "Bullish"

        else:

            direction = "Bearish"

        if zone["breakout_closes"] == 0:

            if zone["type"] == "resistance":

                threshold = (
                    zone["upper"] + current_buffer
                )

                beyond_boundary = (
                    current_close > threshold
                )

            else:

                threshold = (
                    zone["lower"] - current_buffer
                )

                beyond_boundary = (
                    current_close < threshold
                )

            if not beyond_boundary:
                continue

            zone["breakout_threshold"] = threshold

            zone["breakout_buffer"] = current_buffer

            zone["breakout_zone_lower"] = zone["lower"]

            zone["breakout_zone_upper"] = zone["upper"]

            zone["breakout_direction"] = direction

            zone["breakout_start_index"] = current_index

            zone["breakout_closes"] = 1

        else:

            threshold = zone["breakout_threshold"]

            direction = zone["breakout_direction"]

            if direction == "Bullish":

                beyond_boundary = (
                    current_close > threshold
                )

            else:

                beyond_boundary = (
                    current_close < threshold
                )

            if beyond_boundary:

                zone["breakout_closes"] += 1

            else:

                reset_breakout_candidate(zone)

                continue

        distance = abs(
            current_close - zone["breakout_threshold"]
        )

        diagnostic = {

            "zone_id": zone["id"],

            "zone_type": zone["type"],

            "direction": zone["breakout_direction"],

            "status": "Candidate",

            "close": current_close,

            "closes": zone["breakout_closes"],

            "threshold": zone["breakout_threshold"],

            "zone_lower": zone["breakout_zone_lower"],

            "zone_upper": zone["breakout_zone_upper"],

            "buffer": zone["breakout_buffer"],

            "distance": distance,

            "start_index": zone["breakout_start_index"],

            "current_index": current_index

        }

        if (
            zone["breakout_closes"] >=
            BREAKOUT_CONFIRMATION_CANDLES
        ):

            diagnostic["status"] = "Confirmed"

            zone["status"] = "broken"

            # Start false-breakout monitoring.
            zone["breakout_confirmation_index"] = current_index

            zone["breakout_monitor_status"] = "Monitoring"

            zone["breakout_monitor_candles"] = 0

            # Start retest monitoring.
            zone["retest_status"] = "Waiting for Retest"

            zone["retest_confirmation_index"] = current_index

            zone["retest_candles_checked"] = 0

            zone["retest_touch_index"] = None

            zone["retest_touch_time"] = None

            confirmations.append(diagnostic)

        else:

            candidates.append(diagnostic)

        all_events.append(diagnostic)

    selected = None

    candidate_direction = None

    confirmed_direction = None

    if confirmations:

        selected = min(
            confirmations,
            key=lambda item: item["distance"]
        )

        confirmed_direction = selected["direction"]

    elif candidates:

        selected = min(
            candidates,
            key=lambda item: item["distance"]
        )

        candidate_direction = selected["direction"]

    if selected is None:

        return (
            candidate_direction,
            confirmed_direction,
            None,
            current_buffer,
            0,
            np.nan,
            np.nan,
            np.nan,
            all_events
        )

    return (

        candidate_direction,

        confirmed_direction,

        selected["zone_id"],

        selected["buffer"],

        selected["closes"],

        selected["threshold"],

        selected["zone_lower"],

        selected["zone_upper"],

        all_events

    )


# ==========================================
# MONITOR CONFIRMED BREAKOUTS
# ==========================================

def monitor_confirmed_breakouts(
    zones,
    current_index,
    current_close
):

    events = []

    if not np.isfinite(current_close):
        return events

    for zone in zones:

        if zone["breakout_monitor_status"] != "Monitoring":
            continue

        confirmation_index = zone["breakout_confirmation_index"]

        # Do not count the confirmation candle itself.
        if current_index <= confirmation_index:
            continue

        zone["breakout_monitor_candles"] += 1

        lower = zone["breakout_zone_lower"]

        upper = zone["breakout_zone_upper"]

        returned_inside = (
            lower <= current_close <= upper
        )

        if returned_inside:

            zone["breakout_monitor_status"] = (
                "Potential False Breakout"
            )

        elif (
            zone["breakout_monitor_candles"] >=
            FALSE_BREAKOUT_MONITOR_CANDLES
        ):

            zone["breakout_monitor_status"] = "Holding"

        else:

            continue

        event = {

            "zone_id": zone["id"],

            "zone_type": zone["type"],

            "direction": zone["breakout_direction"],

            "status": zone["breakout_monitor_status"],

            "close": current_close,

            "zone_lower": lower,

            "zone_upper": upper,

            "threshold": zone["breakout_threshold"],

            "candles_checked": zone["breakout_monitor_candles"],

            "confirmation_index": confirmation_index,

            "current_index": current_index

        }

        zone["breakout_monitor_events"].append(event)

        events.append(event)

    return events


# ==========================================
# MONITOR CONFIRMED BREAKOUT RETESTS
# ==========================================

def monitor_confirmed_retests(
    zones,
    current_index,
    current_time,
    current_high,
    current_low,
    current_close
):

    events = []

    if not all(
        np.isfinite(value)
        for value in [
            current_high,
            current_low,
            current_close
        ]
    ):

        return events

    for zone in zones:

        status = zone["retest_status"]

        if status not in [
            "Waiting for Retest",
            "Retest Detected"
        ]:

            continue

        confirmation_index = zone["retest_confirmation_index"]

        # Never monitor the breakout confirmation candle.
        if current_index <= confirmation_index:
            continue

        lower = zone["breakout_zone_lower"]

        upper = zone["breakout_zone_upper"]

        direction = zone["breakout_direction"]

        # ==================================
        # STAGE 1: WAITING FOR RETEST
        # ==================================

        if status == "Waiting for Retest":

            zone["retest_candles_checked"] += 1

            # A candle touches the zone if its range
            # overlaps any part of the frozen zone.
            touches_zone = (
                current_high >= lower and
                current_low <= upper
            )

            if touches_zone:

                zone["retest_status"] = "Retest Detected"

                zone["retest_touch_index"] = current_index

                zone["retest_touch_time"] = current_time

                event = {

                    "zone_id": zone["id"],

                    "zone_type": zone["type"],

                    "direction": direction,

                    "status": "Retest Detected",

                    "close": current_close,

                    "high": current_high,

                    "low": current_low,

                    "zone_lower": lower,

                    "zone_upper": upper,

                    "threshold": zone["breakout_threshold"],

                    "candles_checked": zone["retest_candles_checked"],

                    "confirmation_index": confirmation_index,

                    "touch_index": current_index

                }

                zone["retest_events"].append(event)

                events.append(event)

                # Do not confirm rejection on the same candle
                # that first touched the zone.
                continue

            if (
                zone["retest_candles_checked"] >=
                RETEST_MONITOR_CANDLES
            ):

                zone["retest_status"] = "No Retest"

                event = {

                    "zone_id": zone["id"],

                    "zone_type": zone["type"],

                    "direction": direction,

                    "status": "No Retest",

                    "close": current_close,

                    "high": current_high,

                    "low": current_low,

                    "zone_lower": lower,

                    "zone_upper": upper,

                    "threshold": zone["breakout_threshold"],

                    "candles_checked": zone["retest_candles_checked"],

                    "confirmation_index": confirmation_index,

                    "touch_index": None

                }

                zone["retest_events"].append(event)

                events.append(event)

                continue

        # ==================================
        # STAGE 2: RETEST DETECTED
        # ==================================

        elif status == "Retest Detected":

            touch_index = zone["retest_touch_index"]

            # The rejection must happen after the touch candle.
            if current_index <= touch_index:
                continue

            rejected = False

            if direction == "Bullish":

                # Bullish breakout:
                # price must close above the original resistance.
                rejected = current_close > upper

            elif direction == "Bearish":

                # Bearish breakout:
                # price must close below the original support.
                rejected = current_close < lower

            if rejected:

                zone["retest_status"] = "Retest Rejected"

                event = {

                    "zone_id": zone["id"],

                    "zone_type": zone["type"],

                    "direction": direction,

                    "status": "Retest Rejected",

                    "close": current_close,

                    "high": current_high,

                    "low": current_low,

                    "zone_lower": lower,

                    "zone_upper": upper,

                    "threshold": zone["breakout_threshold"],

                    "candles_checked": zone["retest_candles_checked"],

                    "confirmation_index": confirmation_index,

                    "touch_index": touch_index

                }

                zone["retest_events"].append(event)

                events.append(event)

    return events
# ==========================================
# FIND NEAREST QUALIFYING ZONES
# ==========================================

def find_nearest_zones(
    support_zones,
    resistance_zones,
    current_price
):

    valid_supports = [

        zone for zone in support_zones

        if (
            zone["status"] == "active" and
            zone["touches"] >= MIN_ZONE_TOUCHES and
            zone["upper"] < current_price
        )

    ]

    valid_resistances = [

        zone for zone in resistance_zones

        if (
            zone["status"] == "active" and
            zone["touches"] >= MIN_ZONE_TOUCHES and
            zone["lower"] > current_price
        )

    ]

    active_zones = [

        zone

        for zone in support_zones + resistance_zones

        if (
            zone["status"] == "active" and
            zone["touches"] >= MIN_ZONE_TOUCHES and
            zone["lower"] <= current_price <= zone["upper"]
        )

    ]

    nearest_support = None

    nearest_resistance = None

    active_zone = None

    if valid_supports:

        nearest_support = min(
            valid_supports,
            key=lambda zone: current_price - zone["upper"]
        )

    if valid_resistances:

        nearest_resistance = min(
            valid_resistances,
            key=lambda zone: zone["lower"] - current_price
        )

    if active_zones:

        active_zone = min(
            active_zones,
            key=lambda zone: abs(
                zone["middle"] - current_price
            )
        )

    return nearest_support, nearest_resistance, active_zone


# ==========================================
# CALCULATE SUPPORT AND RESISTANCE ZONES
# ==========================================

def calculate_support_resistance_zones(df):

    support_zones = []

    resistance_zones = []

    next_zone_id = 1

    number_of_rows = len(df)

    closes = df["close"].to_numpy()

    highs = df["high"].to_numpy()

    lows = df["low"].to_numpy()

    times = df["time"].to_numpy()

    atr_values = df["atr_14"].to_numpy()

    swing_lows = df[
        "confirmed_swing_low_price"
    ].to_numpy()

    swing_highs = df[
        "confirmed_swing_high_price"
    ].to_numpy()

    numeric_outputs = [

        "support_zone_lower",
        "support_zone_upper",
        "support_zone_middle",
        "support_zone_touches",

        "resistance_zone_lower",
        "resistance_zone_upper",
        "resistance_zone_middle",
        "resistance_zone_touches",

        "active_zone_lower",
        "active_zone_upper",
        "active_zone_middle",
        "active_zone_touches",

        "breakout_buffer",
        "breakout_closes_beyond",

        "breakout_close_price",
        "breakout_threshold",
        "breakout_zone_lower",
        "breakout_zone_upper"

    ]

    outputs = {

        name: np.full(number_of_rows, np.nan)

        for name in numeric_outputs

    }

    id_outputs = {

        "support_zone_id": np.full(
            number_of_rows,
            None,
            dtype=object
        ),

        "resistance_zone_id": np.full(
            number_of_rows,
            None,
            dtype=object
        ),

        "active_zone_id": np.full(
            number_of_rows,
            None,
            dtype=object
        ),

        "breakout_zone_id": np.full(
            number_of_rows,
            None,
            dtype=object
        )

    }

    breakout_candidate = np.full(
        number_of_rows,
        None,
        dtype=object
    )

    breakout_confirmed = np.full(
        number_of_rows,
        None,
        dtype=object
    )

    breakout_events = np.empty(
        number_of_rows,
        dtype=object
    )

    breakout_events[:] = None

    false_breakout_status = np.full(
        number_of_rows,
        None,
        dtype=object
    )

    false_breakout_zone_id = np.full(
        number_of_rows,
        None,
        dtype=object
    )

    false_breakout_candles_checked = np.full(
        number_of_rows,
        np.nan
    )

    false_breakout_events = np.empty(
        number_of_rows,
        dtype=object
    )

    false_breakout_events[:] = None

    # Retest outputs
    retest_status = np.full(
        number_of_rows,
        None,
        dtype=object
    )

    retest_zone_id = np.full(
        number_of_rows,
        None,
        dtype=object
    )

    retest_candles_checked = np.full(
        number_of_rows,
        np.nan
    )

    retest_events = np.empty(
        number_of_rows,
        dtype=object
    )

    retest_events[:] = None

    for i in range(number_of_rows):

        current_price = closes[i]

        current_high = highs[i]

        current_low = lows[i]

        current_time = times[i]

        current_atr = atr_values[i]

        oldest_allowed_index = (
            i - SR_LOOKBACK_BARS + 1
        )

        remove_expired_zones(
            support_zones,
            oldest_allowed_index
        )

        remove_expired_zones(
            resistance_zones,
            oldest_allowed_index
        )

        if (
            np.isfinite(swing_lows[i]) and
            np.isfinite(current_atr) and
            current_atr > 0
        ):

            tolerance = (
                current_atr * ZONE_TOLERANCE_ATR
            )

            next_zone_id = add_event_to_zones(
                support_zones,
                i,
                float(swing_lows[i]),
                tolerance,
                "support",
                next_zone_id
            )

        if (
            np.isfinite(swing_highs[i]) and
            np.isfinite(current_atr) and
            current_atr > 0
        ):

            tolerance = (
                current_atr * ZONE_TOLERANCE_ATR
            )

            next_zone_id = add_event_to_zones(
                resistance_zones,
                i,
                float(swing_highs[i]),
                tolerance,
                "resistance",
                next_zone_id
            )

        all_zones = support_zones + resistance_zones

        (
            candidate,
            confirmed,
            breakout_id,
            buffer,
            closes_beyond,
            threshold,
            breakout_lower,
            breakout_upper,
            events

        ) = detect_zone_breakouts(
            all_zones,
            i,
            current_price,
            current_atr
        )

        breakout_candidate[i] = candidate

        breakout_confirmed[i] = confirmed

        breakout_events[i] = events

        id_outputs["breakout_zone_id"][i] = breakout_id

        outputs["breakout_buffer"][i] = buffer

        if breakout_id is not None:

            outputs["breakout_closes_beyond"][i] = closes_beyond

            outputs["breakout_close_price"][i] = current_price

            outputs["breakout_threshold"][i] = threshold

            outputs["breakout_zone_lower"][i] = breakout_lower

            outputs["breakout_zone_upper"][i] = breakout_upper

        # ==================================
        # FALSE-BREAKOUT MONITORING
        # ==================================

        false_events = monitor_confirmed_breakouts(
            all_zones,
            i,
            current_price
        )

        false_breakout_events[i] = false_events

        monitoring_zones = [

            zone

            for zone in all_zones

            if zone["breakout_monitor_status"] == "Monitoring"

        ]

        if monitoring_zones:

            selected_monitor = max(
                monitoring_zones,
                key=lambda zone: zone["breakout_confirmation_index"]
            )

            false_breakout_status[i] = "Monitoring"

            false_breakout_zone_id[i] = selected_monitor["id"]

            false_breakout_candles_checked[i] = (
                selected_monitor["breakout_monitor_candles"]
            )

        elif false_events:

            selected_event = false_events[-1]

            false_breakout_status[i] = selected_event["status"]

            false_breakout_zone_id[i] = selected_event["zone_id"]

            false_breakout_candles_checked[i] = (
                selected_event["candles_checked"]
            )

        # ==================================
        # RETEST MONITORING
        # ==================================

        retest_event_list = monitor_confirmed_retests(
            all_zones,
            i,
            current_time,
            current_high,
            current_low,
            current_price
        )

        retest_events[i] = retest_event_list

        # First priority: display an event occurring on this candle.
        # This prevents an older active retest from hiding a new event.

        if retest_event_list:

            selected_event = retest_event_list[-1]

            retest_status[i] = selected_event["status"]

            retest_zone_id[i] = selected_event["zone_id"]

            retest_candles_checked[i] = (
                selected_event["candles_checked"]
            )

        else:

            # If no new event occurred, display the newest active
            # retest monitor. Other zones continue to be monitored.

            monitoring_retests = [

                zone

                for zone in all_zones

                if zone["retest_status"] in [
                    "Waiting for Retest",
                    "Retest Detected"
                ]

            ]

            if monitoring_retests:

                selected_retest = max(
                    monitoring_retests,
                    key=lambda zone: zone["retest_confirmation_index"]
                )

                retest_status[i] = selected_retest["retest_status"]

                retest_zone_id[i] = selected_retest["id"]

                retest_candles_checked[i] = (
                    selected_retest["retest_candles_checked"]
                )

        if not np.isfinite(current_price):
            continue

        support, resistance, active = find_nearest_zones(
            support_zones,
            resistance_zones,
            current_price
        )

        if support is not None:

            outputs["support_zone_lower"][i] = support["lower"]

            outputs["support_zone_upper"][i] = support["upper"]

            outputs["support_zone_middle"][i] = support["middle"]

            outputs["support_zone_touches"][i] = support["touches"]

            id_outputs["support_zone_id"][i] = support["id"]

        if resistance is not None:

            outputs["resistance_zone_lower"][i] = resistance["lower"]

            outputs["resistance_zone_upper"][i] = resistance["upper"]

            outputs["resistance_zone_middle"][i] = resistance["middle"]

            outputs["resistance_zone_touches"][i] = resistance["touches"]

            id_outputs["resistance_zone_id"][i] = resistance["id"]

        if active is not None:

            outputs["active_zone_lower"][i] = active["lower"]

            outputs["active_zone_upper"][i] = active["upper"]

            outputs["active_zone_middle"][i] = active["middle"]

            outputs["active_zone_touches"][i] = active["touches"]

            id_outputs["active_zone_id"][i] = active["id"]

    for name in numeric_outputs:

        df[name] = outputs[name]

    for name in id_outputs:

        df[name] = id_outputs[name]

    df["breakout_candidate"] = breakout_candidate

    df["breakout_confirmed"] = breakout_confirmed

    df["breakout_events"] = breakout_events

    df["false_breakout_status"] = false_breakout_status

    df["false_breakout_zone_id"] = false_breakout_zone_id

    df["false_breakout_candles_checked"] = (
        false_breakout_candles_checked
    )

    df["false_breakout_events"] = false_breakout_events

    df["retest_status"] = retest_status

    df["retest_zone_id"] = retest_zone_id

    df["retest_candles_checked"] = retest_candles_checked

    df["retest_events"] = retest_events

    return df


# ==========================================
# CALCULATE DISTANCES FROM ZONES
# ==========================================

def calculate_zone_distances(df):

    valid_atr = df["atr_14"].replace(0, np.nan)

    df["distance_to_support_atr"] = (
        df["close"] - df["support_zone_middle"]
    ) / valid_atr

    df["distance_to_resistance_atr"] = (
        df["resistance_zone_middle"] - df["close"]
    ) / valid_atr

    df["distance_to_active_zone_atr"] = (
        df["close"] - df["active_zone_middle"]
    ) / valid_atr

    return df


# ==========================================
# BREAKOUT DIAGNOSTIC REPORT
# ==========================================

def display_breakout_diagnostics(df):

    all_events = []

    for i, row in df.iterrows():

        events = row["breakout_events"]

        if not events:
            continue

        for event in events:

            diagnostic = event.copy()

            diagnostic["time"] = row["time"]

            all_events.append(diagnostic)

    print("\nBREAKOUT DIAGNOSTIC REPORT")

    print("=" * 180)

    if not all_events:

        print("No breakout candidates or confirmations found.")

    else:

        events_df = pd.DataFrame(all_events)

        columns = [

            "time",
            "zone_id",
            "zone_type",
            "direction",
            "status",
            "close",
            "zone_lower",
            "zone_upper",
            "threshold",
            "buffer",
            "closes",
            "start_index"

        ]

        events_df = events_df[columns].tail(
            MAX_BREAKOUT_EVENTS_DISPLAYED
        )

        print(
            events_df.to_string(
                index=False,
                float_format=lambda value: f"{value:.3f}"
            )
        )

    print("\nBREAKOUT DIAGNOSTIC EXPLANATION")

    print("=" * 60)

    print("Every qualifying zone is reported independently.")

    print("Threshold and zone boundaries are frozen at candidate creation.")

    print("A breakout is confirmed after the required consecutive closes.")


# ==========================================
# FALSE BREAKOUT DIAGNOSTIC REPORT
# ==========================================

def display_false_breakout_diagnostics(df):

    all_events = []

    for i, row in df.iterrows():

        events = row["false_breakout_events"]

        if not events:
            continue

        for event in events:

            diagnostic = event.copy()

            diagnostic["time"] = row["time"]

            all_events.append(diagnostic)

    print("\nFALSE BREAKOUT DIAGNOSTIC REPORT")

    print("=" * 180)

    if not all_events:

        print(
            "No completed false-breakout monitoring outcomes found."
        )

        return

    events_df = pd.DataFrame(all_events)

    columns = [

        "time",

        "zone_id",

        "zone_type",

        "direction",

        "status",

        "close",

        "zone_lower",

        "zone_upper",

        "threshold",

        "candles_checked",

        "confirmation_index"

    ]

    events_df = events_df[columns].tail(
        MAX_FALSE_BREAKOUT_EVENTS_DISPLAYED
    )

    print(
        events_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}"
        )
    )

    print("\nFALSE BREAKOUT DIAGNOSTIC EXPLANATION")

    print("=" * 60)

    print("Monitoring: The confirmed breakout is still being monitored.")

    print("Potential False Breakout: Price closed back inside the original zone.")

    print("Holding: Price remained outside the original zone for all 3 monitored candles.")

    print(
        "Important: Holding does not guarantee that the breakout "
        "will continue."
    )


# ==========================================
# RETEST DIAGNOSTIC REPORT
# ==========================================

def display_retest_diagnostics(df):

    all_events = []

    for i, row in df.iterrows():

        events = row["retest_events"]

        if not events:
            continue

        for event in events:

            diagnostic = event.copy()

            diagnostic["time"] = row["time"]

            all_events.append(diagnostic)

    print("\nRETEST DIAGNOSTIC REPORT")

    print("=" * 180)

    if not all_events:

        print("No retest events found.")

        return

    events_df = pd.DataFrame(all_events)

    columns = [

        "time",

        "zone_id",

        "zone_type",

        "direction",

        "status",

        "close",

        "high",

        "low",

        "zone_lower",

        "zone_upper",

        "threshold",

        "candles_checked",

        "confirmation_index",

        "touch_index"

    ]

    events_df = events_df[columns].tail(
        MAX_RETEST_EVENTS_DISPLAYED
    )

    print(
        events_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}"
        )
    )

    print("\nRETEST DIAGNOSTIC EXPLANATION")

    print("=" * 60)

    print("Waiting for Retest: Confirmed breakout awaiting a return to its zone.")

    print("Retest Detected: A candle's high-low range touched the original zone.")

    print("Retest Rejected: A subsequent candle closed outside the zone in the breakout direction.")

    print("No Retest: Price did not touch the zone within the 20-candle window.")

    print("Retest rejection is a technical classification, not a guarantee of continuation.")


# ==========================================
# DISPLAY RESULTS
# ==========================================

def display_features(df):

    columns = [

        "time",
        "close",
        "market_structure",

        "support_zone_id",
        "support_zone_lower",
        "support_zone_upper",
        "support_zone_touches",

        "resistance_zone_id",
        "resistance_zone_lower",
        "resistance_zone_upper",
        "resistance_zone_touches",

        "breakout_candidate",
        "breakout_confirmed",
        "breakout_zone_id",

        "false_breakout_status",
        "false_breakout_zone_id",
        "false_breakout_candles_checked",

        "retest_status",
        "retest_zone_id",
        "retest_candles_checked"

    ]

    print("\nLATEST 50 CANDLES - SUPPORT, RESISTANCE, BREAKOUTS AND RETESTS")

    print("=" * 300)

    print(
        df[columns]
        .tail(50)
        .to_string(index=False)
    )

    latest = df.iloc[-1]

    print("\nCURRENT MARKET STRUCTURE")

    print("=" * 50)

    print("Latest close:", latest["close"])

    print("Market condition:", latest["market_structure"])

    print("\nNEAREST SUPPORT ZONE")

    print("=" * 50)

    if pd.notna(latest["support_zone_middle"]):

        print("Zone ID:", latest["support_zone_id"])

        print("Lower boundary:", latest["support_zone_lower"])

        print("Upper boundary:", latest["support_zone_upper"])

        print("Middle price:", latest["support_zone_middle"])

        print("Swing reactions:", int(latest["support_zone_touches"]))

        print("Distance (ATR):", latest["distance_to_support_atr"])

    else:

        print("No qualifying support zone found.")

    print("\nNEAREST RESISTANCE ZONE")

    print("=" * 50)

    if pd.notna(latest["resistance_zone_middle"]):

        print("Zone ID:", latest["resistance_zone_id"])

        print("Lower boundary:", latest["resistance_zone_lower"])

        print("Upper boundary:", latest["resistance_zone_upper"])

        print("Middle price:", latest["resistance_zone_middle"])

        print("Swing reactions:", int(latest["resistance_zone_touches"]))

        print("Distance (ATR):", latest["distance_to_resistance_atr"])

    else:

        print("No qualifying resistance zone found.")

    print("\nLATEST BREAKOUT STATUS")

    print("=" * 50)

    if pd.notna(latest["breakout_confirmed"]):

        print("Confirmed breakout:", latest["breakout_confirmed"])

        print("Zone ID:", latest["breakout_zone_id"])

        print("Closing price:", latest["breakout_close_price"])

        print("Threshold:", latest["breakout_threshold"])

        print("Zone lower:", latest["breakout_zone_lower"])

        print("Zone upper:", latest["breakout_zone_upper"])

        print("ATR buffer:", latest["breakout_buffer"])

        print(
            "Consecutive closes:",
            int(latest["breakout_closes_beyond"])
        )

    elif pd.notna(latest["breakout_candidate"]):

        print("Breakout candidate:", latest["breakout_candidate"])

        print("Zone ID:", latest["breakout_zone_id"])

        print("Closing price:", latest["breakout_close_price"])

        print("Threshold:", latest["breakout_threshold"])

        print("Zone lower:", latest["breakout_zone_lower"])

        print("Zone upper:", latest["breakout_zone_upper"])

        print("ATR buffer:", latest["breakout_buffer"])

        print(
            "Consecutive closes:",
            int(latest["breakout_closes_beyond"])
        )

    else:

        print("No current breakout candidate or confirmation.")

    print("\nFALSE BREAKOUT MONITORING STATUS")

    print("=" * 50)

    if pd.notna(latest["false_breakout_status"]):

        print("Status:", latest["false_breakout_status"])

        print("Zone ID:", latest["false_breakout_zone_id"])

        print(
            "Candles checked:",
            int(latest["false_breakout_candles_checked"])
        )

    else:

        print("No active or recently completed monitoring status.")

    print("\nRETEST MONITORING STATUS")

    print("=" * 50)

    if pd.notna(latest["retest_status"]):

        print("Status:", latest["retest_status"])

        print("Zone ID:", latest["retest_zone_id"])

        print(
            "Candles checked:",
            int(latest["retest_candles_checked"])
        )

    else:

        print("No active or recently completed retest status.")

    print("\nACTIVE PRICE ZONE")

    print("=" * 50)

    if pd.notna(latest["active_zone_middle"]):

        print("Zone ID:", latest["active_zone_id"])

        print("Lower boundary:", latest["active_zone_lower"])

        print("Upper boundary:", latest["active_zone_upper"])

        print("Middle price:", latest["active_zone_middle"])

        print("Swing reactions:", int(latest["active_zone_touches"]))

    else:

        print("Price is not currently inside a qualifying zone.")


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    print("Loading historical data...")

    df = load_data()

    print("Calculating candle features...")

    df = calculate_candle_features(df)

    df = classify_candles(df)

    print("Calculating ATR...")

    df = calculate_atr(df)

    df = calculate_range_atr_ratio(df)

    print("Calculating moving averages...")

    df = calculate_moving_averages(df)

    df = calculate_ma_distances(df)

    df = calculate_ma_slopes(df)

    df = normalize_ma_slopes(df)

    print("Calculating RSI and MACD...")

    df = calculate_rsi(df)

    df = calculate_macd(df)

    print("Calculating Bollinger Bands...")

    df = calculate_bollinger_bands(df)

    df = calculate_bollinger_features(df)

    print("Identifying market swings...")

    df = calculate_swings(df)

    df = classify_market_structure(df)

    df = calculate_market_condition(df)

    df = calculate_support_resistance(df)

    print("Building persistent support and resistance zones...")

    df = calculate_support_resistance_zones(df)

    print("Calculating zone distances...")

    df = calculate_zone_distances(df)

    print("Displaying results...")

    display_features(df)

    print("Generating breakout diagnostics...")

    display_breakout_diagnostics(df)

    print("Generating false-breakout diagnostics...")

    display_false_breakout_diagnostics(df)

    print("Generating retest diagnostics...")

    display_retest_diagnostics(df)

    print("\nATLAS feature calculations completed successfully.")