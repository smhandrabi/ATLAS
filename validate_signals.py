import pandas as pd
import numpy as np

from pathlib import Path

import candle_features as cf


# ==========================================
# CONFIGURATION
# ==========================================

HORIZONS = {
    "15_minutes": 3,
    "30_minutes": 6,
    "60_minutes": 12
}

OUTPUT_DIRECTORY = Path("data/processed")

EVENTS_FILE = OUTPUT_DIRECTORY / "signal_validation_events.csv"

SUMMARY_FILE = OUTPUT_DIRECTORY / "signal_validation_summary.csv"


# ==========================================
# PREPARE HISTORICAL DATA
# ==========================================

def prepare_data():

    print("Loading historical data...")

    df = cf.load_data()

    print("Calculating candle features...")

    df = cf.calculate_candle_features(df)

    df = cf.classify_candles(df)

    print("Calculating ATR...")

    df = cf.calculate_atr(df)

    df = cf.calculate_range_atr_ratio(df)

    print("Calculating moving averages...")

    df = cf.calculate_moving_averages(df)

    df = cf.calculate_ma_distances(df)

    df = cf.calculate_ma_slopes(df)

    df = cf.normalize_ma_slopes(df)

    print("Calculating RSI and MACD...")

    df = cf.calculate_rsi(df)

    df = cf.calculate_macd(df)

    print("Calculating Bollinger Bands...")

    df = cf.calculate_bollinger_bands(df)

    df = cf.calculate_bollinger_features(df)

    print("Identifying market structure...")

    df = cf.calculate_swings(df)

    df = cf.classify_market_structure(df)

    df = cf.calculate_market_condition(df)

    df = cf.calculate_support_resistance(df)

    print("Building support and resistance zones...")

    df = cf.calculate_support_resistance_zones(df)

    return df


# ==========================================
# EXTRACT HISTORICAL SIGNALS
# ==========================================

def extract_signals(df):

    signals = []

    for index, row in df.iterrows():

        market_structure = row["market_structure"]

        # ==================================
        # CONFIRMED BREAKOUTS
        # ==================================

        breakout_events = row["breakout_events"]

        if breakout_events:

            for event in breakout_events:

                if event["status"] != "Confirmed":
                    continue

                signals.append({

                    "signal_type": "Confirmed Breakout",

                    "zone_id": event["zone_id"],

                    "zone_type": event["zone_type"],

                    "direction": event["direction"],

                    "market_structure": market_structure,

                    "signal_index": event["current_index"],

                    "signal_time": row["time"],

                    "entry_price": event["close"],

                    "atr_at_signal": row["atr_14"],

                    "zone_lower": event["zone_lower"],

                    "zone_upper": event["zone_upper"]

                })

        # ==================================
        # RETEST REJECTIONS
        # ==================================

        retest_events = row["retest_events"]

        if retest_events:

            for event in retest_events:

                if event["status"] != "Retest Rejected":
                    continue

                signals.append({

                    "signal_type": "Retest Rejection",

                    "zone_id": event["zone_id"],

                    "zone_type": event["zone_type"],

                    "direction": event["direction"],

                    "market_structure": market_structure,

                    "signal_index": index,

                    "signal_time": row["time"],

                    "entry_price": event["close"],

                    "atr_at_signal": row["atr_14"],

                    "zone_lower": event["zone_lower"],

                    "zone_upper": event["zone_upper"]

                })

    return pd.DataFrame(signals)


# ==========================================
# CALCULATE SIGNAL OUTCOMES
# ==========================================

def calculate_signal_outcomes(df, signals):

    results = []

    total_rows = len(df)

    for _, signal in signals.iterrows():

        signal_index = int(signal["signal_index"])

        entry_price = signal["entry_price"]

        signal_atr = signal["atr_at_signal"]

        direction = signal["direction"]

        if (
            not np.isfinite(entry_price) or
            not np.isfinite(signal_atr) or
            signal_atr <= 0
        ):
            continue

        for horizon_name, horizon_bars in HORIZONS.items():

            future_end = signal_index + horizon_bars

            # Require the complete future observation window.
            if future_end >= total_rows:
                continue

            # Start with the candle AFTER the signal candle.
            future = df.iloc[
                signal_index + 1: future_end + 1
            ]

            if len(future) != horizon_bars:
                continue

            future_close = future.iloc[-1]["close"]

            # ==================================
            # BULLISH SIGNAL
            # ==================================

            if direction == "Bullish":

                favourable_excursion = (
                    future["high"].max() - entry_price
                )

                adverse_excursion = (
                    entry_price - future["low"].min()
                )

                forward_return = (
                    future_close - entry_price
                )

            # ==================================
            # BEARISH SIGNAL
            # ==================================

            elif direction == "Bearish":

                favourable_excursion = (
                    entry_price - future["low"].min()
                )

                adverse_excursion = (
                    future["high"].max() - entry_price
                )

                forward_return = (
                    entry_price - future_close
                )

            else:

                continue

            results.append({

                "signal_type": signal["signal_type"],

                "zone_id": signal["zone_id"],

                "zone_type": signal["zone_type"],

                "direction": direction,

                "market_structure": signal["market_structure"],

                "signal_time": signal["signal_time"],

                "entry_price": entry_price,

                "atr_at_signal": signal_atr,

                "horizon": horizon_name,

                "horizon_bars": horizon_bars,

                "future_close": future_close,

                "forward_return": forward_return,

                "forward_return_atr": (
                    forward_return / signal_atr
                ),

                "mfe": favourable_excursion,

                "mfe_atr": (
                    favourable_excursion / signal_atr
                ),

                "mae": adverse_excursion,

                "mae_atr": (
                    adverse_excursion / signal_atr
                )

            })

    return pd.DataFrame(results)


# ==========================================
# GENERATE SUMMARY STATISTICS
# ==========================================

def generate_summary(results):

    if results.empty:

        return pd.DataFrame()

    summary = (

        results.groupby(
            [
                "signal_type",
                "direction",
                "market_structure",
                "horizon"
            ],
            dropna=False
        )

        .agg(

            total_signals=("forward_return_atr", "count"),

            average_return_atr=("forward_return_atr", "mean"),

            median_return_atr=("forward_return_atr", "median"),

            positive_return_rate=(
                "forward_return_atr",
                lambda values: (
                    values.gt(0).mean() * 100
                )
            ),

            average_mfe_atr=("mfe_atr", "mean"),

            average_mae_atr=("mae_atr", "mean")

        )

        .reset_index()

    )

    return summary


# ==========================================
# DISPLAY RESULTS
# ==========================================

def display_results(signals, results, summary):

    print("\nHISTORICAL SIGNAL VALIDATION")

    print("=" * 70)

    print("Total detected signals:", len(signals))

    print("Evaluated signal observations:", len(results))

    if signals.empty:

        print("\nNo qualifying signals were detected.")

        return

    # ======================================
    # SIGNAL COUNTS
    # ======================================

    print("\nSIGNAL COUNTS BY MARKET STRUCTURE")

    print("=" * 90)

    print(

        signals.groupby(
            [
                "signal_type",
                "direction",
                "market_structure"
            ],
            dropna=False
        )

        .size()

        .to_string()

    )

    if results.empty:

        print("\nNo signals had complete future observation windows.")

        return

    # ======================================
    # MARKET STRUCTURE DISTRIBUTION
    # ======================================

    print("\nMARKET STRUCTURE DISTRIBUTION AT SIGNAL TIME")

    print("=" * 70)

    print(
        signals["market_structure"]
        .value_counts(dropna=False)
        .to_string()
    )

    # ======================================
    # VALIDATION SUMMARY
    # ======================================

    print("\nMARKET REGIME VALIDATION SUMMARY")

    print("=" * 140)

    print(

        summary.to_string(

            index=False,

            float_format=lambda value: f"{value:.3f}"

        )

    )

    # ======================================
    # METRIC EXPLANATION
    # ======================================

    print("\nMETRIC EXPLANATION")

    print("=" * 70)

    print("Average Return ATR: Average directional price movement.")

    print("Median Return ATR: Middle value of directional returns.")

    print("Positive Return Rate: Percentage of positive directional returns.")

    print("Average MFE ATR: Average maximum favourable price movement.")

    print("Average MAE ATR: Average maximum adverse price movement.")

    print("\nIMPORTANT")

    print("=" * 70)

    print(
        "Market structure is recorded at the time of each signal."
    )

    print(
        "Future candles are used only to measure subsequent price behaviour."
    )

    print(
        "These are historical price measurements, "
        "not simulated trading profits."
    )


# ==========================================
# SAVE RESULTS
# ==========================================

def save_results(signals, results, summary):

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    signals.to_csv(
        OUTPUT_DIRECTORY / "detected_signals.csv",
        index=False
    )

    results.to_csv(
        EVENTS_FILE,
        index=False
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False
    )

    print("\nFILES SAVED")

    print("=" * 70)

    print(
        "Detected signals:",
        OUTPUT_DIRECTORY / "detected_signals.csv"
    )

    print(
        "Detailed outcomes:",
        EVENTS_FILE
    )

    print(
        "Market regime summary:",
        SUMMARY_FILE
    )


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    df = prepare_data()

    print("\nExtracting historical signals...")

    signals = extract_signals(df)

    print("Calculating future price movements...")

    results = calculate_signal_outcomes(
        df,
        signals
    )

    print("Generating market regime validation summary...")

    summary = generate_summary(results)

    display_results(
        signals,
        results,
        summary
    )

    save_results(
        signals,
        results,
        summary
    )

    print("\nATLAS market regime validation completed.")