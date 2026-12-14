import MetaTrader5 as mt5
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone, timedelta


# ==========================================
# CONFIGURATION
# ==========================================

SYMBOL = "XAUUSD"

START_DATE = datetime(2025, 1, 1, tzinfo=timezone.utc)
END_DATE = datetime.now(timezone.utc)

BATCH_DAYS = 30

DATA_FOLDER = Path("data/raw")
DATA_FOLDER.mkdir(parents=True, exist_ok=True)


# Timeframe and candle duration
TIMEFRAMES = {
    "H1": (mt5.TIMEFRAME_H1, timedelta(hours=1)),
    "M15": (mt5.TIMEFRAME_M15, timedelta(minutes=15)),
    "M5": (mt5.TIMEFRAME_M5, timedelta(minutes=5))
}


# ==========================================
# DATA COLLECTION FUNCTION
# ==========================================

def collect_timeframe_data(timeframe, duration):

    all_data = []

    current_start = START_DATE

    while current_start < END_DATE:

        current_end = min(
            current_start + timedelta(days=BATCH_DAYS),
            END_DATE
        )

        rates = mt5.copy_rates_range(
            SYMBOL,
            timeframe,
            current_start,
            current_end
        )

        if rates is None:
            raise RuntimeError(
                f"MT5 error: {mt5.last_error()}"
            )

        if len(rates) > 0:

            batch_df = pd.DataFrame(rates)

            all_data.append(batch_df)

        current_start = current_end

    if not all_data:
        return pd.DataFrame()

    # Combine all batches
    df = pd.concat(all_data, ignore_index=True)

    # Convert timestamps to UTC
    df["time"] = pd.to_datetime(
        df["time"],
        unit="s",
        utc=True
    )

    # Remove duplicate candles
    df = df.drop_duplicates(subset="time")

    # Keep candles within the requested date range
    # and exclude unfinished candles
    df = df[
        (df["time"] >= START_DATE) &
        (df["time"] + duration <= END_DATE)
    ]

    # Sort chronologically
    df = df.sort_values("time").reset_index(drop=True)

    return df


# ==========================================
# MAIN COLLECTION FUNCTION
# ==========================================

def collect_data():

    if not mt5.initialize():

        print("MT5 connection failed:", mt5.last_error())

        return

    try:

        if not mt5.symbol_select(SYMBOL, True):

            print("Symbol selection failed:", mt5.last_error())

            return

        for name, (timeframe, duration) in TIMEFRAMES.items():

            print(f"\nCollecting {name} data in batches...")

            try:

                df = collect_timeframe_data(
                    timeframe,
                    duration
                )

                if df.empty:

                    print("No data retrieved.")

                    continue

                file_path = DATA_FOLDER / f"XAUUSD_{name}.csv"

                df.to_csv(file_path, index=False)

                print(f"Saved {len(df)} candles.")

                print(f"First candle: {df['time'].min()}")

                print(f"Last candle: {df['time'].max()}")

                print(f"File: {file_path}")

            except RuntimeError as error:

                print(f"Collection failed for {name}: {error}")

    finally:

        mt5.shutdown()


# ==========================================
# PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":

    collect_data()