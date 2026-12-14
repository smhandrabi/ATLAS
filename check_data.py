import pandas as pd
from pathlib import Path

DATA_FOLDER = Path("data/raw")

for timeframe in ["H1", "M15", "M5"]:

    file_path = DATA_FOLDER / f"XAUUSD_{timeframe}.csv"

    df = pd.read_csv(file_path)

    df["time"] = pd.to_datetime(df["time"], utc=True)

    print(f"\n{'=' * 40}")
    print(f"TIMEFRAME: {timeframe}")
    print(f"{'=' * 40}")

    print("Total candles:", len(df))
    print("First candle:", df["time"].min())
    print("Last candle:", df["time"].max())

    print("Duplicate timestamps:", df["time"].duplicated().sum())

    print("Missing values:")
    print(df.isnull().sum())

    print("Chronologically sorted:", df["time"].is_monotonic_increasing)

    print("Invalid OHLC candles:", (
        (df["high"] < df["low"]) |
        (df["high"] < df["open"]) |
        (df["high"] < df["close"]) |
        (df["low"] > df["open"]) |
        (df["low"] > df["close"])
    ).sum())