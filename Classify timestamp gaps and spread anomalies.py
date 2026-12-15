from pathlib import Path
import pandas as pd

FILES = {
    "M5": ("data/raw/XAUUSD_M5.csv", 5),
    "M15": ("data/raw/XAUUSD_M15.csv", 15),
    "H1": ("data/raw/XAUUSD_H1.csv", 60),
}

for name, (path, timeframe) in FILES.items():
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"], utc=True)

    print("\n" + "=" * 75)
    print(f"{name} GAP AND SPREAD ANALYSIS")
    print("=" * 75)

    gaps = df["time"].diff().dt.total_seconds() / 60

    gap_df = pd.DataFrame({
        "previous_time": df["time"].shift(1),
        "current_time": df["time"],
        "gap_minutes": gaps,
    })

    abnormal = gap_df[gaps > timeframe].copy()

    abnormal["missing_expected_bars"] = (
        abnormal["gap_minutes"] // timeframe
    ) - 1

    print("\nTotal intervals:", gaps.notna().sum())
    print("Normal intervals:", (gaps == timeframe).sum())
    print("Long intervals:", len(abnormal))
    print(
        "Off-grid intervals:",
        (gaps.dropna() % timeframe != 0).sum()
    )

    print("\nLargest 15 gaps:")
    print(
        abnormal.sort_values(
            "gap_minutes", ascending=False
        ).head(15).to_string(index=False)
    )

    print("\nSpread statistics:")
    print(df["spread"].describe(
        percentiles=[0.50, 0.90, 0.95, 0.99]
    ).to_string())

    print("\nHighest spread observations:")
    print(
        df.nlargest(10, "spread")[
            ["time", "open", "high", "low", "close",
             "tick_volume", "spread"]
        ].to_string(index=False)
    )

    print("\nZero-range candle summary:")
    zero = df[df["high"] == df["low"]]

    print("Count:", len(zero))

    if len(zero):
        print("Date range:", zero["time"].min(), "to", zero["time"].max())
        print("Maximum spread:", zero["spread"].max())
        print("Maximum tick volume:", zero["tick_volume"].max())

print("\nGAP AND SPREAD AUDIT COMPLETE")