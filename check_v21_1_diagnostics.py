from pathlib import Path
import pandas as pd
import numpy as np


BASE_DIR = Path("data/processed/v21/v21_1/features")

FILES = {
    "M5": "XAUUSD_M5_candlestick_features.csv",
    "M15": "XAUUSD_M15_candlestick_features.csv",
    "H1": "XAUUSD_H1_candlestick_features.csv",
}


for timeframe, filename in FILES.items():

    print("\n" + "=" * 70)
    print(f"V21.1 DIAGNOSTICS: {timeframe}")
    print("=" * 70)

    df = pd.read_csv(BASE_DIR / filename)

    # --------------------------------------------------------
    # SPREAD DIAGNOSTICS
    # --------------------------------------------------------

    print("\nSPREAD")

    print(
        df["spread"].describe(
            percentiles=[0.50, 0.90, 0.95, 0.99]
        )
    )

    print("\nLargest spread observations:")

    columns = [
        "time",
        "spread",
        "spread_median_previous",
        "spread_mad_previous",
        "spread_anomaly",
    ]

    largest = df.nlargest(10, "spread")

    print(largest[columns].to_string(index=False))

    # Reconstruct the anomaly threshold.
    threshold = (
        df["spread_median_previous"]
        + 6 * 1.4826 * df["spread_mad_previous"]
    )

    print("\nSpread threshold diagnostics:")

    print(
        "Available thresholds:",
        int(threshold.notna().sum())
    )

    print(
        "Observations exceeding threshold:",
        int((df["spread"] > threshold).sum())
    )

    print(
        "Maximum spread:",
        df["spread"].max()
    )

    print(
        "Maximum available threshold:",
        threshold.max()
    )

    # --------------------------------------------------------
    # SEQUENCE DIAGNOSTICS
    # --------------------------------------------------------

    print("\nSEQUENCE FEATURES")

    for length in [2, 3, 5]:

        column = f"alternating_candles_{length}"

        print(
            column,
            "positive observations:",
            int(df[column].sum())
        )

    # --------------------------------------------------------
    # ZERO-RANGE DIAGNOSTICS
    # --------------------------------------------------------

    print("\nZERO-RANGE")

    zero_range = df[df["zero_range"] == 1]

    print(
        "Zero-range observations:",
        len(zero_range)
    )

    print(
        "Zero-range ratios all NaN:",
        bool(
            zero_range["body_ratio"].isna().all()
        )
    )

print("\nDIAGNOSTICS COMPLETE")