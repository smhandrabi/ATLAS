from pathlib import Path
import json

import numpy as np
import pandas as pd

import validate_signals as validation


# ============================================================
# CONFIGURATION
# ============================================================

DEVELOPMENT_RATIO = 0.70

ATR_COLUMN = "atr_14"

OUTPUT_DIR = Path("data/processed/v19")

DEVELOPMENT_FILE = OUTPUT_DIR / "development_market_v19.csv"
VALIDATION_FILE = OUTPUT_DIR / "validation_market_v19.csv"
MANIFEST_FILE = OUTPUT_DIR / "v19_split_manifest.json"


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("ATLAS V19 - CHRONOLOGICAL DATA PREPARATION")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. Prepare historical market data
    # --------------------------------------------------------

    print("\nPreparing historical market data...")

    df = validation.prepare_data()

    if df is None or df.empty:
        raise ValueError("Prepared market dataframe is empty.")

    df = df.copy().reset_index(drop=True)

    print(f"Total candles: {len(df):,}")

    # --------------------------------------------------------
    # 2. Validate required columns
    # --------------------------------------------------------

    required_columns = [
        "time",
        "close",
        ATR_COLUMN
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["time"] = pd.to_datetime(
        df["time"],
        utc=True,
        errors="coerce"
    )

    if df["time"].isna().any():
        raise ValueError("Invalid timestamps found.")

    if not df["time"].is_monotonic_increasing:
        raise ValueError(
            "Market timestamps are not chronological."
        )

    if df["time"].duplicated().any():
        raise ValueError(
            "Duplicate market timestamps found."
        )

    # --------------------------------------------------------
    # 3. Establish chronological split
    # --------------------------------------------------------

    total_candles = len(df)

    split_index = int(
        total_candles * DEVELOPMENT_RATIO
    )

    development = df.iloc[:split_index].copy()
    validation_set = df.iloc[split_index:].copy()

    if development.empty or validation_set.empty:
        raise ValueError(
            "Invalid development/validation split."
        )

    development_start = development["time"].iloc[0]
    development_end = development["time"].iloc[-1]

    validation_start = validation_set["time"].iloc[0]
    validation_end = validation_set["time"].iloc[-1]

    # --------------------------------------------------------
    # 4. Calculate volatility thresholds using development only
    # --------------------------------------------------------

    print("\nCalculating development volatility thresholds...")

    development_atr = pd.to_numeric(
        development[ATR_COLUMN],
        errors="coerce"
    )

    development_atr = development_atr[
        np.isfinite(development_atr)
        & (development_atr > 0)
    ]

    if len(development_atr) < 100:
        raise ValueError(
            "Insufficient valid development ATR observations."
        )

    volatility_thresholds = (
        development_atr.quantile(
            [0.25, 0.50, 0.75]
        ).tolist()
    )

    q25, q50, q75 = volatility_thresholds

    # --------------------------------------------------------
    # 5. Save development and validation datasets
    # --------------------------------------------------------

    print("\nSaving chronological datasets...")

    development.to_csv(
        DEVELOPMENT_FILE,
        index=False
    )

    validation_set.to_csv(
        VALIDATION_FILE,
        index=False
    )

    # --------------------------------------------------------
    # 6. Create split manifest
    # --------------------------------------------------------

    manifest = {
        "project": "ATLAS V19",

        "split_method": "Chronological",

        "development_ratio": DEVELOPMENT_RATIO,

        "validation_ratio": 1 - DEVELOPMENT_RATIO,

        "total_candles": int(total_candles),

        "development": {
            "candles": int(len(development)),
            "start": str(development_start),
            "end": str(development_end)
        },

        "validation": {
            "candles": int(len(validation_set)),
            "start": str(validation_start),
            "end": str(validation_end)
        },

        "volatility_thresholds": {
            "method": "Development ATR quartiles",
            "atr_column": ATR_COLUMN,
            "q25": float(q25),
            "q50": float(q50),
            "q75": float(q75)
        },

        "locked_region_parameters": {
            "proximity_threshold_atr": 0.25,
            "maximum_region_width_atr": 1.0,
            "minimum_zones": 2
        }
    }

    with open(
        MANIFEST_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # 7. Display results
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("V19 CHRONOLOGICAL SPLIT")
    print("=" * 75)

    print("\nDEVELOPMENT DATA")
    print("-" * 75)

    print(f"Candles: {len(development):,}")
    print(f"Start:   {development_start}")
    print(f"End:     {development_end}")

    print("\nVALIDATION DATA")
    print("-" * 75)

    print(f"Candles: {len(validation_set):,}")
    print(f"Start:   {validation_start}")
    print(f"End:     {validation_end}")

    print("\nDEVELOPMENT VOLATILITY THRESHOLDS")
    print("-" * 75)

    print(f"Q25: {q25:.6f}")
    print(f"Q50: {q50:.6f}")
    print(f"Q75: {q75:.6f}")

    print("\nOUTPUT FILES")
    print("-" * 75)

    print(DEVELOPMENT_FILE)
    print(VALIDATION_FILE)
    print(MANIFEST_FILE)

    print("\nV19 DATA PREPARATION COMPLETED.")

    print("=" * 75)


if __name__ == "__main__":
    main()