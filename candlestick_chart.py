import pandas as pd
import mplfinance as mpf

from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

DATA_FILE = Path("data/raw/XAUUSD_M5.csv")

DAYS_TO_DISPLAY = 3


# ==========================================
# LOAD DATA
# ==========================================

def load_data():

    df = pd.read_csv(DATA_FILE)

    df["time"] = pd.to_datetime(df["time"], utc=True)

    df = df.set_index("time")

    return df


# ==========================================
# PLOT CANDLESTICK CHART
# ==========================================

def plot_candlestick():

    df = load_data()

    # Select the most recent three days
    latest_time = df.index.max()

    start_time = latest_time - pd.Timedelta(days=DAYS_TO_DISPLAY)

    df = df[df.index >= start_time]

    # Prepare columns for mplfinance
    df = df.rename(columns={
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "tick_volume": "Volume"
    })

    print("Candles displayed:", len(df))
    print("Starting time:", df.index.min())
    print("Ending time:", df.index.max())

    # Plot chart
    mpf.plot(
        df,
        type="candle",
        style="yahoo",
        title="XAUUSD - M5 Candlestick Chart",
        ylabel="Price (USD)",
        figsize=(16, 8),
        volume=False,
        show_nontrading=False
    )


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    plot_candlestick()