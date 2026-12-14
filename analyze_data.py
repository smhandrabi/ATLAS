import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# Data directory
DATA_FOLDER = Path("data/raw")


def load_data(timeframe):

    file_path = DATA_FOLDER / f"XAUUSD_{timeframe}.csv"

    df = pd.read_csv(file_path)

    df["time"] = pd.to_datetime(df["time"], utc=True)

    return df


def plot_price(timeframe):

    df = load_data(timeframe)

    plt.figure(figsize=(14, 6))

    plt.plot(df["time"], df["close"], linewidth=0.7)

    plt.title(f"XAUUSD Historical Price - {timeframe}")

    plt.xlabel("Date")

    plt.ylabel("Price (USD)")

    plt.grid(True)

    plt.tight_layout()

    plt.show()


if __name__ == "__main__":

    for timeframe in ["H1", "M15", "M5"]:

        print(f"Plotting {timeframe} data...")

        plot_price(timeframe)