from pathlib import Path

import pandas as pd
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "data/processed/persistent_region_history_v3.csv"
)

OUTPUT_DIR = Path("data/processed")

EPISODES_FILE = (
    OUTPUT_DIR / "region_expanded_states_v6.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR / "region_expanded_state_summary_v6.csv"
)

PRICE_TOLERANCE = 0.01

PERSISTENCE_HORIZONS = [1, 3, 6, 12, 24, 48]


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("Loading persistent region history...")

    df = pd.read_csv(INPUT_FILE)

    required = [
        "index",
        "time",
        "track_id",
        "lower",
        "upper",
        "middle",
        "width",
        "width_atr"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    for col in [
        "index",
        "lower",
        "upper",
        "middle",
        "width",
        "width_atr"
    ]:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(
        subset=[
            "index",
            "track_id",
            "lower",
            "upper"
        ]
    )

    df = df.sort_values(
        ["track_id", "index"]
    ).reset_index(drop=True)

    print("Observations:", len(df))
    print("Persistent tracks:", df["track_id"].nunique())

    return df


# ============================================================
# EXPANSION STATE ANALYSIS
# ============================================================

def analyse_track(track_id, group):

    group = group.sort_values("index")

    rows = list(
        group.to_dict("records")
    )

    episodes = []

    active = None

    def finish_episode(end_row, reversed_state):

        nonlocal active

        if active is None:
            return

        start_row = active["start_row"]

        start_index = int(start_row["index"])
        end_index = int(end_row["index"])

        duration = end_index - start_index

        record = {

            "track_id": track_id,

            "start_index": start_index,
            "end_index": end_index,

            "start_time": start_row["time"],
            "end_time": end_row["time"],

            "duration_candles": duration,

            "baseline_lower": active["baseline_lower"],
            "baseline_upper": active["baseline_upper"],

            "maximum_lower": active["maximum_lower"],
            "maximum_upper": active["maximum_upper"],

            "maximum_lower_expansion": (
                active["baseline_lower"] -
                active["maximum_lower"]
            ),

            "maximum_upper_expansion": (
                active["maximum_upper"] -
                active["baseline_upper"]
            ),

            "lower_expanded": active["lower_expanded"],
            "upper_expanded": active["upper_expanded"],

            "expansion_events": active["expansion_events"],

            "reversed": reversed_state,

            "censored": not reversed_state,

            "track_last_index": int(
                rows[-1]["index"]
            )

        }

        # Measure the expanded state at future horizons.

        for horizon in PERSISTENCE_HORIZONS:

            target_index = start_index + horizon

            future = next(
                (
                    row for row in rows
                    if int(row["index"]) == target_index
                ),
                None
            )

            if future is None:

                record[f"observable_{horizon}"] = False
                record[f"retained_{horizon}"] = np.nan

                continue

            lower_retained = (
                future["lower"] <
                active["baseline_lower"] - PRICE_TOLERANCE
            )

            upper_retained = (
                future["upper"] >
                active["baseline_upper"] + PRICE_TOLERANCE
            )

            record[f"observable_{horizon}"] = True

            record[f"retained_{horizon}"] = (
                lower_retained or upper_retained
            )

        episodes.append(record)

        active = None

    for i in range(1, len(rows)):

        previous = rows[i - 1]
        current = rows[i]

        previous_index = int(previous["index"])
        current_index = int(current["index"])

        index_gap = current_index - previous_index

        # A missing candle breaks continuous observation.
        # Close any existing episode as censored.

        if index_gap != 1:

            if active is not None:
                finish_episode(
                    previous,
                    reversed_state=False
                )

        # If no episode is active, detect a new expansion.

        if active is None:

            lower_expanded = (
                current["lower"] <
                previous["lower"] - PRICE_TOLERANCE
            )

            upper_expanded = (
                current["upper"] >
                previous["upper"] + PRICE_TOLERANCE
            )

            if lower_expanded or upper_expanded:

                active = {

                    "start_row": current,

                    "baseline_lower": previous["lower"],
                    "baseline_upper": previous["upper"],

                    "maximum_lower": current["lower"],
                    "maximum_upper": current["upper"],

                    "lower_expanded": lower_expanded,
                    "upper_expanded": upper_expanded,

                    "expansion_events": 1

                }

            continue

        # An episode is active.
        # Check whether the region has fully returned
        # inside its original boundaries.

        lower_returned = (
            current["lower"] >=
            active["baseline_lower"] - PRICE_TOLERANCE
        )

        upper_returned = (
            current["upper"] <=
            active["baseline_upper"] + PRICE_TOLERANCE
        )

        if lower_returned and upper_returned:

            finish_episode(
                current,
                reversed_state=True
            )

            continue

        # Expanded state remains active.
        # Record additional outward movements.

        lower_expanded = (
            current["lower"] <
            previous["lower"] - PRICE_TOLERANCE
        )

        upper_expanded = (
            current["upper"] >
            previous["upper"] + PRICE_TOLERANCE
        )

        if lower_expanded or upper_expanded:

            active["expansion_events"] += 1

        active["maximum_lower"] = min(
            active["maximum_lower"],
            current["lower"]
        )

        active["maximum_upper"] = max(
            active["maximum_upper"],
            current["upper"]
        )

        if current["lower"] < (
            active["baseline_lower"] - PRICE_TOLERANCE
        ):
            active["lower_expanded"] = True

        if current["upper"] > (
            active["baseline_upper"] + PRICE_TOLERANCE
        ):
            active["upper_expanded"] = True

    # Any episode still active at the end of the track
    # is right-censored: we do not know when it will reverse.

    if active is not None:

        finish_episode(
            rows[-1],
            reversed_state=False
        )

    return episodes


# ============================================================
# PROCESS ALL TRACKS
# ============================================================

def build_episodes(df):

    print("\nTracking expanded states...")

    all_episodes = []

    for count, (track_id, group) in enumerate(
        df.groupby("track_id"),
        start=1
    ):

        result = analyse_track(
            track_id,
            group
        )

        all_episodes.extend(result)

        if count % 500 == 0:

            print(
                f"Processed {count:,} / "
                f"{df['track_id'].nunique():,} tracks"
            )

    episodes = pd.DataFrame(all_episodes)

    episodes.to_csv(
        EPISODES_FILE,
        index=False
    )

    print(
        "\nTotal expanded states:",
        len(episodes)
    )

    return episodes


# ============================================================
# BUILD SUMMARY
# ============================================================

def build_summary(episodes):

    if episodes.empty:
        return pd.DataFrame()

    records = []

    for track_id, group in episodes.groupby("track_id"):

        records.append({

            "track_id": track_id,

            "expanded_states": len(group),

            "average_duration": (
                group["duration_candles"].mean()
            ),

            "median_duration": (
                group["duration_candles"].median()
            ),

            "maximum_duration": (
                group["duration_candles"].max()
            ),

            "reversed_states": int(
                group["reversed"].sum()
            ),

            "censored_states": int(
                group["censored"].sum()
            ),

            "average_expansion_events": (
                group["expansion_events"].mean()
            )

        })

    summary = pd.DataFrame(records)

    summary.to_csv(
        SUMMARY_FILE,
        index=False
    )

    return summary


# ============================================================
# REPORT
# ============================================================

def print_report(episodes, summary):

    print("\n" + "=" * 75)
    print("V6 EXPANDED REGION STATE ANALYSIS")
    print("=" * 75)

    if episodes.empty:

        print("No expansion episodes detected.")
        return

    print("\n1. EXPANDED STATES")

    print(
        "Total episodes:",
        len(episodes)
    )

    print(
        "Distinct tracks:",
        episodes["track_id"].nunique()
    )

    print(
        "\nDuration distribution:"
    )

    print(
        episodes["duration_candles"]
        .describe(
            percentiles=[
                0.10,
                0.25,
                0.50,
                0.75,
                0.90,
                0.95,
                0.99
            ]
        ).round(2).to_string()
    )

    print("\n2. REVERSALS")

    print(
        "Reversed:",
        int(episodes["reversed"].sum())
    )

    print(
        "Censored:",
        int(episodes["censored"].sum())
    )

    reversed_data = episodes[
        episodes["reversed"]
    ]

    if len(reversed_data):

        print(
            "\nReversed episode duration:"
        )

        print(
            reversed_data[
                "duration_candles"
            ].describe().round(2).to_string()
        )

    print("\n3. EXPANSION PERSISTENCE")

    for horizon in PERSISTENCE_HORIZONS:

        observable_col = f"observable_{horizon}"
        retained_col = f"retained_{horizon}"

        valid = episodes[
            episodes[observable_col]
        ]

        if valid.empty:
            continue

        retained = valid[
            retained_col
        ].astype(bool)

        percentage = retained.mean() * 100

        print(
            f"After {horizon:2} candles: "
            f"{retained.sum():5} / {len(valid):5} "
            f"({percentage:.2f}%) retained"
        )

    print("\n4. EXPANSION EVENTS PER STATE")

    print(
        episodes[
            "expansion_events"
        ].describe().round(2).to_string()
    )

    print("\nOUTPUT FILES")

    print(EPISODES_FILE)
    print(SUMMARY_FILE)

    print("\nV6 ANALYSIS COMPLETE.")


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_data()

    episodes = build_episodes(df)

    summary = build_summary(episodes)

    print_report(
        episodes,
        summary
    )


if __name__ == "__main__":
    main()