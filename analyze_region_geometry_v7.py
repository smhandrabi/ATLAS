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
    OUTPUT_DIR / "region_expanded_states_v7.csv"
)

REVERSALS_FILE = (
    OUTPUT_DIR / "region_completed_reversals_v7.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR / "region_expansion_summary_v7.csv"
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

    numeric_columns = [
        "index",
        "lower",
        "upper",
        "middle",
        "width",
        "width_atr"
    ]

    for col in numeric_columns:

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
# EPISODE DETECTION
# ============================================================

def analyse_track(track_id, group):

    group = group.sort_values("index")

    rows = group.to_dict("records")

    episodes = []

    active = None

    row_lookup = {
        int(row["index"]): row
        for row in rows
    }

    def finish_episode(end_row, status, reversal_row=None):

        nonlocal active

        if active is None:
            return

        start_row = active["start_row"]

        start_index = int(start_row["index"])
        end_index = int(end_row["index"])

        # Count actual expanded observations.
        # The reversal candle itself is excluded.

        expanded_rows = [
            row for row in rows
            if (
                start_index <= int(row["index"]) <= end_index
                and (
                    status != "COMPLETED_REVERSAL"
                    or int(row["index"]) < int(reversal_row["index"])
                )
            )
        ]

        duration = len(expanded_rows)

        if duration == 0:
            duration = 1

        reversal_index = (
            int(reversal_row["index"])
            if reversal_row is not None
            else np.nan
        )

        record = {

            "track_id": track_id,

            "start_index": start_index,
            "end_index": end_index,

            "start_time": start_row["time"],
            "end_time": end_row["time"],

            "duration_candles": duration,

            "episode_status": status,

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

            "reversal_index": reversal_index,

            "reversal_delay_candles": (
                reversal_index - start_index
                if reversal_row is not None
                else np.nan
            ),

            "track_last_index": int(rows[-1]["index"])

        }

        # ----------------------------------------------------
        # FUTURE BOUNDARY RETENTION
        # ----------------------------------------------------

        for horizon in PERSISTENCE_HORIZONS:

            target_index = start_index + horizon

            future = row_lookup.get(target_index)

            observable_col = f"observable_{horizon}"
            retained_col = f"retained_{horizon}"

            if future is None:

                record[observable_col] = False
                record[retained_col] = np.nan

                continue

            lower_retained = (
                future["lower"] <
                active["baseline_lower"] - PRICE_TOLERANCE
            )

            upper_retained = (
                future["upper"] >
                active["baseline_upper"] + PRICE_TOLERANCE
            )

            record[observable_col] = True

            record[retained_col] = (
                lower_retained or upper_retained
            )

        episodes.append(record)

        active = None

    # ========================================================
    # PROCESS CONSECUTIVE OBSERVATIONS
    # ========================================================

    for i in range(1, len(rows)):

        previous = rows[i - 1]
        current = rows[i]

        previous_index = int(previous["index"])
        current_index = int(current["index"])

        index_gap = current_index - previous_index

        # ----------------------------------------------------
        # MISSING OBSERVATION
        # ----------------------------------------------------

        if index_gap != 1:

            if active is not None:

                finish_episode(
                    previous,
                    status="GAP_CENSORED"
                )

            # Do not compare current with previous.
            # Current becomes the baseline for the next
            # consecutive observation.

            continue

        # ----------------------------------------------------
        # NO ACTIVE EPISODE: LOOK FOR EXPANSION
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # ACTIVE EPISODE: CHECK COMPLETE REVERSAL
        # ----------------------------------------------------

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
                previous,
                status="COMPLETED_REVERSAL",
                reversal_row=current
            )

            continue

        # ----------------------------------------------------
        # EXPANSION STATE CONTINUES
        # ----------------------------------------------------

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

    # ========================================================
    # TRACK END
    # ========================================================

    if active is not None:

        finish_episode(
            rows[-1],
            status="TRACK_END_CENSORED"
        )

    return episodes


# ============================================================
# PROCESS ALL TRACKS
# ============================================================

def build_episodes(df):

    print("\nTracking expanded states...")

    all_episodes = []

    total_tracks = df["track_id"].nunique()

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
                f"{total_tracks:,} tracks"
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

    for status, group in episodes.groupby("episode_status"):

        records.append({

            "episode_status": status,

            "episodes": len(group),

            "average_duration": (
                group["duration_candles"].mean()
            ),

            "median_duration": (
                group["duration_candles"].median()
            ),

            "maximum_duration": (
                group["duration_candles"].max()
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
# EXPORT COMPLETED REVERSALS
# ============================================================

def export_reversals(episodes):

    reversals = episodes[
        episodes["episode_status"] == "COMPLETED_REVERSAL"
    ].copy()

    reversals = reversals.sort_values(
        "reversal_delay_candles",
        ascending=False
    )

    reversals.to_csv(
        REVERSALS_FILE,
        index=False
    )

    return reversals


# ============================================================
# REPORT
# ============================================================

def print_report(episodes, summary, reversals):

    print("\n" + "=" * 75)
    print("V7 EXPANDED REGION STATE ANALYSIS")
    print("=" * 75)

    if episodes.empty:

        print("No expansion episodes detected.")
        return

    print("\n1. EPISODE CLASSIFICATION")

    print(
        episodes["episode_status"]
        .value_counts()
        .to_string()
    )

    print("\n2. ALL EXPANDED STATE DURATIONS")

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

    print("\n3. COMPLETED REVERSALS")

    print("Completed reversals:", len(reversals))

    if len(reversals):

        print("\nReversal duration distribution:")

        print(
            reversals[
                "duration_candles"
            ].describe().round(2).to_string()
        )

    print("\n4. EXPANSION PERSISTENCE")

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

    print("\n5. EXPANSION EVENTS PER EPISODE")

    print(
        episodes[
            "expansion_events"
        ].describe().round(2).to_string()
    )

    print("\n6. COMPLETED REVERSAL DETAILS")

    if len(reversals):

        columns = [
            "track_id",
            "start_index",
            "reversal_index",
            "duration_candles",
            "maximum_lower_expansion",
            "maximum_upper_expansion"
        ]

        print(
            reversals[columns]
            .head(20)
            .to_string(index=False)
        )

    print("\nOUTPUT FILES")

    print(EPISODES_FILE)
    print(REVERSALS_FILE)
    print(SUMMARY_FILE)

    print("\nV7 ANALYSIS COMPLETE.")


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

    reversals = export_reversals(episodes)

    print_report(
        episodes,
        summary,
        reversals
    )


if __name__ == "__main__":
    main()