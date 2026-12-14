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

CORE_FILE = OUTPUT_DIR / "region_stable_core_v5.csv"
EPISODES_FILE = OUTPUT_DIR / "region_expansion_episodes_v5.csv"
SUMMARY_FILE = OUTPUT_DIR / "region_geometry_summary_v5.csv"

PRICE_TOLERANCE = 0.01

PERSISTENCE_HORIZONS = [1, 3, 6, 12]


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
    print("Tracks:", df["track_id"].nunique())

    return df


# ============================================================
# STABLE CORE ANALYSIS
# ============================================================

def analyse_stable_cores(df):

    print("\nAnalysing stable cores...")

    records = []

    for track_id, group in df.groupby("track_id"):

        group = group.sort_values("index")

        historical_lower = group["lower"].min()
        historical_upper = group["upper"].max()

        core_lower = group["lower"].max()
        core_upper = group["upper"].min()

        envelope_width = (
            historical_upper - historical_lower
        )

        core_exists = (
            core_lower <=
            core_upper + PRICE_TOLERANCE
        )

        if core_exists:

            core_width = max(
                0,
                core_upper - core_lower
            )

        else:
            core_width = 0

        if envelope_width > 0:

            core_envelope_ratio = (
                core_width / envelope_width
            )

        else:

            core_envelope_ratio = np.nan

        records.append({

            "track_id": track_id,

            "observations": len(group),

            "first_index": int(
                group["index"].iloc[0]
            ),

            "last_index": int(
                group["index"].iloc[-1]
            ),

            "historical_lower": historical_lower,
            "historical_upper": historical_upper,

            "historical_envelope_width": envelope_width,

            "core_exists": core_exists,

            "core_lower": (
                core_lower if core_exists else np.nan
            ),

            "core_upper": (
                core_upper if core_exists else np.nan
            ),

            "core_width": (
                core_width if core_exists else np.nan
            ),

            "core_envelope_ratio": (
                core_envelope_ratio
            ),

            "average_width": group["width"].mean(),

            "average_width_atr": group["width_atr"].mean(),

            "maximum_width_atr": group["width_atr"].max()

        })

    result = pd.DataFrame(records)

    result.to_csv(
        CORE_FILE,
        index=False
    )

    return result


# ============================================================
# BUILD TRANSITIONS
# ============================================================

def build_transitions(group):

    rows = list(
        group.sort_values("index").to_dict("records")
    )

    transitions = []

    for i in range(1, len(rows)):

        previous = rows[i - 1]
        current = rows[i]

        lower_change = (
            current["lower"] - previous["lower"]
        )

        upper_change = (
            current["upper"] - previous["upper"]
        )

        lower_expanded = (
            lower_change < -PRICE_TOLERANCE
        )

        upper_expanded = (
            upper_change > PRICE_TOLERANCE
        )

        lower_contracted = (
            lower_change > PRICE_TOLERANCE
        )

        upper_contracted = (
            upper_change < -PRICE_TOLERANCE
        )

        if lower_expanded or upper_expanded:

            if lower_contracted or upper_contracted:
                category = "Reshape"
            else:
                category = "Expansion"

        elif lower_contracted or upper_contracted:

            category = "Contraction"

        else:

            category = "Unchanged"

        transitions.append({

            "previous": previous,
            "current": current,

            "previous_index": int(
                previous["index"]
            ),

            "current_index": int(
                current["index"]
            ),

            "index_gap": int(
                current["index"] -
                previous["index"]
            ),

            "category": category,

            "lower_expanded": lower_expanded,
            "upper_expanded": upper_expanded

        })

    return transitions


# ============================================================
# GROUP CONTINUOUS EXPANSION EPISODES
# ============================================================

def find_expansion_episodes(df):

    print("\nGrouping expansion episodes...")

    episodes = []

    for track_id, group in df.groupby("track_id"):

        transitions = build_transitions(group)

        active_episode = []

        def save_episode(episode):

            if not episode:
                return

            first = episode[0]
            last = episode[-1]

            baseline = first["previous"]
            expanded = last["current"]

            baseline_lower = baseline["lower"]
            baseline_upper = baseline["upper"]

            max_lower = min(
                item["current"]["lower"]
                for item in episode
            )

            max_upper = max(
                item["current"]["upper"]
                for item in episode
            )

            episode_start = first["current_index"]
            episode_end = last["current_index"]

            # Search for the first subsequent return
            # completely inside the original boundaries.

            all_rows = list(
                group.sort_values("index").to_dict("records")
            )

            reversal_index = None

            for row in all_rows:

                if row["index"] <= episode_end:
                    continue

                lower_returned = (
                    row["lower"] >=
                    baseline_lower - PRICE_TOLERANCE
                )

                upper_returned = (
                    row["upper"] <=
                    baseline_upper + PRICE_TOLERANCE
                )

                if lower_returned and upper_returned:

                    reversal_index = int(row["index"])
                    break

            if reversal_index is not None:

                reversal_delay = (
                    reversal_index - episode_end
                )

                reversed_status = True

            else:

                reversal_delay = np.nan
                reversed_status = False

            episode_record = {

                "track_id": track_id,

                "episode_start_index": episode_start,
                "episode_end_index": episode_end,

                "expansion_transition_count": len(episode),

                "episode_duration_candles": (
                    episode_end - episode_start + 1
                ),

                "baseline_lower": baseline_lower,
                "baseline_upper": baseline_upper,

                "maximum_expanded_lower": max_lower,
                "maximum_expanded_upper": max_upper,

                "maximum_lower_expansion": (
                    baseline_lower - max_lower
                ),

                "maximum_upper_expansion": (
                    max_upper - baseline_upper
                ),

                "maximum_envelope_width": (
                    max_upper - min(
                        baseline_lower,
                        max_lower
                    )
                    if max_upper >= baseline_lower
                    else baseline_upper - max_lower
                ),

                "reversed": reversed_status,

                "reversal_index": reversal_index,

                "reversal_delay_after_episode": reversal_delay,

                "track_last_index": int(
                    group["index"].max()
                )

            }

            # Measure whether the expanded boundaries
            # remain present at selected future horizons.

            for horizon in PERSISTENCE_HORIZONS:

                target_index = (
                    episode_end + horizon
                )

                future = group[
                    group["index"] == target_index
                ]

                if future.empty:

                    episode_record[
                        f"observable_at_{horizon}"
                    ] = False

                    episode_record[
                        f"retained_at_{horizon}"
                    ] = np.nan

                    continue

                future_row = future.iloc[0]

                lower_retained = (
                    future_row["lower"] <
                    baseline_lower - PRICE_TOLERANCE
                )

                upper_retained = (
                    future_row["upper"] >
                    baseline_upper + PRICE_TOLERANCE
                )

                episode_record[
                    f"observable_at_{horizon}"
                ] = True

                episode_record[
                    f"retained_at_{horizon}"
                ] = (
                    lower_retained or upper_retained
                )

            episodes.append(episode_record)

        for transition in transitions:

            if transition["category"] == "Expansion":

                if active_episode:

                    previous = active_episode[-1]

                    if (
                        transition["current_index"] -
                        previous["current_index"]
                    ) == 1:

                        active_episode.append(transition)

                    else:

                        save_episode(active_episode)

                        active_episode = [transition]

                else:

                    active_episode = [transition]

            else:

                if active_episode:

                    save_episode(active_episode)
                    active_episode = []

        if active_episode:
            save_episode(active_episode)

    result = pd.DataFrame(episodes)

    result.to_csv(
        EPISODES_FILE,
        index=False
    )

    return result


# ============================================================
# REPORT
# ============================================================

def print_report(core, episodes):

    print("\n" + "=" * 75)
    print("V5 REGION GEOMETRY ANALYSIS")
    print("=" * 75)

    print("\n1. STABLE CORE QUALITY")

    print(
        "Tracks with stable core:",
        int(core["core_exists"].sum())
    )

    print(
        "Tracks without stable core:",
        int((~core["core_exists"]).sum())
    )

    print("\nCORE / HISTORICAL ENVELOPE RATIO")

    print(
        core["core_envelope_ratio"]
        .describe(
            percentiles=[
                0.10,
                0.25,
                0.50,
                0.75,
                0.90,
                0.95
            ]
        ).round(3).to_string()
    )

    print("\n2. EXPANSION EPISODES")

    print(
        "Total distinct episodes:",
        len(episodes)
    )

    if len(episodes):

        print(
            "\nExpansion episode duration:"
        )

        print(
            episodes[
                "episode_duration_candles"
            ].describe().round(2).to_string()
        )

        print(
            "\nEpisodes reversed:",
            int(episodes["reversed"].sum())
        )

        print(
            "Episodes not reversed before track end:",
            int((~episodes["reversed"]).sum())
        )

        print(
            "\nReversal delay:"
        )

        print(
            episodes.loc[
                episodes["reversed"],
                "reversal_delay_after_episode"
            ].describe().round(2).to_string()
        )

        print(
            "\n3. EXPANSION PERSISTENCE"
        )

        for horizon in PERSISTENCE_HORIZONS:

            observable_col = (
                f"observable_at_{horizon}"
            )

            retained_col = (
                f"retained_at_{horizon}"
            )

            valid = episodes[
                episodes[observable_col]
            ]

            if len(valid):

                retained = valid[
                    retained_col
                ].astype(bool)

                percentage = (
                    retained.mean() * 100
                )

                print(
                    f"After {horizon:2} candles: "
                    f"{retained.sum():4} / {len(valid):4} "
                    f"({percentage:.2f}%) retained"
                )

    print("\nOUTPUT FILES")

    print(CORE_FILE)
    print(EPISODES_FILE)

    print("\nV5 ANALYSIS COMPLETE.")


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_data()

    core = analyse_stable_cores(df)

    episodes = find_expansion_episodes(df)

    print_report(
        core,
        episodes
    )


if __name__ == "__main__":
    main()