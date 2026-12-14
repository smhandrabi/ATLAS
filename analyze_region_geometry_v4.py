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

TRANSITIONS_FILE = OUTPUT_DIR / "region_geometry_transitions_v4.csv"
EXPANSIONS_FILE = OUTPUT_DIR / "region_expansion_episodes_v4.csv"
TRACKS_FILE = OUTPUT_DIR / "region_geometry_summary_v4.csv"

PRICE_TOLERANCE = 0.01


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

    numeric = [
        "index",
        "lower",
        "upper",
        "middle",
        "width",
        "width_atr"
    ]

    for col in numeric:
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
# CLASSIFY GEOMETRY TRANSITIONS
# ============================================================

def classify_transition(previous, current):

    lower_change = (
        current["lower"] - previous["lower"]
    )

    upper_change = (
        current["upper"] - previous["upper"]
    )

    expands_lower = (
        lower_change < -PRICE_TOLERANCE
    )

    expands_upper = (
        upper_change > PRICE_TOLERANCE
    )

    contracts_lower = (
        lower_change > PRICE_TOLERANCE
    )

    contracts_upper = (
        upper_change < -PRICE_TOLERANCE
    )

    if expands_lower and expands_upper:
        category = "Expansion"

    elif contracts_lower and contracts_upper:
        category = "Contraction"

    elif expands_lower or expands_upper:

        if contracts_lower or contracts_upper:
            category = "Reshape"

        else:
            category = "Expansion"

    elif contracts_lower or contracts_upper:
        category = "Contraction"

    else:
        category = "Unchanged"

    return {
        "category": category,
        "lower_change": lower_change,
        "upper_change": upper_change,
        "width_change": (
            current["width"] - previous["width"]
        ),
        "middle_change": (
            current["middle"] - previous["middle"]
        )
    }


# ============================================================
# BUILD TRANSITION DATASET
# ============================================================

def build_transitions(df):

    print("\nAnalysing region geometry transitions...")

    records = []

    for track_id, group in df.groupby("track_id"):

        group = group.sort_values("index")

        rows = list(
            group.to_dict("records")
        )

        for i in range(1, len(rows)):

            previous = rows[i - 1]
            current = rows[i]

            changes = classify_transition(
                previous,
                current
            )

            records.append({

                "track_id": track_id,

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

                "previous_lower": previous["lower"],
                "previous_upper": previous["upper"],

                "current_lower": current["lower"],
                "current_upper": current["upper"],

                "previous_width": previous["width"],
                "current_width": current["width"],

                "previous_width_atr": previous["width_atr"],
                "current_width_atr": current["width_atr"],

                "category": changes["category"],

                "lower_change": changes["lower_change"],
                "upper_change": changes["upper_change"],
                "width_change": changes["width_change"],
                "middle_change": changes["middle_change"]

            })

    result = pd.DataFrame(records)

    result.to_csv(
        TRANSITIONS_FILE,
        index=False
    )

    print("Transitions:", len(result))

    return result


# ============================================================
# ANALYSE EXPANSION EPISODES
# ============================================================

def analyse_expansions(df):

    print("\nAnalysing expansion persistence...")

    records = []

    for track_id, group in df.groupby("track_id"):

        group = group.sort_values("index")

        rows = list(
            group.to_dict("records")
        )

        for i in range(1, len(rows)):

            previous = rows[i - 1]
            current = rows[i]

            lower_expanded = (
                current["lower"] <
                previous["lower"] - PRICE_TOLERANCE
            )

            upper_expanded = (
                current["upper"] >
                previous["upper"] + PRICE_TOLERANCE
            )

            if not (lower_expanded or upper_expanded):
                continue

            baseline_lower = previous["lower"]
            baseline_upper = previous["upper"]

            reversal_index = None
            reversal_delay = None

            for j in range(i + 1, len(rows)):

                future = rows[j]

                lower_returned = (
                    future["lower"] >=
                    baseline_lower - PRICE_TOLERANCE
                )

                upper_returned = (
                    future["upper"] <=
                    baseline_upper + PRICE_TOLERANCE
                )

                if lower_returned and upper_returned:

                    reversal_index = int(
                        future["index"]
                    )

                    reversal_delay = (
                        reversal_index -
                        int(current["index"])
                    )

                    break

            records.append({

                "track_id": track_id,

                "expansion_index": int(
                    current["index"]
                ),

                "expansion_time": current["time"],

                "baseline_lower": baseline_lower,
                "baseline_upper": baseline_upper,

                "expanded_lower": current["lower"],
                "expanded_upper": current["upper"],

                "expansion_width": (
                    current["width"] -
                    previous["width"]
                ),

                "lower_expanded": lower_expanded,
                "upper_expanded": upper_expanded,

                "reversed": (
                    reversal_index is not None
                ),

                "reversal_index": reversal_index,
                "reversal_delay_candles": reversal_delay

            })

    result = pd.DataFrame(records)

    result.to_csv(
        EXPANSIONS_FILE,
        index=False
    )

    print("Expansion episodes:", len(result))

    return result


# ============================================================
# TRACK-LEVEL GEOMETRY SUMMARY
# ============================================================

def build_track_summary(df):

    print("\nCalculating track-level geometry...")

    records = []

    for track_id, group in df.groupby("track_id"):

        group = group.sort_values("index")

        first = group.iloc[0]
        last = group.iloc[-1]

        historical_min = group["lower"].min()
        historical_max = group["upper"].max()

        stable_core_lower = group["lower"].max()
        stable_core_upper = group["upper"].min()

        stable_core_exists = (
            stable_core_lower <=
            stable_core_upper + PRICE_TOLERANCE
        )

        if stable_core_exists:

            stable_core_width = max(
                0,
                stable_core_upper -
                stable_core_lower
            )

        else:
            stable_core_width = 0

        initial_lower = first["lower"]
        initial_upper = first["upper"]

        initial_overlap = (
            np.maximum(
                0,
                np.minimum(
                    group["upper"],
                    initial_upper
                ) -
                np.maximum(
                    group["lower"],
                    initial_lower
                )
            )
        )

        initial_width = (
            initial_upper - initial_lower
        )

        current_widths = group["width"]

        records.append({

            "track_id": track_id,

            "observations": len(group),

            "first_index": int(first["index"]),
            "last_index": int(last["index"]),

            "first_lower": initial_lower,
            "first_upper": initial_upper,

            "last_lower": last["lower"],
            "last_upper": last["upper"],

            "historical_min_lower": historical_min,
            "historical_max_upper": historical_max,

            "historical_envelope_width": (
                historical_max - historical_min
            ),

            "stable_core_exists": stable_core_exists,

            "stable_core_lower": (
                stable_core_lower
                if stable_core_exists else np.nan
            ),

            "stable_core_upper": (
                stable_core_upper
                if stable_core_exists else np.nan
            ),

            "stable_core_width": (
                stable_core_width
                if stable_core_exists else np.nan
            ),

            "initial_area_overlap_ratio": (
                initial_overlap.mean() /
                initial_width
                if initial_width > 0 else np.nan
            ),

            "average_width": current_widths.mean(),

            "maximum_width": current_widths.max(),

            "minimum_width": current_widths.min(),

            "average_width_atr": group["width_atr"].mean(),

            "maximum_width_atr": group["width_atr"].max()

        })

    result = pd.DataFrame(records)

    result.to_csv(
        TRACKS_FILE,
        index=False
    )

    return result


# ============================================================
# REPORT
# ============================================================

def print_report(transitions, expansions, tracks):

    print("\n" + "=" * 75)
    print("V4 REGION GEOMETRY ANALYSIS")
    print("=" * 75)

    print("\nGEOMETRY TRANSITIONS")

    print(
        transitions["category"]
        .value_counts()
        .to_string()
    )

    print("\nTRANSITION PERCENTAGES")

    print(
        (
            transitions["category"]
            .value_counts(normalize=True) * 100
        ).round(2).to_string()
    )

    print("\nEXPANSION ANALYSIS")

    if len(expansions):

        print(
            "Total expansion episodes:",
            len(expansions)
        )

        print(
            "Reversed expansions:",
            int(expansions["reversed"].sum())
        )

        print(
            "Unreversed expansions:",
            int((~expansions["reversed"]).sum())
        )

        reversed_data = expansions[
            expansions["reversed"]
        ]

        if len(reversed_data):

            print("\nREVERSAL DELAY DISTRIBUTION")

            print(
                reversed_data[
                    "reversal_delay_candles"
                ].describe(
                    percentiles=[
                        0.25,
                        0.50,
                        0.75,
                        0.90,
                        0.95
                    ]
                ).round(2).to_string()
            )

    print("\nSTABLE CORE ANALYSIS")

    print(
        "Tracks with stable core:",
        int(tracks["stable_core_exists"].sum())
    )

    print(
        "Tracks without stable core:",
        int((~tracks["stable_core_exists"]).sum())
    )

    print(
        "Stable core percentage:",
        round(
            tracks["stable_core_exists"].mean() * 100,
            2
        ),
        "%"
    )

    print("\nINITIAL AREA OVERLAP RATIO")

    print(
        tracks[
            "initial_area_overlap_ratio"
        ].describe(
            percentiles=[
                0.10,
                0.25,
                0.50,
                0.75,
                0.90
            ]
        ).round(3).to_string()
    )

    print("\nHISTORICAL ENVELOPE WIDTH")

    print(
        tracks[
            "historical_envelope_width"
        ].describe().round(3).to_string()
    )

    print("\nOUTPUT FILES")

    print("Transitions:", TRANSITIONS_FILE)
    print("Expansions:", EXPANSIONS_FILE)
    print("Track summary:", TRACKS_FILE)

    print("\nV4 ANALYSIS COMPLETE.")


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_data()

    transitions = build_transitions(df)

    expansions = analyse_expansions(df)

    tracks = build_track_summary(df)

    print_report(
        transitions,
        expansions,
        tracks
    )


if __name__ == "__main__":
    main()