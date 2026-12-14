import pandas as pd
import numpy as np

from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

INPUT_FILE = Path(
    "data/processed/consolidated_regions_v2_0_25atr.csv"
)

OUTPUT_DIR = Path("data/processed")

MAX_MISSING_CANDLES = 3

# Matching weights
MEMBERSHIP_WEIGHT = 0.60
GEOMETRY_WEIGHT = 0.40

# Minimum evidence required for a possible match
MIN_JACCARD = 0.20
MIN_INTERVAL_OVERLAP = 0.20
MAX_CENTRE_DISTANCE_ATR = 0.50

# Minimum score for accepting a match
MIN_MATCH_SCORE = 0.25


# ==========================================
# LOAD REGION SNAPSHOTS
# ==========================================

def load_region_snapshots():

    print("Loading V2 consolidated regions...")

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "index",
        "time",
        "region_id",
        "zone_ids",
        "lower",
        "upper",
        "middle",
        "atr",
        "width",
        "width_atr",
        "zone_count",
        "composition",
        "total_touches",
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

    numeric_columns = [
        "index",
        "lower",
        "upper",
        "middle",
        "atr",
        "width",
        "width_atr",
        "zone_count",
        "total_touches",
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=[
            "index",
            "lower",
            "upper",
            "middle",
            "atr",
        ]
    )

    df["index"] = df["index"].astype(int)

    df["zone_set"] = df["zone_ids"].apply(
        lambda value: frozenset(
            str(value).split(",")
        )
    )

    df = df.sort_values(
        ["index", "lower", "upper"]
    ).reset_index(drop=True)

    print(
        f"Region snapshots loaded: {len(df):,}"
    )

    print(
        f"Candles represented: {df['index'].nunique():,}"
    )

    print(
        f"First candle: {df['index'].min()}"
    )

    print(
        f"Last candle: {df['index'].max()}"
    )

    return df


# ==========================================
# MEMBERSHIP SIMILARITY
# ==========================================

def calculate_jaccard(set_a, set_b):

    if not set_a and not set_b:

        return 1.0

    union = set_a | set_b

    if not union:

        return 0.0

    intersection = set_a & set_b

    return len(intersection) / len(union)


# ==========================================
# PRICE INTERVAL OVERLAP
# ==========================================

def calculate_interval_overlap(a, b):

    intersection = max(
        0.0,
        min(a["upper"], b["upper"])
        - max(a["lower"], b["lower"])
    )

    union_lower = min(
        a["lower"],
        b["lower"]
    )

    union_upper = max(
        a["upper"],
        b["upper"]
    )

    union_width = union_upper - union_lower

    if union_width <= 0:

        return 1.0

    return intersection / union_width


# ==========================================
# GEOMETRY SIMILARITY
# ==========================================

def calculate_geometry_similarity(a, b):

    interval_overlap = calculate_interval_overlap(
        a,
        b
    )

    atr = max(
        float(a["atr"]),
        float(b["atr"])
    )

    centre_distance = abs(
        float(a["middle"])
        - float(b["middle"])
    )

    if atr <= 0:

        centre_distance_atr = float("inf")

    else:

        centre_distance_atr = (
            centre_distance / atr
        )

    centre_similarity = np.exp(
        -centre_distance_atr
    )

    geometry_score = (
        0.60 * interval_overlap
        + 0.40 * centre_similarity
    )

    return (
        geometry_score,
        interval_overlap,
        centre_distance_atr,
    )


# ==========================================
# MATCHING SCORE
# ==========================================

def calculate_match_score(previous, current):

    jaccard = calculate_jaccard(
        previous["zone_set"],
        current["zone_set"]
    )

    (
        geometry,
        interval_overlap,
        centre_distance_atr,
    ) = calculate_geometry_similarity(
        previous,
        current
    )

    # Reject pairs with insufficient evidence.

    plausible = (

        jaccard >= MIN_JACCARD

        or interval_overlap >= MIN_INTERVAL_OVERLAP

        or centre_distance_atr <= MAX_CENTRE_DISTANCE_ATR

    )

    if not plausible:

        return None

    score = (
        MEMBERSHIP_WEIGHT * jaccard
        + GEOMETRY_WEIGHT * geometry
    )

    if score < MIN_MATCH_SCORE:

        return None

    return {
        "score": score,

        "jaccard": jaccard,

        "geometry": geometry,

        "interval_overlap": interval_overlap,

        "centre_distance_atr": centre_distance_atr,
    }


# ==========================================
# TRACKING STATE
# ==========================================

def create_track(
    track_id,
    region,
    candle_index
):

    return {

        "track_id": track_id,

        "created_index": candle_index,

        "last_seen_index": candle_index,

        "last_region": region,

        "status": "active",

        "missing_candles": 0,

        "observations": 0,

    }


# ==========================================
# REGION SNAPSHOT RECORD
# ==========================================

def create_history_record(
    region,
    track,
    candle_index,
    match_information,
):

    members = sorted(
        region["zone_set"],
        key=lambda value: int(value)
    )

    return {

        "index": candle_index,

        "time": region["time"],

        "track_id": track["track_id"],

        "snapshot_region_id": region["region_id"],

        "zone_ids": ",".join(members),

        "zone_count": region["zone_count"],

        "composition": region["composition"],

        "lower": region["lower"],

        "upper": region["upper"],

        "middle": region["middle"],

        "width": region["width"],

        "width_atr": region["width_atr"],

        "atr": region["atr"],

        "total_touches": region["total_touches"],

        "match_score": (
            match_information["score"]
            if match_information
            else np.nan
        ),

        "membership_jaccard": (
            match_information["jaccard"]
            if match_information
            else np.nan
        ),

        "geometry_similarity": (
            match_information["geometry"]
            if match_information
            else np.nan
        ),

        "interval_overlap": (
            match_information["interval_overlap"]
            if match_information
            else np.nan
        ),

        "centre_distance_atr": (
            match_information["centre_distance_atr"]
            if match_information
            else np.nan
        ),

        "missing_candles_before_match": (
            track["missing_candles"]
        ),

        "track_age_candles": (
            candle_index - track["created_index"]
        ),

    }


# ==========================================
# EVENT RECORD
# ==========================================

def create_event(
    candle_index,
    timestamp,
    event_type,
    track_id,
    related_track_id=None,
    details=None
):

    return {

        "index": candle_index,

        "time": timestamp,

        "event_type": event_type,

        "track_id": track_id,

        "related_track_id": related_track_id,

        "details": details,

    }


# ==========================================
# PROCESS ONE CANDLE
# ==========================================

def process_candle(
    candle_index,
    regions,
    tracks,
    next_track_number,
    history_records,
    event_records,
    candidate_records
):

    # Only tracks seen recently can be matched.

    eligible_tracks = {}

    for track_id, track in tracks.items():

        gap = (
            candle_index
            - track["last_seen_index"]
        )

        if gap <= MAX_MISSING_CANDLES + 1:

            eligible_tracks[track_id] = track

    # Build all plausible matching candidates.

    candidates = []

    for track_id, track in eligible_tracks.items():

        previous = track["last_region"]

        for region_position, region in enumerate(regions):

            information = calculate_match_score(
                previous,
                region
            )

            if information is None:

                continue

            candidates.append(
                {
                    "track_id": track_id,

                    "region_position": region_position,

                    **information,
                }
            )

    # Sort by highest score.
    # Deterministic tie-breaking.

    candidates.sort(
        key=lambda item: (
            -item["score"],
            item["track_id"],
            item["region_position"],
        )
    )

    # Save all plausible relationships for analysis.

    for candidate in candidates:

        previous_track = tracks[
            candidate["track_id"]
        ]

        region = regions[
            candidate["region_position"]
        ]

        candidate_records.append(
            {

                "index": candle_index,

                "previous_track_id": (
                    candidate["track_id"]
                ),

                "current_region_id": (
                    region["region_id"]
                ),

                "match_score": candidate["score"],

                "membership_jaccard": (
                    candidate["jaccard"]
                ),

                "geometry_similarity": (
                    candidate["geometry"]
                ),

                "interval_overlap": (
                    candidate["interval_overlap"]
                ),

                "centre_distance_atr": (
                    candidate["centre_distance_atr"]
                ),

                "previous_last_seen": (
                    previous_track["last_seen_index"]
                ),

                "gap_candles": (
                    candle_index
                    - previous_track["last_seen_index"]
                    - 1
                ),

            }
        )

    # Greedy one-to-one assignment.

    assigned_tracks = set()

    assigned_regions = set()

    assignments = {}

    for candidate in candidates:

        track_id = candidate["track_id"]

        region_position = candidate[
            "region_position"
        ]

        if track_id in assigned_tracks:

            continue

        if region_position in assigned_regions:

            continue

        assigned_tracks.add(track_id)

        assigned_regions.add(region_position)

        assignments[region_position] = (
            track_id,
            candidate
        )

    # Process current regions.

    for region_position, region in enumerate(regions):

        timestamp = region["time"]

        if region_position in assignments:

            track_id, match_information = (
                assignments[region_position]
            )

            track = tracks[track_id]

            previous_missing = (
                candle_index
                - track["last_seen_index"]
                - 1
            )

            if previous_missing > 0:

                event_records.append(
                    create_event(
                        candle_index,
                        timestamp,
                        "REAPPEARED",
                        track_id,
                        details=(
                            f"Returned after "
                            f"{previous_missing} missing candles"
                        )
                    )
                )

            previous_members = (
                track["last_region"]["zone_set"]
            )

            current_members = (
                region["zone_set"]
            )

            if previous_members != current_members:

                added = current_members - previous_members

                removed = previous_members - current_members

                event_records.append(
                    create_event(
                        candle_index,
                        timestamp,
                        "MEMBERSHIP_CHANGED",
                        track_id,
                        details=(
                            f"Added: {sorted(added)}; "
                            f"Removed: {sorted(removed)}"
                        )
                    )
                )

            track["last_region"] = region

            track["last_seen_index"] = candle_index

            track["status"] = "active"

            track["missing_candles"] = 0

            track["observations"] += 1

        else:

            track_id = (
                f"R{next_track_number:06d}"
            )

            next_track_number += 1

            track = create_track(
                track_id,
                region,
                candle_index
            )

            track["observations"] = 1

            tracks[track_id] = track

            event_records.append(
                create_event(
                    candle_index,
                    timestamp,
                    "BIRTH",
                    track_id
                )
            )

            match_information = None

        history_records.append(
            create_history_record(
                region,
                track,
                candle_index,
                match_information
            )
        )

    # Update tracks not matched on this candle.

    for track_id, track in tracks.items():

        if track_id in assigned_tracks:

            continue

        if track["last_seen_index"] == candle_index:

            continue

        missing = (
            candle_index
            - track["last_seen_index"]
        )

        if missing <= MAX_MISSING_CANDLES:

            track["status"] = "temporarily_missing"

            track["missing_candles"] = missing

        elif track["status"] != "terminated":

            track["status"] = "terminated"

            track["missing_candles"] = missing

            event_records.append(
                create_event(
                    candle_index,
                    None,
                    "TERMINATED",
                    track_id,
                    details=(
                        f"Last seen at candle "
                        f"{track['last_seen_index']}"
                    )
                )
            )

    return next_track_number


# ==========================================
# MAIN TRACKING ENGINE
# ==========================================

def build_persistent_region_history(df):

    print("\nStarting temporal region tracking...")

    tracks = {}

    next_track_number = 1

    history_records = []

    event_records = []

    candidate_records = []

    candle_groups = df.groupby(
        "index",
        sort=True
    )

    total_candles = len(candle_groups)

    for count, (candle_index, candle_df) in enumerate(
        candle_groups,
        start=1
    ):

        if count % 10000 == 0:

            print(
                f"Processed {count:,} / "
                f"{total_candles:,} candles"
            )

        regions = [
            row.to_dict()
            for _, row in candle_df.iterrows()
        ]

        next_track_number = process_candle(
            candle_index,
            regions,
            tracks,
            next_track_number,
            history_records,
            event_records,
            candidate_records
        )

    history_df = pd.DataFrame(
        history_records
    )

    events_df = pd.DataFrame(
        event_records
    )

    candidates_df = pd.DataFrame(
        candidate_records
    )

    return (
        history_df,
        events_df,
        candidates_df,
        tracks,
    )


# ==========================================
# DIAGNOSTICS
# ==========================================

def print_diagnostics(
    history,
    events,
    candidates,
    tracks
):

    print("\n" + "=" * 75)

    print("V3 TEMPORAL REGION TRACKING RESULTS")

    print("=" * 75)

    if history.empty:

        print("No tracked regions.")

        return

    print(
        f"\nTotal region observations: "
        f"{len(history):,}"
    )

    print(
        f"Unique persistent tracks: "
        f"{history['track_id'].nunique():,}"
    )

    print(
        f"Unique candles: "
        f"{history['index'].nunique():,}"
    )

    print("\nTRACK LENGTH DISTRIBUTION")

    track_lengths = (
        history.groupby("track_id")
        .size()
    )

    print(
        track_lengths.describe(
            percentiles=[
                0.25,
                0.50,
                0.75,
                0.90,
                0.95,
                0.99,
            ]
        ).to_string()
    )

    print("\nLIFECYCLE EVENTS")

    if not events.empty:

        print(
            events["event_type"]
            .value_counts()
            .to_string()
        )

    print("\nMATCH SCORE DISTRIBUTION")

    matched = history[
        history["match_score"].notna()
    ]

    if not matched.empty:

        print(
            matched["match_score"]
            .describe()
            .to_string()
        )

    print("\nMEMBERSHIP SIMILARITY")

    if not matched.empty:

        print(
            matched["membership_jaccard"]
            .describe()
            .to_string()
        )

    print("\nTRACK STATUS")

    status_counts = pd.Series(
        {
            track_id: track["status"]
            for track_id, track in tracks.items()
        }
    )

    if not status_counts.empty:

        print(
            status_counts.value_counts()
            .to_string()
        )

    print("\nPOTENTIAL MATCH RELATIONSHIPS")

    if not candidates.empty:

        print(
            f"Total candidate relationships: "
            f"{len(candidates):,}"
        )

        print(
            "These include alternative matches, "
            "not only accepted assignments."
        )


# ==========================================
# SAVE OUTPUTS
# ==========================================

def save_outputs(
    history,
    events,
    candidates
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    history_file = (
        OUTPUT_DIR
        / "persistent_region_history_v3.csv"
    )

    events_file = (
        OUTPUT_DIR
        / "region_lifecycle_events_v3.csv"
    )

    candidates_file = (
        OUTPUT_DIR
        / "region_matching_candidates_v3.csv"
    )

    history.to_csv(
        history_file,
        index=False
    )

    events.to_csv(
        events_file,
        index=False
    )

    candidates.to_csv(
        candidates_file,
        index=False
    )

    print("\nOUTPUT FILES")

    print(f"Saved: {history_file}")

    print(f"Saved: {events_file}")

    print(f"Saved: {candidates_file}")


# ==========================================
# MAIN
# ==========================================

def main():

    df = load_region_snapshots()

    (
        history,
        events,
        candidates,
        tracks,
    ) = build_persistent_region_history(df)

    print_diagnostics(
        history,
        events,
        candidates,
        tracks
    )

    save_outputs(
        history,
        events,
        candidates
    )

    print("\nV3 TEMPORAL TRACKING COMPLETE.")


if __name__ == "__main__":

    main()