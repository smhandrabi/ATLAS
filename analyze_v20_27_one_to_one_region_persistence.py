from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy.optimize import linear_sum_assignment
except ImportError as exc:
    raise ImportError(
        "V20.27 requires scipy. Install it using: "
        "python -m pip install scipy"
    ) from exc


# ============================================================
# ATLAS V20.27
# ONE-TO-ONE REGION PERSISTENCE ANALYSIS
# ============================================================

BASE_DIR = Path("data/processed/v19")

REGION_DIR = BASE_DIR / "v20_11" / "regions"

OUTPUT_DIR = (
    BASE_DIR / "v20_27_one_to_one_region_persistence"
)

VALIDATION_START_INDEX = 94932

THRESHOLDS = ["015", "025", "035"]

LAGS = [1, 3, 6, 12]

TIME_BLOCK_SIZE = 1440

MAX_MATCH_DISTANCE_ATR = 2.0

# Large enough to prioritize maximum matching cardinality
# before optimizing the matching quality.
MATCH_CARDINALITY_BONUS = 1000.0

GEOMETRY_TOLERANCE = 1e-8


# ============================================================
# LOADING
# ============================================================

def load_regions(threshold):

    path = REGION_DIR / (
        f"validation_regions_{threshold}.csv"
    )

    df = pd.read_csv(path)

    required = {
        "index",
        "time",
        "region_id",
        "zone_ids",
        "lower",
        "upper",
        "middle",
        "width",
        "atr",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    numeric_columns = [
        "index",
        "lower",
        "upper",
        "middle",
        "width",
        "atr",
    ]

    for col in numeric_columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="raise",
        )

    df["index"] = df["index"].astype(int)

    df["time"] = pd.to_datetime(
        df["time"],
        errors="raise",
    )

    if df["region_id"].duplicated().any():

        raise ValueError(
            "Duplicate region IDs."
        )

    if df.duplicated(
        ["index", "region_id"]
    ).any():

        raise ValueError(
            "Duplicate index-region combinations."
        )

    if (
        (df["upper"] < df["lower"]).any()
        or (df["atr"] <= 0).any()
        or (df["width"] < 0).any()
    ):

        raise ValueError(
            "Invalid region geometry."
        )

    expected_middle = (
        df["lower"] + df["upper"]
    ) / 2.0

    expected_width = (
        df["upper"] - df["lower"]
    )

    middle_error = (
        df["middle"] - expected_middle
    ).abs()

    width_error = (
        df["width"] - expected_width
    ).abs()

    if (
        (middle_error > GEOMETRY_TOLERANCE).any()
        or (width_error > GEOMETRY_TOLERANCE).any()
    ):

        raise ValueError(
            "Region middle/width consistency check failed."
        )

    df["zone_id_set"] = df["zone_ids"].apply(
        lambda x: frozenset(
            item.strip()
            for item in str(x).split(",")
            if item.strip()
        )
    )

    if df["zone_id_set"].map(len).eq(0).any():

        raise ValueError(
            "Found region with no constituent zone IDs."
        )

    return df


# ============================================================
# GEOMETRIC METRICS
# ============================================================

def calculate_geometry(previous, current):

    previous_lower = float(previous.lower)
    previous_upper = float(previous.upper)

    current_lower = float(current.lower)
    current_upper = float(current.upper)

    atr = float(current.atr)

    intersection = max(
        0.0,
        min(previous_upper, current_upper)
        - max(previous_lower, current_lower),
    )

    union = (
        max(previous_upper, current_upper)
        - min(previous_lower, current_lower)
    )

    iou = (
        intersection / union
        if union > 0
        else np.nan
    )

    shared = (
        previous.zone_id_set
        & current.zone_id_set
    )

    zone_union = (
        previous.zone_id_set
        | current.zone_id_set
    )

    zone_jaccard = (
        len(shared) / len(zone_union)
        if zone_union
        else np.nan
    )

    midpoint_change = (
        float(current.middle)
        - float(previous.middle)
    )

    lower_change = (
        current_lower - previous_lower
    )

    upper_change = (
        current_upper - previous_upper
    )

    width_change = (
        float(current.width)
        - float(previous.width)
    )

    interval_gap = max(
        0.0,
        max(
            previous_lower,
            current_lower,
        )
        - min(
            previous_upper,
            current_upper,
        ),
    )

    return {

        "lower_displacement_atr": (
            lower_change / atr
        ),

        "upper_displacement_atr": (
            upper_change / atr
        ),

        "midpoint_displacement_atr": (
            abs(midpoint_change) / atr
        ),

        "width_change_atr": (
            width_change / atr
        ),

        "absolute_width_change_atr": (
            abs(width_change) / atr
        ),

        "geometric_iou": iou,

        "interval_gap": interval_gap,

        "interval_gap_atr": (
            interval_gap / atr
        ),

        "shared_zone_count": len(shared),

        "zone_jaccard": zone_jaccard,

        "identity_relation": (
            "Shared"
            if shared
            else "Not_Shared"
        ),
    }


# ============================================================
# MATCHING SCORE
# ============================================================

def identity_matching_score(metrics):

    if metrics["shared_zone_count"] == 0:
        return None

    jaccard = metrics["zone_jaccard"]

    if not np.isfinite(jaccard):
        return None

    return (
        MATCH_CARDINALITY_BONUS
        + jaccard
    )


def geometry_matching_score(
    metrics,
    previous,
    current,
):

    gap_atr = metrics["interval_gap_atr"]

    if gap_atr > MAX_MATCH_DISTANCE_ATR:
        return None

    # The matching decision uses interval separation,
    # not zone identities.
    #
    # Smaller interval separation receives a higher score.
    # Width difference is only a small deterministic
    # secondary preference.

    width_difference_atr = (
        abs(
            float(current.width)
            - float(previous.width)
        )
        / float(current.atr)
    )

    quality = (
        1.0 / (1.0 + gap_atr)
        + 0.001 / (1.0 + width_difference_atr)
    )

    return (
        MATCH_CARDINALITY_BONUS
        + quality
    )


# ============================================================
# ONE-TO-ONE ASSIGNMENT
# ============================================================

def assign_regions(
    previous_group,
    current_group,
    mode,
):

    previous_rows = list(
        previous_group.itertuples(index=False)
    )

    current_rows = list(
        current_group.itertuples(index=False)
    )

    n_previous = len(previous_rows)
    n_current = len(current_rows)

    if n_previous == 0 or n_current == 0:

        return [], set(), set()

    # Each current region receives its own dummy
    # unmatched column.
    #
    # This allows the assignment algorithm to leave
    # regions unmatched when no valid candidate exists.

    score_matrix = np.zeros(
        (
            n_current,
            n_previous + n_current,
        ),
        dtype=float,
    )

    # Invalid real matches receive a very negative score.
    score_matrix[:, :n_previous] = -1e9

    metrics_matrix = {}

    for current_position, current in enumerate(
        current_rows
    ):

        for previous_position, previous in enumerate(
            previous_rows
        ):

            metrics = calculate_geometry(
                previous,
                current,
            )

            if mode == "identity":

                score = identity_matching_score(
                    metrics
                )

            elif mode == "geometry":

                score = geometry_matching_score(
                    metrics,
                    previous,
                    current,
                )

            else:

                raise ValueError(
                    f"Unknown matching mode: {mode}"
                )

            if score is None:
                continue

            score_matrix[
                current_position,
                previous_position,
            ] = score

            metrics_matrix[
                (
                    current_position,
                    previous_position,
                )
            ] = metrics

    # Maximize total matching score.
    row_indices, column_indices = (
        linear_sum_assignment(
            -score_matrix
        )
    )

    matches = []

    matched_previous = set()
    matched_current = set()

    for row, column in zip(
        row_indices,
        column_indices,
    ):

        if column >= n_previous:
            continue

        score = score_matrix[row, column]

        if score < MATCH_CARDINALITY_BONUS:
            continue

        previous = previous_rows[column]
        current = current_rows[row]

        metrics = metrics_matrix[
            (row, column)
        ]

        matches.append(
            (
                previous,
                current,
                metrics,
                score,
            )
        )

        matched_previous.add(
            str(previous.region_id)
        )

        matched_current.add(
            str(current.region_id)
        )

    return (
        matches,
        matched_previous,
        matched_current,
    )


# ============================================================
# PAIR RECORDS
# ============================================================

def make_pair_record(
    threshold,
    lag,
    previous_index,
    current_index,
    time_block,
    previous,
    current,
    metrics,
    mode,
    matching_score,
):

    return {

        "threshold": threshold,

        "matching_mode": mode,

        "lag_candles": lag,

        "previous_index": previous_index,

        "current_index": current_index,

        "time_block": time_block,

        "previous_region_id": (
            previous.region_id
        ),

        "current_region_id": (
            current.region_id
        ),

        "previous_lower": previous.lower,

        "current_lower": current.lower,

        "previous_upper": previous.upper,

        "current_upper": current.upper,

        "previous_middle": previous.middle,

        "current_middle": current.middle,

        "previous_width": previous.width,

        "current_width": current.width,

        "previous_atr": previous.atr,

        "current_atr": current.atr,

        **metrics,

        "matching_score": matching_score,

    }


# ============================================================
# BUILD PAIRS AND MATCHING AUDIT
# ============================================================

def build_analysis(
    df,
    threshold,
    mode,
):

    grouped = {
        int(index): group
        for index, group in df.groupby("index")
    }

    pair_records = []
    audit_records = []

    for lag in LAGS:

        print(
            f"  {mode.upper()} matching, lag {lag}..."
        )

        for current_index in sorted(grouped):

            previous_index = (
                current_index - lag
            )

            previous_group = grouped.get(
                previous_index
            )

            if previous_group is None:
                continue

            current_group = grouped[
                current_index
            ]

            current_block = (
                current_index
                - VALIDATION_START_INDEX
            ) // TIME_BLOCK_SIZE

            previous_block = (
                previous_index
                - VALIDATION_START_INDEX
            ) // TIME_BLOCK_SIZE

            if current_block != previous_block:
                continue

            matches, matched_previous, matched_current = (
                assign_regions(
                    previous_group,
                    current_group,
                    mode,
                )
            )

            n_previous = len(previous_group)
            n_current = len(current_group)

            unmatched_previous = (
                n_previous - len(matched_previous)
            )

            unmatched_current = (
                n_current - len(matched_current)
            )

            audit_records.append({

                "threshold": threshold,

                "matching_mode": mode,

                "lag_candles": lag,

                "previous_index": previous_index,

                "current_index": current_index,

                "time_block": current_block,

                "previous_region_count": n_previous,

                "current_region_count": n_current,

                "matched_pair_count": len(matches),

                "unmatched_previous_count": (
                    unmatched_previous
                ),

                "unmatched_current_count": (
                    unmatched_current
                ),

                "previous_match_coverage": (
                    len(matched_previous) / n_previous
                    if n_previous
                    else np.nan
                ),

                "current_match_coverage": (
                    len(matched_current) / n_current
                    if n_current
                    else np.nan
                ),

            })

            for (
                previous,
                current,
                metrics,
                matching_score,
            ) in matches:

                pair_records.append(
                    make_pair_record(
                        threshold,
                        lag,
                        previous_index,
                        current_index,
                        current_block,
                        previous,
                        current,
                        metrics,
                        mode,
                        matching_score,
                    )
                )

    pairs = pd.DataFrame(pair_records)

    audit = pd.DataFrame(audit_records)

    return pairs, audit


# ============================================================
# SUMMARY
# ============================================================

def summarize(pairs):

    if pairs.empty:
        return pd.DataFrame()

    keys = [
        "threshold",
        "matching_mode",
        "lag_candles",
        "identity_relation",
    ]

    return (

        pairs.groupby(
            keys,
            dropna=False,
        )

        .agg(

            pair_count=(
                "geometric_iou",
                "size",
            ),

            mean_geometric_iou=(
                "geometric_iou",
                "mean",
            ),

            median_geometric_iou=(
                "geometric_iou",
                "median",
            ),

            mean_midpoint_displacement_atr=(
                "midpoint_displacement_atr",
                "mean",
            ),

            median_midpoint_displacement_atr=(
                "midpoint_displacement_atr",
                "median",
            ),

            mean_absolute_lower_displacement_atr=(
                "lower_displacement_atr",
                lambda x: x.abs().mean(),
            ),

            mean_absolute_upper_displacement_atr=(
                "upper_displacement_atr",
                lambda x: x.abs().mean(),
            ),

            mean_absolute_width_change_atr=(
                "absolute_width_change_atr",
                "mean",
            ),

            mean_interval_gap_atr=(
                "interval_gap_atr",
                "mean",
            ),

            mean_zone_jaccard=(
                "zone_jaccard",
                "mean",
            ),

        )

        .reset_index()
    )


# ============================================================
# MATCHING AUDIT SUMMARY
# ============================================================

def summarize_audit(audit):

    if audit.empty:
        return pd.DataFrame()

    keys = [
        "threshold",
        "matching_mode",
        "lag_candles",
    ]

    return (

        audit.groupby(
            keys,
            dropna=False,
        )

        .agg(

            index_pairs=(
                "current_index",
                "size",
            ),

            total_previous_regions=(
                "previous_region_count",
                "sum",
            ),

            total_current_regions=(
                "current_region_count",
                "sum",
            ),

            total_matched_pairs=(
                "matched_pair_count",
                "sum",
            ),

            total_unmatched_previous=(
                "unmatched_previous_count",
                "sum",
            ),

            total_unmatched_current=(
                "unmatched_current_count",
                "sum",
            ),

            mean_previous_coverage=(
                "previous_match_coverage",
                "mean",
            ),

            mean_current_coverage=(
                "current_match_coverage",
                "mean",
            ),

        )

        .reset_index()
    )


# ============================================================
# UNIQUENESS VALIDATION
# ============================================================

def validate_one_to_one(pairs):

    if pairs.empty:
        return

    previous_duplicates = pairs.duplicated(
        [
            "threshold",
            "matching_mode",
            "lag_candles",
            "current_index",
            "previous_region_id",
        ]
    )

    current_duplicates = pairs.duplicated(
        [
            "threshold",
            "matching_mode",
            "lag_candles",
            "current_index",
            "current_region_id",
        ]
    )

    if previous_duplicates.any():

        raise AssertionError(
            "One-to-one validation failed: "
            "previous region reused."
        )

    if current_duplicates.any():

        raise AssertionError(
            "One-to-one validation failed: "
            "current region matched more than once."
        )


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)

    print(
        "ATLAS V20.27 - ONE-TO-ONE REGION PERSISTENCE"
    )

    print("=" * 78)

    all_pairs = []
    all_audits = []
    all_summaries = []
    all_audit_summaries = []

    for threshold in THRESHOLDS:

        print("\n" + "-" * 78)

        print(f"THRESHOLD: {threshold}")

        print("-" * 78)

        regions = load_regions(threshold)

        print(
            f"Region observations: {len(regions):,}"
        )

        for mode in [
            "identity",
            "geometry",
        ]:

            print(
                f"\nRunning {mode.upper()} analysis..."
            )

            pairs, audit = build_analysis(
                regions,
                threshold,
                mode,
            )

            validate_one_to_one(pairs)

            summary = summarize(pairs)

            audit_summary = summarize_audit(
                audit
            )

            print(
                f"Matched pairs: {len(pairs):,}"
            )

            if not audit_summary.empty:

                print("\nMatching coverage:")

                print(
                    audit_summary.to_string(
                        index=False
                    )
                )

            if not summary.empty:

                print("\nPersistence summary:")

                print(
                    summary.to_string(
                        index=False
                    )
                )

            pairs.to_csv(
                OUTPUT_DIR
                / (
                    f"v20_27_pairs_"
                    f"{threshold}_{mode}.csv"
                ),
                index=False,
            )

            audit.to_csv(
                OUTPUT_DIR
                / (
                    f"v20_27_audit_"
                    f"{threshold}_{mode}.csv"
                ),
                index=False,
            )

            summary.to_csv(
                OUTPUT_DIR
                / (
                    f"v20_27_summary_"
                    f"{threshold}_{mode}.csv"
                ),
                index=False,
            )

            audit_summary.to_csv(
                OUTPUT_DIR
                / (
                    f"v20_27_audit_summary_"
                    f"{threshold}_{mode}.csv"
                ),
                index=False,
            )

            all_pairs.append(pairs)
            all_audits.append(audit)
            all_summaries.append(summary)
            all_audit_summaries.append(
                audit_summary
            )

    combined_pairs = pd.concat(
        all_pairs,
        ignore_index=True,
    )

    combined_audit = pd.concat(
        all_audits,
        ignore_index=True,
    )

    combined_summary = pd.concat(
        all_summaries,
        ignore_index=True,
    )

    combined_audit_summary = pd.concat(
        all_audit_summaries,
        ignore_index=True,
    )

    validate_one_to_one(
        combined_pairs
    )

    combined_pairs.to_csv(
        OUTPUT_DIR
        / "v20_27_combined_pairs.csv",
        index=False,
    )

    combined_audit.to_csv(
        OUTPUT_DIR
        / "v20_27_combined_audit.csv",
        index=False,
    )

    combined_summary.to_csv(
        OUTPUT_DIR
        / "v20_27_combined_summary.csv",
        index=False,
    )

    combined_audit_summary.to_csv(
        OUTPUT_DIR
        / "v20_27_combined_audit_summary.csv",
        index=False,
    )

    print("\n" + "=" * 78)

    print(
        "V20.27 COMPLETED"
    )

    print(
        "One-to-one validation passed."
    )

    print("=" * 78)

    print(
        f"\nOutput directory: {OUTPUT_DIR}"
    )


if __name__ == "__main__":

    main()