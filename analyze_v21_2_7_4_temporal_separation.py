from pathlib import Path
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V21.2.7.4
# TIGHT TEMPORAL SEPARATION SENSITIVITY
# ============================================================

PROJECT_ROOT = Path("data/processed/v21/v21_2")

INPUT_DIR = (
    PROJECT_ROOT
    / "matched_controls_v21_2_6_1"
    / "audits"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "v21_2_7_temporal_stability"
    / "temporal_separation_sensitivity"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

THRESHOLDS = [25, 35]

HORIZONS = [3, 6]

MAX_SEPARATIONS = [12, 24, 48, 96, 288]

EVENT_TYPE = "APPROACH_050"
EVENT_SIDE = "FROM_BELOW"
SPECIFICATION = "TOTAL_ASSOCIATION"

TRIM_PROPORTIONS = [0.05, 0.10]

REQUIRED_COLUMNS = [
    "threshold",
    "event_type",
    "event_side",
    "specification",
    "horizon_candles",
    "treatment_index",
    "control_index",
    "time_block",
    "difference_forward_return_atr",
]


# ============================================================
# STATISTICS
# ============================================================

def trimmed_mean(values, proportion):

    values = np.asarray(
        values,
        dtype=float
    )

    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan

    values = np.sort(values)

    trim_count = int(
        np.floor(len(values) * proportion)
    )

    if trim_count == 0:
        return float(values.mean())

    if 2 * trim_count >= len(values):
        return np.nan

    trimmed = values[
        trim_count:len(values) - trim_count
    ]

    return float(trimmed.mean())


def calculate_statistics(values):

    values = np.asarray(
        values,
        dtype=float
    )

    values = values[np.isfinite(values)]

    if len(values) == 0:

        return {
            "matched_pairs": 0,
            "mean_difference_atr": np.nan,
            "median_difference_atr": np.nan,
            "trimmed_mean_05_atr": np.nan,
            "trimmed_mean_10_atr": np.nan,
            "negative_pair_fraction": np.nan,
            "positive_pair_fraction": np.nan,
            "zero_pair_fraction": np.nan,
            "standard_deviation_atr": np.nan,
            "q05_difference_atr": np.nan,
            "q95_difference_atr": np.nan,
        }

    return {
        "matched_pairs": int(len(values)),

        "mean_difference_atr": float(
            np.mean(values)
        ),

        "median_difference_atr": float(
            np.median(values)
        ),

        "trimmed_mean_05_atr": trimmed_mean(
            values,
            0.05
        ),

        "trimmed_mean_10_atr": trimmed_mean(
            values,
            0.10
        ),

        "negative_pair_fraction": float(
            np.mean(values < 0)
        ),

        "positive_pair_fraction": float(
            np.mean(values > 0)
        ),

        "zero_pair_fraction": float(
            np.mean(values == 0)
        ),

        "standard_deviation_atr": float(
            np.std(values, ddof=1)
        ) if len(values) > 1 else np.nan,

        "q05_difference_atr": float(
            np.quantile(values, 0.05)
        ),

        "q95_difference_atr": float(
            np.quantile(values, 0.95)
        ),
    }


# ============================================================
# LOAD AND VALIDATE INPUT
# ============================================================

def load_pairs(threshold):

    path = (
        INPUT_DIR
        / f"v21_2_6_1_matched_pairs_{threshold:03d}.csv"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Missing input file: {path}"
        )

    print(f"\nLoading: {path}")

    df = pd.read_csv(path)

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns in {path}: {missing}"
        )

    numeric_columns = [
        "threshold",
        "horizon_candles",
        "treatment_index",
        "control_index",
        "time_block",
        "difference_forward_return_atr",
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    initial_rows = len(df)

    df = df.dropna(
        subset=numeric_columns
    ).copy()

    removed_invalid = (
        initial_rows - len(df)
    )

    df = df.loc[
        (df["threshold"] == threshold)
        & (df["event_type"] == EVENT_TYPE)
        & (df["event_side"] == EVENT_SIDE)
        & (df["specification"] == SPECIFICATION)
        & (df["horizon_candles"].isin(HORIZONS))
    ].copy()

    df["absolute_separation"] = (
        df["treatment_index"]
        - df["control_index"]
    ).abs()

    if (df["absolute_separation"] <= 0).any():

        raise ValueError(
            "Found treatment/control pairs with identical indices."
        )

    if df["difference_forward_return_atr"].isna().any():

        raise ValueError(
            "Missing pair outcome differences after filtering."
        )

    duplicate_columns = [
        "threshold",
        "event_type",
        "event_side",
        "specification",
        "horizon_candles",
        "treatment_index",
        "control_index",
    ]

    duplicate_count = int(
        df.duplicated(
            subset=duplicate_columns
        ).sum()
    )

    if duplicate_count > 0:

        raise ValueError(
            f"Found {duplicate_count} duplicate matched pairs."
        )

    print(
        f"Valid selected rows: {len(df):,}"
    )

    print(
        f"Invalid rows removed: {removed_invalid:,}"
    )

    print(
        "Median absolute separation: "
        f"{df['absolute_separation'].median():.1f} candles"
    )

    return df


# ============================================================
# SEPARATION SENSITIVITY
# ============================================================

def analyze_threshold(threshold):

    df = load_pairs(threshold)

    summary_rows = []
    separation_rows = []
    audit_rows = []

    for horizon in HORIZONS:

        horizon_df = df.loc[
            df["horizon_candles"] == horizon
        ].copy()

        if horizon_df.empty:
            continue

        original_count = len(horizon_df)

        print("\n" + "=" * 100)
        print(
            f"THRESHOLD {threshold / 100:.2f} ATR "
            f"| HORIZON {horizon}"
        )
        print("=" * 100)

        for maximum in MAX_SEPARATIONS:

            selected = horizon_df.loc[
                horizon_df["absolute_separation"] <= maximum
            ].copy()

            values = selected[
                "difference_forward_return_atr"
            ].to_numpy(dtype=float)

            stats = calculate_statistics(values)

            row = {
                "threshold": threshold,
                "horizon_candles": horizon,
                "maximum_separation_candles": maximum,
                "maximum_separation_minutes": maximum * 5,
                "original_pair_count": original_count,
                "excluded_pair_count": (
                    original_count - len(selected)
                ),
                "retained_pair_fraction": (
                    len(selected) / original_count
                    if original_count > 0
                    else np.nan
                ),
            }

            row.update(stats)

            summary_rows.append(row)

            print(
                f"\nMaximum separation: {maximum} candles "
                f"({maximum * 5} minutes)"
            )

            print(
                f"Retained pairs: {len(selected)} / "
                f"{original_count}"
            )

            if len(selected) == 0:

                print("No pairs retained.")

                continue

            print(
                f"Mean: "
                f"{stats['mean_difference_atr']:.6f} ATR"
            )

            print(
                f"Median: "
                f"{stats['median_difference_atr']:.6f} ATR"
            )

            print(
                f"Trimmed mean 5%: "
                f"{stats['trimmed_mean_05_atr']:.6f} ATR"
            )

            print(
                f"Trimmed mean 10%: "
                f"{stats['trimmed_mean_10_atr']:.6f} ATR"
            )

            print(
                f"Negative fraction: "
                f"{stats['negative_pair_fraction']:.4f}"
            )

            print(
                f"Positive fraction: "
                f"{stats['positive_pair_fraction']:.4f}"
            )

            # Separation distribution within retained pairs.

            separation_rows.append({
                "threshold": threshold,
                "horizon_candles": horizon,
                "maximum_separation_candles": maximum,
                "minimum_separation": (
                    selected["absolute_separation"].min()
                ),
                "median_separation": (
                    selected["absolute_separation"].median()
                ),
                "mean_separation": (
                    selected["absolute_separation"].mean()
                ),
                "maximum_observed_separation": (
                    selected["absolute_separation"].max()
                ),
            })

            # Pair-level audit.

            audit_rows.append({
                "threshold": threshold,
                "horizon_candles": horizon,
                "maximum_separation_candles": maximum,
                "retained_pairs": len(selected),
                "unique_treatment_indices": (
                    selected["treatment_index"].nunique()
                ),
                "unique_control_indices": (
                    selected["control_index"].nunique()
                ),
                "unique_time_blocks": (
                    selected["time_block"].nunique()
                ),
                "minimum_block": (
                    selected["time_block"].min()
                ),
                "maximum_block": (
                    selected["time_block"].max()
                ),
            })

    return (
        summary_rows,
        separation_rows,
        audit_rows
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print("ATLAS V21.2.7.4")
    print("TIGHT TEMPORAL SEPARATION SENSITIVITY")
    print("=" * 100)

    print(
        f"\nEvent: {EVENT_TYPE} / {EVENT_SIDE}"
    )

    print(
        f"Specification: {SPECIFICATION}"
    )

    print(
        f"Separation limits: {MAX_SEPARATIONS}"
    )

    all_summary = []
    all_separation = []
    all_audits = []

    for threshold in THRESHOLDS:

        (
            summary_rows,
            separation_rows,
            audit_rows
        ) = analyze_threshold(threshold)

        all_summary.extend(summary_rows)
        all_separation.extend(separation_rows)
        all_audits.extend(audit_rows)

    summary_df = pd.DataFrame(
        all_summary
    )

    separation_df = pd.DataFrame(
        all_separation
    )

    audit_df = pd.DataFrame(
        all_audits
    )

    summary_path = (
        OUTPUT_DIR
        / "v21_2_7_4_separation_summary.csv"
    )

    separation_path = (
        OUTPUT_DIR
        / "v21_2_7_4_separation_distribution.csv"
    )

    audit_path = (
        OUTPUT_DIR
        / "v21_2_7_4_pair_audit.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    separation_df.to_csv(
        separation_path,
        index=False
    )

    audit_df.to_csv(
        audit_path,
        index=False
    )

    manifest = {
        "analysis": "ATLAS V21.2.7.4",
        "description": (
            "Sensitivity analysis restricting existing matched "
            "pairs by absolute treatment-control temporal separation."
        ),
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "input_directory": str(INPUT_DIR),
        "output_directory": str(OUTPUT_DIR),
        "thresholds": THRESHOLDS,
        "horizons": HORIZONS,
        "event_type": EVENT_TYPE,
        "event_side": EVENT_SIDE,
        "specification": SPECIFICATION,
        "maximum_separations_candles": MAX_SEPARATIONS,
        "maximum_separations_minutes": [
            value * 5
            for value in MAX_SEPARATIONS
        ],
        "method": (
            "Existing matched pairs are retained only when their "
            "absolute treatment-control index separation is no "
            "greater than the specified limit. Original matching "
            "assignments are not changed."
        ),
        "interpretation_warning": (
            "This is a restriction sensitivity analysis, not "
            "a fresh matching procedure. It does not establish "
            "causality or remove all temporal confounding. "
            "Results across separation limits are nested and "
            "not independent replications."
        ),
        "outputs": [
            str(summary_path),
            str(separation_path),
            str(audit_path),
        ],
    }

    manifest_path = (
        OUTPUT_DIR
        / "v21_2_7_4_manifest.json"
    )

    with open(
        manifest_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4
        )

    print("\n" + "=" * 100)
    print("V21.2.7.4 COMPLETE")
    print("=" * 100)

    print(
        f"\nSummary: {summary_path}"
    )

    print(
        f"Separation distribution: {separation_path}"
    )

    print(
        f"Pair audit: {audit_path}"
    )

    print(
        f"Manifest: {manifest_path}"
    )

    print("\nSUMMARY TABLE")

    if not summary_df.empty:

        print(
            summary_df[
                [
                    "threshold",
                    "horizon_candles",
                    "maximum_separation_candles",
                    "matched_pairs",
                    "mean_difference_atr",
                    "median_difference_atr",
                    "trimmed_mean_05_atr",
                    "trimmed_mean_10_atr",
                    "negative_pair_fraction",
                ]
            ].to_string(index=False)
        )


if __name__ == "__main__":

    main()