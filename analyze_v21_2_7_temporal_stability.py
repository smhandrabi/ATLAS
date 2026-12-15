from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V21.2.7
# TEMPORAL STABILITY ANALYSIS
# ============================================================

ROOT = Path("data/processed/v21/v21_2")

INPUT_DIR = (
    ROOT
    / "matched_controls_v21_2_6_1"
    / "audits"
)

OUTPUT_DIR = (
    ROOT
    / "v21_2_7_temporal_stability"
)

BLOCK_OUTPUT_DIR = OUTPUT_DIR / "block_results"
SUMMARY_OUTPUT_DIR = OUTPUT_DIR / "summaries"

THRESHOLDS = [25, 35]

EVENT_TYPE = "APPROACH_050"
EVENT_SIDE = "FROM_BELOW"

SPECIFICATION = "TOTAL_ASSOCIATION"

HORIZONS = [3, 6]

OUTCOME_COLUMN = "difference_forward_return_atr"


# ============================================================
# DIRECTORIES
# ============================================================

def make_directories():

    BLOCK_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    SUMMARY_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# LOAD MATCHED PAIRS
# ============================================================

def load_matched_pairs(threshold):

    path = (
        INPUT_DIR
        / f"v21_2_6_1_matched_pairs_{threshold:03d}.csv"
    )

    print(f"\nLoading: {path}")

    df = pd.read_csv(path)

    required = [
        "threshold",
        "event_type",
        "event_side",
        "specification",
        "horizon_candles",
        "time_block",
        "treatment_index",
        "control_index",
        "difference_forward_return_atr",
        "direction_adjusted_return_difference",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns in {path}: {missing}"
        )

    df["horizon_candles"] = pd.to_numeric(
        df["horizon_candles"],
        errors="raise"
    ).astype(int)

    df["time_block"] = pd.to_numeric(
        df["time_block"],
        errors="raise"
    ).astype(int)

    df[OUTCOME_COLUMN] = pd.to_numeric(
        df[OUTCOME_COLUMN],
        errors="coerce"
    )

    return df


# ============================================================
# FILTER PRIMARY CANDIDATE
# ============================================================

def filter_candidate(df, threshold, horizon):

    selected = df.loc[
        (df["threshold"] == threshold)
        & (df["event_type"] == EVENT_TYPE)
        & (df["event_side"] == EVENT_SIDE)
        & (df["specification"] == SPECIFICATION)
        & (df["horizon_candles"] == horizon)
    ].copy()

    selected = selected.dropna(
        subset=[
            OUTCOME_COLUMN,
            "time_block",
        ]
    )

    return selected


# ============================================================
# BLOCK-LEVEL ANALYSIS
# ============================================================

def calculate_block_results(selected):

    rows = []

    for block, group in selected.groupby(
        "time_block",
        sort=True
    ):

        values = group[
            OUTCOME_COLUMN
        ].to_numpy(dtype=float)

        rows.append({

            "time_block": int(block),

            "matched_pairs": len(group),

            "treatment_index_min": int(
                group["treatment_index"].min()
            ),

            "treatment_index_max": int(
                group["treatment_index"].max()
            ),

            "control_index_min": int(
                group["control_index"].min()
            ),

            "control_index_max": int(
                group["control_index"].max()
            ),

            "mean_return_difference_atr": float(
                np.mean(values)
            ),

            "median_return_difference_atr": float(
                np.median(values)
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

        })

    return pd.DataFrame(rows)


# ============================================================
# LEAVE-ONE-BLOCK-OUT ANALYSIS
# ============================================================

def calculate_leave_one_block_out(selected):

    overall_mean = selected[
        OUTCOME_COLUMN
    ].mean()

    rows = []

    for block in sorted(
        selected["time_block"].unique()
    ):

        remaining = selected.loc[
            selected["time_block"] != block
        ]

        if remaining.empty:
            continue

        remaining_mean = remaining[
            OUTCOME_COLUMN
        ].mean()

        rows.append({

            "excluded_block": int(block),

            "remaining_pairs": len(remaining),

            "remaining_blocks": (
                remaining["time_block"].nunique()
            ),

            "original_mean_difference_atr": overall_mean,

            "leave_one_block_out_mean_atr": (
                remaining_mean
            ),

            "change_from_original_atr": (
                remaining_mean - overall_mean
            ),

            "sign_changed": (
                np.sign(remaining_mean)
                != np.sign(overall_mean)
            ),

        })

    return pd.DataFrame(rows)


# ============================================================
# SUMMARY
# ============================================================

def calculate_summary(
    selected,
    block_results,
    loo_results,
    threshold,
    horizon
):

    values = selected[
        OUTCOME_COLUMN
    ].to_numpy(dtype=float)

    block_means = block_results[
        "mean_return_difference_atr"
    ].to_numpy(dtype=float)

    overall_mean = float(
        np.mean(values)
    )

    return {

        "threshold": threshold,

        "event_type": EVENT_TYPE,

        "event_side": EVENT_SIDE,

        "specification": SPECIFICATION,

        "horizon_candles": horizon,

        "matched_pairs": len(selected),

        "unique_time_blocks": (
            selected["time_block"].nunique()
        ),

        "overall_mean_difference_atr": overall_mean,

        "overall_median_difference_atr": float(
            np.median(values)
        ),

        "mean_block_effect_atr": float(
            np.mean(block_means)
        ),

        "median_block_effect_atr": float(
            np.median(block_means)
        ),

        "negative_effect_blocks": int(
            np.sum(block_means < 0)
        ),

        "positive_effect_blocks": int(
            np.sum(block_means > 0)
        ),

        "zero_effect_blocks": int(
            np.sum(block_means == 0)
        ),

        "fraction_negative_blocks": float(
            np.mean(block_means < 0)
        ),

        "fraction_negative_pairs": float(
            np.mean(values < 0)
        ),

        "largest_positive_block_effect_atr": float(
            np.max(block_means)
        ),

        "largest_negative_block_effect_atr": float(
            np.min(block_means)
        ),

        "loo_sign_changes": int(
            loo_results["sign_changed"].sum()
        ),

        "loo_minimum_effect_atr": float(
            loo_results[
                "leave_one_block_out_mean_atr"
            ].min()
        ),

        "loo_maximum_effect_atr": float(
            loo_results[
                "leave_one_block_out_mean_atr"
            ].max()
        ),

    }


# ============================================================
# MAIN
# ============================================================

def main():

    make_directories()

    print("=" * 85)

    print(
        "ATLAS V21.2.7 — TEMPORAL STABILITY ANALYSIS"
    )

    print("=" * 85)

    print(f"Event: {EVENT_TYPE}")

    print(f"Side: {EVENT_SIDE}")

    print(f"Specification: {SPECIFICATION}")

    print(f"Thresholds: {THRESHOLDS}")

    print(f"Horizons: {HORIZONS}")

    all_summaries = []

    for threshold in THRESHOLDS:

        print("\n" + "=" * 85)

        print(
            f"THRESHOLD: {threshold / 100:.2f} ATR"
        )

        print("=" * 85)

        df = load_matched_pairs(threshold)

        for horizon in HORIZONS:

            selected = filter_candidate(
                df,
                threshold,
                horizon
            )

            print(
                f"\nHorizon: {horizon} candles"
            )

            print(
                f"Matched pairs: {len(selected):,}"
            )

            if selected.empty:

                print("No observations found.")

                continue

            block_results = calculate_block_results(
                selected
            )

            loo_results = calculate_leave_one_block_out(
                selected
            )

            summary = calculate_summary(
                selected,
                block_results,
                loo_results,
                threshold,
                horizon
            )

            all_summaries.append(summary)

            prefix = (
                f"v21_2_7_{threshold:03d}_h{horizon:02d}"
            )

            block_path = (
                BLOCK_OUTPUT_DIR
                / f"{prefix}_block_results.csv"
            )

            loo_path = (
                BLOCK_OUTPUT_DIR
                / f"{prefix}_leave_one_block_out.csv"
            )

            pd.DataFrame(
                block_results
            ).to_csv(
                block_path,
                index=False
            )

            loo_results.to_csv(
                loo_path,
                index=False
            )

            print(
                f"Time blocks: "
                f"{summary['unique_time_blocks']}"
            )

            print(
                f"Overall mean difference: "
                f"{summary['overall_mean_difference_atr']:.6f} ATR"
            )

            print(
                f"Negative-effect blocks: "
                f"{summary['negative_effect_blocks']}"
            )

            print(
                f"Positive-effect blocks: "
                f"{summary['positive_effect_blocks']}"
            )

            print(
                f"Fraction negative blocks: "
                f"{summary['fraction_negative_blocks']:.3f}"
            )

            print(
                f"Leave-one-block-out sign changes: "
                f"{summary['loo_sign_changes']}"
            )

            print(
                f"LOO minimum effect: "
                f"{summary['loo_minimum_effect_atr']:.6f}"
            )

            print(
                f"LOO maximum effect: "
                f"{summary['loo_maximum_effect_atr']:.6f}"
            )

            print(f"Saved: {block_path}")

            print(f"Saved: {loo_path}")

    summary_df = pd.DataFrame(
        all_summaries
    )

    summary_path = (
        SUMMARY_OUTPUT_DIR
        / "v21_2_7_temporal_stability_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    print("\n" + "=" * 85)

    print("V21.2.7 COMPLETE")

    print("=" * 85)

    print(
        summary_df.to_string(index=False)
    )

    print(
        f"\nSummary saved: {summary_path}"
    )


if __name__ == "__main__":

    main()