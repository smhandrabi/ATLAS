import pandas as pd
import numpy as np
from pathlib import Path

import candle_features as cf
import validate_signals as validation


# ==========================================
# CONFIGURATION
# ==========================================

OUTPUT_DIR = Path("data/processed")

ZONE_HISTORY_FILE = OUTPUT_DIR / "zone_history.csv"
PAIR_FILE = OUTPUT_DIR / "zone_clustering_pairs.csv"
CANDLE_SUMMARY_FILE = OUTPUT_DIR / "zone_clustering_by_candle.csv"

# Distances are measured between zone centres, divided by
# the ATR of the candle on which both zones coexist.
DISTANCE_BUCKETS = [0.25, 0.5, 1.0, 2.0]


# ==========================================
# CAPTURE ZONE SNAPSHOTS WITHOUT EDITING ATLAS
# ==========================================

def install_zone_snapshot_capture():

    original_detect = cf.detect_zone_breakouts
    snapshots = []

    def capture_then_detect(
        zones,
        current_index,
        current_close,
        current_atr
    ):
        # This function is called after:
        # 1. Expired events have been removed.
        # 2. Existing zones have been recalculated.
        # 3. Newly confirmed swing events have been added.
        #
        # Capture the zone state immediately before the original
        # breakout detector evaluates the current candle.

        for zone in zones:
            snapshots.append({
                "index": current_index,
                "zone_id": zone["id"],
                "zone_type": zone["type"],
                "status": zone["status"],
                "created_index": zone["created_index"],
                "last_event_index": zone["last_event_index"],
                "lower": zone["lower"],
                "upper": zone["upper"],
                "middle": zone["middle"],
                "touches": zone["touches"],
                "tolerance": zone["tolerance"],
                "event_count": len(zone["events"]),
                "breakout_monitor_status": zone["breakout_monitor_status"],
                "retest_status": zone["retest_status"],
                "breakout_confirmation_index": zone["breakout_confirmation_index"],
                "retest_confirmation_index": zone["retest_confirmation_index"]
            })

        # Run the original function exactly once and return its
        # original result. No signal logic is changed.
        return original_detect(
            zones,
            current_index,
            current_close,
            current_atr
        )

    cf.detect_zone_breakouts = capture_then_detect

    return snapshots, original_detect


# ==========================================
# BUILD HISTORICAL ZONE SNAPSHOTS
# ==========================================

def build_zone_history():

    snapshots, original_detect = install_zone_snapshot_capture()

    try:
        # Reuse the exact preparation pipeline used for signal validation.
        df = validation.prepare_data()
    finally:
        # Restore the original function even if preparation fails.
        cf.detect_zone_breakouts = original_detect

    if not snapshots:
        raise RuntimeError(
            "No zone snapshots were captured. "
            "Check that calculate_support_resistance_zones() "
            "calls detect_zone_breakouts()."
        )

    history = pd.DataFrame(snapshots)

    history["time"] = history["index"].map(df["time"])
    history["close"] = history["index"].map(df["close"])
    history["atr"] = history["index"].map(df["atr_14"])

    history["zone_width"] = history["upper"] - history["lower"]

    history["zone_age_bars"] = (
        history["index"] - history["created_index"]
    )

    history["bars_since_last_event"] = (
        history["index"] - history["last_event_index"]
    )

    history["width_atr"] = (
        history["zone_width"] /
        history["atr"].replace(0, np.nan)
    )

    return df, history


# ==========================================
# ANALYSE SIMULTANEOUSLY PRESENT ACTIVE ZONES
# ==========================================

def build_pair_diagnostics(history):

    active = history[
        history["status"] == "active"
    ].copy()

    pair_rows = []

    for index, candle_zones in active.groupby("index", sort=True):

        zones = candle_zones.to_dict("records")

        if len(zones) < 2:
            continue

        atr = zones[0]["atr"]

        if not np.isfinite(atr) or atr <= 0:
            continue

        for i in range(len(zones)):
            for j in range(i + 1, len(zones)):

                first = zones[i]
                second = zones[j]

                # Distance between interval boundaries.
                # Zero means the intervals overlap or touch.
                interval_gap = max(
                    0.0,
                    max(first["lower"], second["lower"]) -
                    min(first["upper"], second["upper"])
                )

                centre_distance = abs(
                    first["middle"] - second["middle"]
                )

                pair_rows.append({
                    "index": index,
                    "time": first["time"],
                    "atr": atr,
                    "zone_id_1": first["zone_id"],
                    "zone_id_2": second["zone_id"],
                    "zone_type_1": first["zone_type"],
                    "zone_type_2": second["zone_type"],
                    "touches_1": first["touches"],
                    "touches_2": second["touches"],
                    "lower_1": first["lower"],
                    "upper_1": first["upper"],
                    "middle_1": first["middle"],
                    "lower_2": second["lower"],
                    "upper_2": second["upper"],
                    "middle_2": second["middle"],
                    "same_type": first["zone_type"] == second["zone_type"],
                    "intervals_overlap": interval_gap == 0,
                    "interval_gap": interval_gap,
                    "interval_gap_atr": interval_gap / atr,
                    "centre_distance": centre_distance,
                    "centre_distance_atr": centre_distance / atr
                })

    return pd.DataFrame(pair_rows)


# ==========================================
# PER-CANDLE SUMMARY
# ==========================================

def build_candle_summary(history, pairs):

    rows = []

    grouped = history.groupby("index", sort=True)

    pair_groups = {}
    if not pairs.empty:
        pair_groups = {
            index: group
            for index, group in pairs.groupby("index")
        }

    for index, zones in grouped:

        active = zones[zones["status"] == "active"]

        support_count = int(
            (active["zone_type"] == "support").sum()
        )

        resistance_count = int(
            (active["zone_type"] == "resistance").sum()
        )

        monitoring_count = int(
            (
                (zones["breakout_monitor_status"] == "Monitoring") |
                (zones["retest_status"].isin([
                    "Waiting for Retest",
                    "Retest Detected"
                ]))
            ).sum()
        )

        pair_group = pair_groups.get(index)

        if pair_group is None:
            overlapping_pairs = 0
            close_025 = 0
            close_050 = 0
            close_100 = 0
            minimum_centre_distance_atr = np.nan
        else:
            overlapping_pairs = int(
                pair_group["intervals_overlap"].sum()
            )
            close_025 = int(
                (pair_group["centre_distance_atr"] <= 0.25).sum()
            )
            close_050 = int(
                (pair_group["centre_distance_atr"] <= 0.50).sum()
            )
            close_100 = int(
                (pair_group["centre_distance_atr"] <= 1.00).sum()
            )
            minimum_centre_distance_atr = (
                pair_group["centre_distance_atr"].min()
            )

        first = zones.iloc[0]

        rows.append({
            "index": index,
            "time": first["time"],
            "close": first["close"],
            "atr": first["atr"],
            "active_zone_count": len(active),
            "active_support_count": support_count,
            "active_resistance_count": resistance_count,
            "retained_monitoring_zone_count": monitoring_count,
            "simultaneous_overlapping_pairs": overlapping_pairs,
            "pairs_with_centres_within_025_atr": close_025,
            "pairs_with_centres_within_050_atr": close_050,
            "pairs_with_centres_within_100_atr": close_100,
            "nearest_pair_centre_distance_atr": minimum_centre_distance_atr
        })

    return pd.DataFrame(rows)


# ==========================================
# PRINT REPORT
# ==========================================

def display_report(history, pairs, candle_summary):

    active = history[history["status"] == "active"]

    print("\nTIME-AWARE ZONE CLUSTERING DIAGNOSTIC")
    print("=" * 75)

    print("Historical candles processed:", candle_summary["index"].nunique())
    print("Zone snapshot records:", len(history))
    print("Unique zone IDs:", history["zone_id"].nunique())
    print("Active-zone snapshot records:", len(active))
    print("Retained monitoring snapshot records:", int(
        (
            (history["breakout_monitor_status"] == "Monitoring") |
            (history["retest_status"].isin([
                "Waiting for Retest",
                "Retest Detected"
            ]))
        ).sum()
    ))

    print("\nACTIVE ZONE COUNTS PER CANDLE")
    print("-" * 75)

    print(
        candle_summary[
            [
                "active_zone_count",
                "active_support_count",
                "active_resistance_count"
            ]
        ].describe().round(2).to_string()
    )

    if pairs.empty:
        print("\nNo candle contained two or more active zones.")
        return

    print("\nSIMULTANEOUS ACTIVE-ZONE PAIRS")
    print("-" * 75)

    print("Total simultaneous pairs:", len(pairs))
    print(
        "Overlapping zone pairs:",
        int(pairs["intervals_overlap"].sum())
    )

    print("\nCENTRE DISTANCE BETWEEN SIMULTANEOUS ZONES (ATR)")
    print("-" * 75)

    print(
        pairs["centre_distance_atr"]
        .describe(percentiles=[0.25, 0.50, 0.75, 0.90, 0.95])
        .round(3)
        .to_string()
    )

    print("\nPAIR COUNTS BY CENTRE DISTANCE")
    print("-" * 75)

    distance = pairs["centre_distance_atr"]

    buckets = [
        ("<= 0.25 ATR", distance <= 0.25),
        ("0.25-0.50 ATR", (distance > 0.25) & (distance <= 0.50)),
        ("0.50-1.00 ATR", (distance > 0.50) & (distance <= 1.00)),
        ("1.00-2.00 ATR", (distance > 1.00) & (distance <= 2.00)),
        ("> 2.00 ATR", distance > 2.00)
    ]

    for label, mask in buckets:
        count = int(mask.sum())
        percentage = count / len(pairs) * 100
        print(f"{label:18} {count:8} ({percentage:6.2f}%)")

    print("\nSAME-TYPE VS CROSS-TYPE PAIRS")
    print("-" * 75)

    print(
        pairs.groupby("same_type")["centre_distance_atr"]
        .agg(["count", "median", "mean"])
        .round(3)
        .to_string()
    )

    print("\nMOST FREQUENTLY COEXISTING CLOSE PAIRS")
    print("-" * 75)

    close_pairs = pairs[
        pairs["centre_distance_atr"] <= 0.25
    ]

    if close_pairs.empty:
        print("No pairs with centres within 0.25 ATR.")
    else:
        recurring = (
            close_pairs.groupby(
                ["zone_id_1", "zone_id_2", "zone_type_1", "zone_type_2"]
            )
            .agg(
                simultaneous_candles=("index", "nunique"),
                median_centre_distance_atr=("centre_distance_atr", "median"),
                median_interval_gap_atr=("interval_gap_atr", "median")
            )
            .reset_index()
            .sort_values(
                ["simultaneous_candles", "median_centre_distance_atr"],
                ascending=[False, True]
            )
            .head(20)
        )

        print(recurring.round(3).to_string(index=False))


# ==========================================
# MAIN
# ==========================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Capturing historical zone states...")

    df, history = build_zone_history()

    print("Building simultaneous zone-pair diagnostics...")

    pairs = build_pair_diagnostics(history)

    print("Building per-candle summary...")

    candle_summary = build_candle_summary(history, pairs)

    history.to_csv(
        ZONE_HISTORY_FILE,
        index=False
    )

    pairs.to_csv(
        PAIR_FILE,
        index=False
    )

    candle_summary.to_csv(
        CANDLE_SUMMARY_FILE,
        index=False
    )

    display_report(
        history,
        pairs,
        candle_summary
    )

    print("\nFILES SAVED")
    print("=" * 75)
    print(ZONE_HISTORY_FILE)
    print(PAIR_FILE)
    print(CANDLE_SUMMARY_FILE)

    print("\nZone clustering diagnostic completed.")


if __name__ == "__main__":
    main()
