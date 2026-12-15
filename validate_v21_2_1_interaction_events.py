from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V21.2.2
# REGION INTERACTION EVENT INTEGRITY VALIDATION
# ============================================================

BASE_DIR = Path("data/processed/v21/v21_2")

EVENT_DIR = BASE_DIR / "interaction_events"
AUDIT_DIR = BASE_DIR / "audits"

THRESHOLDS = ["015", "025", "035"]

APPROACH_PAIRS = [
    ("approach_025_from_below",
     "approach_050_from_below",
     "approach_100_from_below"),

    ("approach_025_from_above",
     "approach_050_from_above",
     "approach_100_from_above"),
]

BOOLEAN_COLUMNS = [
    "previous_close_below",
    "previous_close_above",
    "previous_close_inside",
    "moving_closer_from_below",
    "moving_closer_from_above",
    "approach_025_from_below",
    "approach_025_from_above",
    "approach_050_from_below",
    "approach_050_from_above",
    "approach_100_from_below",
    "approach_100_from_above",
    "touch",
    "started_inside_touch",
    "entry_from_below",
    "entry_from_above",
    "rejection_from_below",
    "rejection_from_above",
    "reaches_far_boundary_from_below",
    "reaches_far_boundary_from_above",
    "spans_entire_region_from_below",
    "spans_entire_region_from_above",
    "close_above_region",
    "close_below_region",
    "close_inside_region",
    "close_through_from_below",
    "close_through_from_above",
    "zero_width_region",
]

REQUIRED_COLUMNS = [
    "index",
    "time",
    "region_id",
    "target_index",
    "previous_index",
    "previous_time",
    "interaction_time",
    "previous_close",
    "interaction_open",
    "interaction_high",
    "interaction_low",
    "interaction_close",
    "lower",
    "upper",
    "middle",
    "width",
    "width_atr",
    "atr",
    "previous_segment_id",
    "interaction_segment_id",
    "interaction_is_contiguous",
    "interaction_class",
    "penetration_fraction",
    "penetration_depth_from_below_atr",
    "penetration_depth_from_above_atr",
] + BOOLEAN_COLUMNS


# ============================================================
# UTILITIES
# ============================================================

def record_check(rows, threshold, name, passed, failures, details=""):

    rows.append({
        "threshold": threshold,
        "check": name,
        "passed": bool(passed),
        "failure_count": int(failures),
        "details": details,
    })


def parse_boolean_columns(df):

    for column in BOOLEAN_COLUMNS:

        if column not in df.columns:
            continue

        if df[column].dtype == bool:
            continue

        if pd.api.types.is_numeric_dtype(df[column]):

            df[column] = df[column].map({
                1: True,
                0: False,
            })

        else:

            values = (
                df[column]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            df[column] = values.map({
                "true": True,
                "false": False,
                "1": True,
                "0": False,
            })

        if df[column].isna().any():

            raise ValueError(
                f"Invalid boolean values in {column}"
            )

        df[column] = df[column].astype(bool)

    return df


def add_check(rows, threshold, name, condition, details=""):

    condition = np.asarray(condition, dtype=bool)

    failures = int((~condition).sum())

    record_check(
        rows,
        threshold,
        name,
        failures == 0,
        failures,
        details,
    )


# ============================================================
# LOAD DATA
# ============================================================

def load_dataset(threshold):

    path = (
        EVENT_DIR
        / f"v21_2_1_interaction_events_{threshold}.csv"
    )

    print(f"\nLoading {path.name}")

    if not path.exists():

        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"{threshold}: Missing columns: {missing_columns}"
        )

    df["time"] = pd.to_datetime(
        df["time"],
        utc=True,
        errors="coerce"
    )

    df["previous_time"] = pd.to_datetime(
        df["previous_time"],
        utc=True,
        errors="coerce"
    )

    df["interaction_time"] = pd.to_datetime(
        df["interaction_time"],
        utc=True,
        errors="coerce"
    )

    df = parse_boolean_columns(df)

    return df


# ============================================================
# BASIC DATA INTEGRITY
# ============================================================

def validate_basic_integrity(df, threshold, checks):

    # Required fields must not be missing.

    required_non_null = [
        "index",
        "time",
        "region_id",
        "target_index",
        "previous_index",
        "previous_time",
        "interaction_time",
        "previous_close",
        "interaction_open",
        "interaction_high",
        "interaction_low",
        "interaction_close",
        "lower",
        "upper",
        "middle",
        "width",
        "atr",
        "previous_segment_id",
        "interaction_segment_id",
        "interaction_class",
    ]

    missing_count = int(
        df[required_non_null].isna().any(axis=1).sum()
    )

    add_check(
        checks,
        threshold,
        "Required fields contain no missing values",
        df[required_non_null].notna().all(axis=1),
    )

    # Unique region-candle observations.

    duplicate_key = df.duplicated(
        ["target_index", "region_id"],
        keep=False
    )

    add_check(
        checks,
        threshold,
        "No duplicate region-candle observations",
        ~duplicate_key,
    )

    # Indices.

    add_check(
        checks,
        threshold,
        "Previous index precedes target index",
        df["target_index"] == df["previous_index"] + 1,
    )

    add_check(
        checks,
        threshold,
        "Region snapshot index matches previous index",
        df["index"] == df["previous_index"],
    )

    # Timestamps.

    add_check(
        checks,
        threshold,
        "Region timestamp matches previous candle",
        df["time"] == df["previous_time"],
    )

    elapsed = (
        df["interaction_time"]
        - df["previous_time"]
    )

    add_check(
        checks,
        threshold,
        "Interaction interval is exactly five minutes",
        elapsed == pd.Timedelta(minutes=5),
    )

    add_check(
        checks,
        threshold,
        "Interaction candles are marked contiguous",
        df["interaction_is_contiguous"],
    )

    add_check(
        checks,
        threshold,
        "Previous and interaction candles share segment",
        (
            df["previous_segment_id"]
            == df["interaction_segment_id"]
        ),
    )

    # OHLC.

    valid_ohlc = (
        (df["interaction_high"] >= df["interaction_low"])
        & (df["interaction_high"] >= df["interaction_open"])
        & (df["interaction_high"] >= df["interaction_close"])
        & (df["interaction_low"] <= df["interaction_open"])
        & (df["interaction_low"] <= df["interaction_close"])
    )

    add_check(
        checks,
        threshold,
        "Valid interaction candle OHLC",
        valid_ohlc,
    )

    # Region geometry.

    valid_geometry = (
        (df["lower"] <= df["upper"])
        & (df["atr"] > 0)
        & np.isclose(
            df["width"],
            df["upper"] - df["lower"],
            atol=1e-8,
            rtol=1e-8
        )
        & np.isclose(
            df["middle"],
            (df["lower"] + df["upper"]) / 2,
            atol=1e-8,
            rtol=1e-8
        )
    )

    add_check(
        checks,
        threshold,
        "Region geometry is internally consistent",
        valid_geometry,
    )

    # Zero-width indicator.

    add_check(
        checks,
        threshold,
        "Zero-width indicator is correct",
        df["zero_width_region"]
        == (df["upper"] == df["lower"]),
    )

    # Penetration fraction.

    penetration = df["penetration_fraction"]

    valid_penetration = (
        penetration.isna()
        | (
            (penetration >= -1e-10)
            & (penetration <= 1 + 1e-10)
        )
    )

    add_check(
        checks,
        threshold,
        "Penetration fraction is within valid bounds",
        valid_penetration,
    )

    add_check(
        checks,
        threshold,
        "Zero-width penetration fraction is undefined",
        (
            ~df["zero_width_region"]
            | penetration.isna()
        ),
    )

    # Event columns must not contain missing values.

    add_check(
        checks,
        threshold,
        "Boolean event columns contain no missing values",
        df[BOOLEAN_COLUMNS].notna().all(axis=1),
    )

    return {
        "observations": len(df),
        "missing_required_rows": missing_count,
        "duplicate_observations": int(duplicate_key.sum()),
        "unique_interaction_candles": int(
            df["target_index"].nunique()
        ),
        "unique_regions": int(
            df["region_id"].nunique()
        ),
        "zero_width_regions": int(
            df["zero_width_region"].sum()
        ),
    }


# ============================================================
# EVENT LOGIC VALIDATION
# ============================================================

def validate_event_logic(df, threshold, checks):

    # --------------------------------------------------------
    # 1. APPROACH THRESHOLD NESTING
    # --------------------------------------------------------

    for small, medium, large in APPROACH_PAIRS:

        add_check(
            checks,
            threshold,
            f"{small} is a subset of {medium}",
            (~df[small]) | df[medium],
        )

        add_check(
            checks,
            threshold,
            f"{medium} is a subset of {large}",
            (~df[medium]) | df[large],
        )

    # Approaches must be moving-closer events.

    add_check(
        checks,
        threshold,
        "Below approaches require moving closer",
        (~df["approach_025_from_below"])
        | df["moving_closer_from_below"],
    )

    add_check(
        checks,
        threshold,
        "Above approaches require moving closer",
        (~df["approach_025_from_above"])
        | df["moving_closer_from_above"],
    )

    # --------------------------------------------------------
    # 2. PRICE POSITION
    # --------------------------------------------------------

    add_check(
        checks,
        threshold,
        "Below and above positions are mutually exclusive",
        ~(
            df["previous_close_below"]
            & df["previous_close_above"]
        ),
    )

    add_check(
        checks,
        threshold,
        "Inside position excludes outside positions",
        ~(
            df["previous_close_inside"]
            & (
                df["previous_close_below"]
                | df["previous_close_above"]
            )
        ),
    )

    # --------------------------------------------------------
    # 3. TOUCH AND ENTRY RELATIONSHIPS
    # --------------------------------------------------------

    expected_touch = (
        df["entry_from_below"]
        | df["entry_from_above"]
        | df["started_inside_touch"]
    )

    add_check(
        checks,
        threshold,
        "Touch equals entry events plus started-inside touch",
        df["touch"] == expected_touch,
    )

    add_check(
        checks,
        threshold,
        "Entry from below requires previous close below",
        (~df["entry_from_below"])
        | df["previous_close_below"],
    )

    add_check(
        checks,
        threshold,
        "Entry from above requires previous close above",
        (~df["entry_from_above"])
        | df["previous_close_above"],
    )

    add_check(
        checks,
        threshold,
        "Entry directions are mutually exclusive",
        ~(
            df["entry_from_below"]
            & df["entry_from_above"]
        ),
    )

    add_check(
        checks,
        threshold,
        "Started-inside touch requires previous close inside",
        (~df["started_inside_touch"])
        | df["previous_close_inside"],
    )

    # --------------------------------------------------------
    # 4. REJECTION RELATIONSHIPS
    # --------------------------------------------------------

    add_check(
        checks,
        threshold,
        "Below rejection requires entry from below",
        (~df["rejection_from_below"])
        | df["entry_from_below"],
    )

    add_check(
        checks,
        threshold,
        "Above rejection requires entry from above",
        (~df["rejection_from_above"])
        | df["entry_from_above"],
    )

    add_check(
        checks,
        threshold,
        "Below rejection and close-through are exclusive",
        ~(
            df["rejection_from_below"]
            & df["close_through_from_below"]
        ),
    )

    add_check(
        checks,
        threshold,
        "Above rejection and close-through are exclusive",
        ~(
            df["rejection_from_above"]
            & df["close_through_from_above"]
        ),
    )

    # --------------------------------------------------------
    # 5. FAR-BOUNDARY AND FULL-SPAN RELATIONSHIPS
    # --------------------------------------------------------

    add_check(
        checks,
        threshold,
        "Below far-boundary reach requires entry",
        (~df["reaches_far_boundary_from_below"])
        | df["entry_from_below"],
    )

    add_check(
        checks,
        threshold,
        "Above far-boundary reach requires entry",
        (~df["reaches_far_boundary_from_above"])
        | df["entry_from_above"],
    )

    add_check(
        checks,
        threshold,
        "Below full-span event requires far-boundary reach",
        (~df["spans_entire_region_from_below"])
        | df["reaches_far_boundary_from_below"],
    )

    add_check(
        checks,
        threshold,
        "Above full-span event requires far-boundary reach",
        (~df["spans_entire_region_from_above"])
        | df["reaches_far_boundary_from_above"],
    )

    # Recalculate full-span definitions directly from OHLC.

    expected_span = (
        df["entry_from_below"]
        & (df["interaction_high"] >= df["upper"])
        & (df["interaction_low"] <= df["lower"])
    )

    add_check(
        checks,
        threshold,
        "Below full-span event matches OHLC definition",
        df["spans_entire_region_from_below"]
        == expected_span,
    )

    expected_span_above = (
        df["entry_from_above"]
        & (df["interaction_high"] >= df["upper"])
        & (df["interaction_low"] <= df["lower"])
    )

    add_check(
        checks,
        threshold,
        "Above full-span event matches OHLC definition",
        df["spans_entire_region_from_above"]
        == expected_span_above,
    )

    # --------------------------------------------------------
    # 6. CLOSE-THROUGH RELATIONSHIPS
    # --------------------------------------------------------

    expected_close_through_below = (
        df["entry_from_below"]
        & (df["interaction_close"] > df["upper"])
    )

    expected_close_through_above = (
        df["entry_from_above"]
        & (df["interaction_close"] < df["lower"])
    )

    add_check(
        checks,
        threshold,
        "Below close-through matches OHLC definition",
        df["close_through_from_below"]
        == expected_close_through_below,
    )

    add_check(
        checks,
        threshold,
        "Above close-through matches OHLC definition",
        df["close_through_from_above"]
        == expected_close_through_above,
    )

    # --------------------------------------------------------
    # 7. REJECTION OHLC DEFINITIONS
    # --------------------------------------------------------

    expected_rejection_below = (
        df["entry_from_below"]
        & (df["interaction_close"] < df["lower"])
    )

    expected_rejection_above = (
        df["entry_from_above"]
        & (df["interaction_close"] > df["upper"])
    )

    add_check(
        checks,
        threshold,
        "Below rejection matches OHLC definition",
        df["rejection_from_below"]
        == expected_rejection_below,
    )

    add_check(
        checks,
        threshold,
        "Above rejection matches OHLC definition",
        df["rejection_from_above"]
        == expected_rejection_above,
    )

    # --------------------------------------------------------
    # 8. ZERO-WIDTH REGIONS
    # --------------------------------------------------------

    zero_width = df["zero_width_region"]

    add_check(
        checks,
        threshold,
        "Zero-width regions are retained",
        df.loc[zero_width, "width"] == 0,
    )

    return


# ============================================================
# INTERACTION CLASS VALIDATION
# ============================================================

def validate_interaction_classes(df, threshold, checks):

    # Reconstruct the exact priority used by V21.2.1.

    previous_below = df["previous_close_below"]
    previous_above = df["previous_close_above"]
    previous_inside = df["previous_close_inside"]

    moving_below = df["moving_closer_from_below"]
    moving_above = df["moving_closer_from_above"]

    entry_below = df["entry_from_below"]
    entry_above = df["entry_from_above"]

    rejection_below = df["rejection_from_below"]
    rejection_above = df["rejection_from_above"]

    close_through_below = df["close_through_from_below"]
    close_through_above = df["close_through_from_above"]

    expected = np.full(
        len(df),
        "NO_INTERACTION",
        dtype=object
    )

    expected[previous_inside] = "STARTED_INSIDE_REGION"

    expected[moving_below] = "MOVING_CLOSER_FROM_BELOW"

    expected[moving_above] = "MOVING_CLOSER_FROM_ABOVE"

    expected[entry_below] = "ENTRY_FROM_BELOW"

    expected[entry_above] = "ENTRY_FROM_ABOVE"

    expected[rejection_below] = (
        "SAME_SIDE_CLOSE_AFTER_ENTRY_FROM_BELOW"
    )

    expected[rejection_above] = (
        "SAME_SIDE_CLOSE_AFTER_ENTRY_FROM_ABOVE"
    )

    expected[close_through_below] = (
        "CLOSE_THROUGH_FROM_BELOW"
    )

    expected[close_through_above] = (
        "CLOSE_THROUGH_FROM_ABOVE"
    )

    add_check(
        checks,
        threshold,
        "Interaction class matches priority rules",
        df["interaction_class"].to_numpy() == expected,
    )


# ============================================================
# THRESHOLD SUMMARY
# ============================================================

def build_threshold_summary(datasets):

    rows = []

    for threshold, df in datasets.items():

        rows.append({

            "threshold": threshold,

            "observations": len(df),

            "unique_interaction_candles": (
                df["target_index"].nunique()
            ),

            "unique_regions": (
                df["region_id"].nunique()
            ),

            "mean_regions_per_interaction_candle": (
                len(df) / df["target_index"].nunique()
            ),

            "touch_events": int(df["touch"].sum()),

            "entry_from_below": int(
                df["entry_from_below"].sum()
            ),

            "entry_from_above": int(
                df["entry_from_above"].sum()
            ),

            "rejection_from_below": int(
                df["rejection_from_below"].sum()
            ),

            "rejection_from_above": int(
                df["rejection_from_above"].sum()
            ),

            "close_through_from_below": int(
                df["close_through_from_below"].sum()
            ),

            "close_through_from_above": int(
                df["close_through_from_above"].sum()
            ),

            "approach_025_below": int(
                df["approach_025_from_below"].sum()
            ),

            "approach_050_below": int(
                df["approach_050_from_below"].sum()
            ),

            "approach_100_below": int(
                df["approach_100_from_below"].sum()
            ),

            "approach_025_above": int(
                df["approach_025_from_above"].sum()
            ),

            "approach_050_above": int(
                df["approach_050_from_above"].sum()
            ),

            "approach_100_above": int(
                df["approach_100_from_above"].sum()
            ),

            "zero_width_regions": int(
                df["zero_width_region"].sum()
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 76)

    print(
        "ATLAS V21.2.2 - EVENT INTEGRITY VALIDATION"
    )

    print("=" * 76)

    AUDIT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_checks = []

    datasets = {}

    summaries = {}

    for threshold in THRESHOLDS:

        print("\n" + "=" * 76)

        print(
            f"VALIDATING THRESHOLD {threshold}"
        )

        print("=" * 76)

        df = load_dataset(threshold)

        datasets[threshold] = df

        summary = validate_basic_integrity(
            df,
            threshold,
            all_checks
        )

        validate_event_logic(
            df,
            threshold,
            all_checks
        )

        validate_interaction_classes(
            df,
            threshold,
            all_checks
        )

        summaries[threshold] = summary

        print(
            f"Observations: {len(df):,}"
        )

        print(
            f"Unique interaction candles: "
            f"{summary['unique_interaction_candles']:,}"
        )

        print(
            f"Unique regions: "
            f"{summary['unique_regions']:,}"
        )

    # --------------------------------------------------------
    # BUILD REPORTS
    # --------------------------------------------------------

    checks_df = pd.DataFrame(all_checks)

    threshold_summary = build_threshold_summary(
        datasets
    )

    # --------------------------------------------------------
    # SAVE CSV REPORTS
    # --------------------------------------------------------

    integrity_path = (
        AUDIT_DIR
        / "v21_2_2_integrity_audit.csv"
    )

    comparison_path = (
        AUDIT_DIR
        / "v21_2_2_threshold_comparison.csv"
    )

    checks_df.to_csv(
        integrity_path,
        index=False
    )

    threshold_summary.to_csv(
        comparison_path,
        index=False
    )

    # --------------------------------------------------------
    # JSON REPORT
    # --------------------------------------------------------

    failed_checks = checks_df.loc[
        ~checks_df["passed"]
    ]

    report = {

        "project": "ATLAS",

        "version": "V21.2.2",

        "purpose": (
            "Independent integrity validation of V21.2.1 "
            "region interaction event datasets."
        ),

        "thresholds": THRESHOLDS,

        "datasets": summaries,

        "total_checks": len(checks_df),

        "passed_checks": int(
            checks_df["passed"].sum()
        ),

        "failed_checks": len(failed_checks),

        "overall_status": (
            "PASS"
            if failed_checks.empty
            else "FAIL"
        ),

        "failed_check_details": (
            failed_checks.to_dict(orient="records")
        ),

        "outputs": [
            str(integrity_path),
            str(comparison_path),
        ],
    }

    report_path = (
        AUDIT_DIR
        / "v21_2_2_validation_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            default=str
        )

    # --------------------------------------------------------
    # TERMINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 76)

    print("VALIDATION RESULTS")

    print("=" * 76)

    print(
        checks_df[
            [
                "threshold",
                "check",
                "passed",
                "failure_count",
            ]
        ].to_string(index=False)
    )

    print("\nTHRESHOLD COMPARISON")

    print(
        threshold_summary.to_string(index=False)
    )

    print("\n" + "=" * 76)

    print(
        f"Total checks: {len(checks_df)}"
    )

    print(
        f"Passed: {checks_df['passed'].sum()}"
    )

    print(
        f"Failed: {len(failed_checks)}"
    )

    print(
        f"Overall status: {report['overall_status']}"
    )

    print("\nOUTPUT FILES")

    print(integrity_path)

    print(comparison_path)

    print(report_path)

    print("=" * 76)

    if not failed_checks.empty:

        print(
            "\nVALIDATION FAILED. "
            "Investigate the failed checks before proceeding."
        )

    else:

        print(
            "\nALL INTEGRITY CHECKS PASSED."
        )


if __name__ == "__main__":

    main()