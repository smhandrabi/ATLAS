from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V21.4.1
# FULL-HISTORY ACTIVE-ZONE COUNT AUDIT
# ============================================================

VERSION = "V21.4.1"

INPUT_FILE = Path(
    "data/processed/zone_history.csv"
)

OUTPUT_DIR = Path(
    "data/processed/v21/v21_4/audits"
)

CHUNK_SIZE = 500_000

MAX_V2_ZONES = 22

EXPECTED_START_INDEX = 19
EXPECTED_END_INDEX = 135617
EXPECTED_CANDLES = 135618


# ============================================================
# DIRECTORY SETUP
# ============================================================

def create_directories():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# LOAD AND COUNT ACTIVE ZONES
# ============================================================

def count_active_zones():

    print("=" * 85)

    print(
        "ATLAS V21.4.1 - ACTIVE-ZONE COUNT AUDIT"
    )

    print("=" * 85)

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Missing input file: {INPUT_FILE}"
        )

    print("\nReading zone history in chunks...")

    active_counts = pd.Series(
        dtype="int64"
    )

    total_rows = 0
    active_rows = 0
    invalid_indices = 0

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            INPUT_FILE,
            usecols=[
                "index",
                "zone_id",
                "status"
            ],
            chunksize=CHUNK_SIZE
        ),
        start=1
    ):

        total_rows += len(chunk)

        chunk["index"] = pd.to_numeric(
            chunk["index"],
            errors="coerce"
        )

        invalid_indices += int(
            chunk["index"].isna().sum()
        )

        chunk = chunk.dropna(
            subset=["index"]
        )

        chunk["index"] = (
            chunk["index"].astype(int)
        )

        active = chunk[
            chunk["status"] == "active"
        ]

        active_rows += len(active)

        if not active.empty:

            counts = (
                active.groupby("index")
                .size()
                .astype("int64")
            )

            active_counts = (
                active_counts
                .add(counts, fill_value=0)
                .astype("int64")
            )

        print(
            f"Processed chunk {chunk_number:,} | "
            f"Rows processed: {total_rows:,} | "
            f"Active observations: {active_rows:,}"
        )

    if active_counts.empty:

        raise ValueError(
            "No active zone observations found."
        )

    active_counts = (
        active_counts
        .sort_index()
        .astype("int64")
    )

    return (
        active_counts,
        total_rows,
        active_rows,
        invalid_indices
    )


# ============================================================
# BUILD COMPLETE CANDLE COUNT SERIES
# ============================================================

def build_complete_counts(active_counts):

    complete = pd.Series(
        0,
        index=range(
            EXPECTED_START_INDEX,
            EXPECTED_END_INDEX + 1
        ),
        dtype="int64"
    )

    complete.loc[
        active_counts.index
    ] = active_counts

    complete.index.name = "index"

    complete.name = "active_zone_count"

    return complete


# ============================================================
# VALIDATE COUNTS
# ============================================================

def validate_counts(
    counts,
    total_rows,
    active_rows,
    invalid_indices
):

    checks = []

    def record(
        name,
        passed,
        details=""
    ):

        checks.append({

            "check": name,

            "passed": bool(passed),

            "details": str(details)

        })

    record(
        "Expected candle count",
        len(counts) == EXPECTED_CANDLES,
        f"Observed: {len(counts):,}"
    )

    record(
        "Expected first candle index",
        counts.index.min() == EXPECTED_START_INDEX,
        f"Observed: {counts.index.min()}"
    )

    record(
        "Expected final candle index",
        counts.index.max() == EXPECTED_END_INDEX,
        f"Observed: {counts.index.max()}"
    )

    record(
        "No invalid zone indices",
        invalid_indices == 0,
        f"Invalid indices: {invalid_indices:,}"
    )

    record(
        "Active observations do not exceed total rows",
        active_rows <= total_rows
    )

    record(
        "No negative active-zone counts",
        (counts >= 0).all()
    )

    record(
        "All active observations accounted for",
        int(counts.sum()) == active_rows,
        f"Counted: {int(counts.sum()):,} | "
        f"Expected: {active_rows:,}"
    )

    record(
        "Original V2 limit evaluated",
        True,
        f"Limit: {MAX_V2_ZONES} active zones"
    )

    return pd.DataFrame(checks)


# ============================================================
# BUILD SUMMARY
# ============================================================

def build_summary(
    counts,
    total_rows,
    active_rows,
    invalid_indices
):

    distribution = (
        counts.value_counts()
        .sort_index()
    )

    above_limit = counts[
        counts > MAX_V2_ZONES
    ]

    summary = {

        "project": "ATLAS",

        "version": VERSION,

        "input_file": str(INPUT_FILE),

        "total_zone_history_rows": int(
            total_rows
        ),

        "active_zone_observations": int(
            active_rows
        ),

        "invalid_indices": int(
            invalid_indices
        ),

        "historical_candles": int(
            len(counts)
        ),

        "first_candle_index": int(
            counts.index.min()
        ),

        "last_candle_index": int(
            counts.index.max()
        ),

        "candles_with_zero_active_zones": int(
            (counts == 0).sum()
        ),

        "candles_with_active_zones": int(
            (counts > 0).sum()
        ),

        "minimum_active_zones": int(
            counts.min()
        ),

        "maximum_active_zones": int(
            counts.max()
        ),

        "mean_active_zones": float(
            counts.mean()
        ),

        "median_active_zones": float(
            counts.median()
        ),

        "p90_active_zones": float(
            counts.quantile(0.90)
        ),

        "p95_active_zones": float(
            counts.quantile(0.95)
        ),

        "p99_active_zones": float(
            counts.quantile(0.99)
        ),

        "v2_maximum_supported_zones": int(
            MAX_V2_ZONES
        ),

        "candles_exceeding_v2_limit": int(
            len(above_limit)
        ),

        "percentage_exceeding_v2_limit": float(
            len(above_limit) / len(counts) * 100
        ),

        "v2_full_history_compatible": bool(
            len(above_limit) == 0
        ),

        "active_zone_distribution": {

            str(int(index)): int(value)

            for index, value in distribution.items()

        }

    }

    return summary


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    counts,
    summary,
    validation
):

    counts_file = (
        OUTPUT_DIR
        / "v21_4_1_active_zone_counts.csv"
    )

    summary_file = (
        OUTPUT_DIR
        / "v21_4_1_active_zone_summary.json"
    )

    validation_file = (
        OUTPUT_DIR
        / "v21_4_1_validation.csv"
    )

    counts.to_csv(
        counts_file
    )

    with open(
        summary_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    validation.to_csv(
        validation_file,
        index=False
    )

    return (
        counts_file,
        summary_file,
        validation_file
    )


# ============================================================
# MAIN
# ============================================================

def main():

    create_directories()

    (
        active_counts,
        total_rows,
        active_rows,
        invalid_indices
    ) = count_active_zones()

    counts = build_complete_counts(
        active_counts
    )

    validation = validate_counts(
        counts,
        total_rows,
        active_rows,
        invalid_indices
    )

    summary = build_summary(
        counts,
        total_rows,
        active_rows,
        invalid_indices
    )

    (
        counts_file,
        summary_file,
        validation_file
    ) = save_results(
        counts,
        summary,
        validation
    )

    print("\n" + "=" * 85)

    print("ACTIVE-ZONE COUNT RESULTS")

    print("=" * 85)

    for key, value in summary.items():

        if key != "active_zone_distribution":

            print(
                f"{key}: {value}"
            )

    print("\nVALIDATION")

    print(
        validation.to_string(index=False)
    )

    print("\nACTIVE-ZONE DISTRIBUTION")

    for zone_count, candles in (
        summary["active_zone_distribution"].items()
    ):

        print(
            f"{zone_count:>3} zones: "
            f"{candles:>8,} candles"
        )

    print("\nSAVED FILES")

    print(counts_file)
    print(summary_file)
    print(validation_file)

    print("\n" + "=" * 85)

    if (
        summary["v2_full_history_compatible"]
        and validation["passed"].all()
    ):

        print(
            "V21.4.1 COMPLETE. "
            "ORIGINAL V2 LIMIT IS SATISFIED."
        )

    else:

        print(
            "V21.4.1 AUDIT COMPLETE. "
            "REVIEW THE LIMIT AND VALIDATION RESULTS."
        )

    print("=" * 85)


if __name__ == "__main__":

    main()