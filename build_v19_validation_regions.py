from pathlib import Path
import json

import numpy as np
import pandas as pd

import validate_consolidated_regions_v2 as v2


# ============================================================
# CONFIGURATION
# ============================================================

V19_DIR = Path("data/processed/v19")

DEVELOPMENT_FILE = V19_DIR / "development_market_v19.csv"
VALIDATION_FILE = V19_DIR / "validation_market_v19.csv"
MANIFEST_FILE = V19_DIR / "v19_split_manifest.json"

ZONE_HISTORY_FILE = Path(
    "data/processed/zone_history.csv"
)

OUTPUT_FILE = (
    V19_DIR / "validation_regions_v19.csv"
)

OUTPUT_MANIFEST = (
    V19_DIR / "validation_regions_manifest_v19.json"
)

PROXIMITY_THRESHOLD_ATR = 0.25

MAX_REGION_WIDTH_ATR = 1.0

MIN_ZONES_PER_REGION = 2


# ============================================================
# LOAD V19 MARKET DATA
# ============================================================

def load_market_data():

    print("\nLoading V19 market data...")

    development = pd.read_csv(
        DEVELOPMENT_FILE
    )

    validation = pd.read_csv(
        VALIDATION_FILE
    )

    market = pd.concat(
        [development, validation],
        ignore_index=True
    )

    market["time"] = pd.to_datetime(
        market["time"],
        utc=True
    )

    market = market.reset_index(
        drop=True
    )

    return market, validation


# ============================================================
# LOAD SPLIT MANIFEST
# ============================================================

def load_manifest():

    with open(
        MANIFEST_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ============================================================
# VALIDATE ORIGINAL V2 PARAMETERS
# ============================================================

def validate_parameters():

    if not np.isclose(
        v2.MAX_REGION_WIDTH_ATR,
        MAX_REGION_WIDTH_ATR
    ):

        raise ValueError(
            "V2 maximum region width has changed."
        )

    if (
        v2.MIN_ZONES_PER_REGION
        != MIN_ZONES_PER_REGION
    ):

        raise ValueError(
            "V2 minimum zone count has changed."
        )


# ============================================================
# VALIDATE ZONE HISTORY ALIGNMENT
# ============================================================

def validate_zone_alignment(
    zones,
    market
):

    print("\nValidating zone-history alignment...")

    market_times = market["time"]

    market_atr = pd.to_numeric(
        market["atr_14"],
        errors="coerce"
    )

    indices = zones["index"].astype(int)

    if (
        indices.min() < 0
        or indices.max() >= len(market)
    ):

        raise ValueError(
            "Zone-history indices exceed market data."
        )

    expected_times = indices.map(
        market_times
    )

    actual_times = pd.to_datetime(
        zones["time"],
        utc=True
    )

    if not np.array_equal(
        actual_times.to_numpy(),
        expected_times.to_numpy()
    ):

        raise ValueError(
            "Zone-history timestamps do not match market data."
        )

    expected_atr = indices.map(
        market_atr
    ).to_numpy(dtype=float)

    actual_atr = pd.to_numeric(
        zones["atr"],
        errors="coerce"
    ).to_numpy(dtype=float)

    if not np.allclose(
        actual_atr,
        expected_atr,
        rtol=1e-9,
        atol=1e-9,
        equal_nan=False
    ):

        raise ValueError(
            "Zone-history ATR values do not match market data."
        )

    print("Timestamp alignment: PASSED")
    print("ATR alignment: PASSED")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("ATLAS V19 - VALIDATION REGION RECONSTRUCTION")
    print("=" * 75)

    V19_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 1. Validate original V2 configuration
    # --------------------------------------------------------

    validate_parameters()

    # --------------------------------------------------------
    # 2. Load chronological market data
    # --------------------------------------------------------

    market, validation = load_market_data()

    manifest = load_manifest()

    split_index = manifest["development"]["candles"]

    validation_start = split_index

    validation_end = (
        split_index + len(validation) - 1
    )

    print("\nCHRONOLOGICAL VALIDATION PERIOD")
    print("-" * 75)

    print(f"First index: {validation_start}")
    print(f"Last index:  {validation_end}")

    print(f"Validation candles: {len(validation):,}")

    # --------------------------------------------------------
    # 3. Load original zone history
    # --------------------------------------------------------

    print("\nLoading original zone history...")

    zones = v2.load_zone_history()

    zones["index"] = zones["index"].astype(int)

    # --------------------------------------------------------
    # 4. Select validation-period snapshots
    # --------------------------------------------------------

    validation_zones = zones[
        (zones["index"] >= validation_start)
        & (zones["index"] <= validation_end)
    ].copy()

    print(
        f"\nValidation zone observations: "
        f"{len(validation_zones):,}"
    )

    print(
        f"Unique validation candles with zones: "
        f"{validation_zones['index'].nunique():,}"
    )

    if validation_zones.empty:

        raise ValueError(
            "No validation-period zone observations found."
        )

    # --------------------------------------------------------
    # 5. Confirm historical alignment
    # --------------------------------------------------------

    validate_zone_alignment(
        validation_zones,
        market
    )

    # --------------------------------------------------------
    # 6. Verify active-zone eligibility
    # --------------------------------------------------------

    active_zones = validation_zones[
        validation_zones["status"] == "active"
    ].copy()

    print("\nZONE ELIGIBILITY")
    print("-" * 75)

    print(
        f"All validation observations: "
        f"{len(validation_zones):,}"
    )

    print(
        f"Active observations: "
        f"{len(active_zones):,}"
    )

    print(
        f"Broken observations excluded: "
        f"{len(validation_zones) - len(active_zones):,}"
    )

    # --------------------------------------------------------
    # 7. Reconstruct validation regions using original V2
    # --------------------------------------------------------

    print("\nReconstructing validation regions...")

    v2.MAX_REGION_WIDTH_ATR = (
        MAX_REGION_WIDTH_ATR
    )

    v2.MIN_ZONES_PER_REGION = (
        MIN_ZONES_PER_REGION
    )

    regions = v2.build_region_history(
        validation_zones,
        PROXIMITY_THRESHOLD_ATR
    )

    if regions.empty:

        raise ValueError(
            "No consolidated validation regions were generated."
        )

    # --------------------------------------------------------
    # 8. Verify output boundaries
    # --------------------------------------------------------

    if (
        regions["index"].min() < validation_start
        or regions["index"].max() > validation_end
    ):

        raise ValueError(
            "Generated regions fall outside validation period."
        )

    # --------------------------------------------------------
    # 9. Save validation regions
    # --------------------------------------------------------

    regions.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------------
    # 10. Save reconstruction manifest
    # --------------------------------------------------------

    reconstruction_manifest = {

        "project": "ATLAS V19",

        "purpose": (
            "Chronological out-of-sample validation "
            "region reconstruction"
        ),

        "development_candles": int(
            split_index
        ),

        "validation_start_index": int(
            validation_start
        ),

        "validation_end_index": int(
            validation_end
        ),

        "validation_candles": int(
            len(validation)
        ),

        "zone_history_source": str(
            ZONE_HISTORY_FILE
        ),

        "region_algorithm": (
            "Original validate_consolidated_regions_v2.py"
        ),

        "proximity_threshold_atr": (
            PROXIMITY_THRESHOLD_ATR
        ),

        "maximum_region_width_atr": (
            MAX_REGION_WIDTH_ATR
        ),

        "minimum_zones_per_region": (
            MIN_ZONES_PER_REGION
        ),

        "eligible_zone_status": "active",

        "temporal_tracking": False,

        "snapshot_timing": (
            "Original zone_history snapshots captured "
            "before current-candle breakout detection."
        ),

        "region_snapshots": int(
            len(regions)
        ),

        "unique_candles_with_regions": int(
            regions["index"].nunique()
        )
    }

    with open(
        OUTPUT_MANIFEST,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            reconstruction_manifest,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # 11. Display diagnostics
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("V19 VALIDATION REGION RESULTS")
    print("=" * 75)

    print(
        f"\nRegion snapshots: {len(regions):,}"
    )

    print(
        f"Candles with regions: "
        f"{regions['index'].nunique():,}"
    )

    print(
        f"Unique snapshot region IDs: "
        f"{regions['region_id'].nunique():,}"
    )

    print("\nREGION WIDTH DISTRIBUTION")

    print(
        regions["width_atr"].describe().to_string()
    )

    print("\nREGION COMPOSITION")

    print(
        regions["composition"].value_counts().to_string()
    )

    print("\nZONE COUNT DISTRIBUTION")

    print(
        regions["zone_count"].value_counts(
            sort=False
        ).sort_index().to_string()
    )

    print("\nOUTPUT FILES")

    print(OUTPUT_FILE)
    print(OUTPUT_MANIFEST)

    print("\nV19 VALIDATION REGION RECONSTRUCTION COMPLETED.")

    print("=" * 75)


if __name__ == "__main__":
    main()