from pathlib import Path
import json

import numpy as np
import pandas as pd

import validate_consolidated_regions_v2 as v2


# ============================================================
# CONFIGURATION
# ============================================================

V19_DIR = Path("data/processed/v19")

OUTPUT_DIR = V19_DIR / "v20_11"

REGIONS_DIR = OUTPUT_DIR / "regions"

MANIFESTS_DIR = OUTPUT_DIR / "manifests"

DEVELOPMENT_FILE = (
    V19_DIR / "development_market_v19.csv"
)

VALIDATION_FILE = (
    V19_DIR / "validation_market_v19.csv"
)

SPLIT_MANIFEST_FILE = (
    V19_DIR / "v19_split_manifest.json"
)

ZONE_HISTORY_FILE = (
    Path("data/processed/zone_history.csv")
)

PROXIMITY_THRESHOLDS = [
    0.15,
    0.25,
    0.35
]

MAX_REGION_WIDTH_ATR = 1.0

MIN_ZONES_PER_REGION = 2

WIDTH_TOLERANCE = 1e-9

EXPECTED_VALIDATION_CANDLES = 40686

EXPECTED_VALIDATION_START = 94932

EXPECTED_VALIDATION_END = 135617


# ============================================================
# DIRECTORY SETUP
# ============================================================

def create_directories():

    REGIONS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MANIFESTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# LOAD MARKET DATA
# ============================================================

def load_market_data():

    print("\nLoading V19 market data...")

    if not DEVELOPMENT_FILE.exists():

        raise FileNotFoundError(
            f"Missing development file: {DEVELOPMENT_FILE}"
        )

    if not VALIDATION_FILE.exists():

        raise FileNotFoundError(
            f"Missing validation file: {VALIDATION_FILE}"
        )

    development = pd.read_csv(
        DEVELOPMENT_FILE
    )

    validation = pd.read_csv(
        VALIDATION_FILE
    )

    required_columns = [
        "time",
        "atr_14"
    ]

    for column in required_columns:

        if column not in development.columns:

            raise ValueError(
                f"Development data missing column: {column}"
            )

        if column not in validation.columns:

            raise ValueError(
                f"Validation data missing column: {column}"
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

    validation = validation.copy()

    validation["time"] = pd.to_datetime(
        validation["time"],
        utc=True
    )

    print(
        f"Development candles: {len(development):,}"
    )

    print(
        f"Validation candles: {len(validation):,}"
    )

    print(
        f"Total market candles: {len(market):,}"
    )

    return market, validation


# ============================================================
# LOAD V19 SPLIT MANIFEST
# ============================================================

def load_split_manifest():

    if not SPLIT_MANIFEST_FILE.exists():

        raise FileNotFoundError(
            f"Missing split manifest: {SPLIT_MANIFEST_FILE}"
        )

    with open(
        SPLIT_MANIFEST_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ============================================================
# VALIDATE VALIDATION BOUNDARIES
# ============================================================

def validate_validation_boundaries(
    market,
    validation,
    manifest
):

    print("\nValidating V19 chronological boundaries...")

    split_index = int(
        manifest["development"]["candles"]
    )

    validation_start = split_index

    validation_end = (
        validation_start
        + len(validation)
        - 1
    )

    if len(validation) != EXPECTED_VALIDATION_CANDLES:

        raise ValueError(
            "Unexpected validation candle count."
        )

    if validation_start != EXPECTED_VALIDATION_START:

        raise ValueError(
            "Unexpected validation start index."
        )

    if validation_end != EXPECTED_VALIDATION_END:

        raise ValueError(
            "Unexpected validation end index."
        )

    if len(market) != (
        validation_end + 1
    ):

        raise ValueError(
            "Combined market length does not match validation boundaries."
        )

    if not market["time"].is_monotonic_increasing:

        raise ValueError(
            "Market timestamps are not chronological."
        )

    if market["time"].duplicated().any():

        raise ValueError(
            "Duplicate market timestamps detected."
        )

    print(
        f"Validation start index: {validation_start:,}"
    )

    print(
        f"Validation end index: {validation_end:,}"
    )

    print(
        f"Validation candles: {len(validation):,}"
    )

    print(
        f"First validation timestamp: "
        f"{validation['time'].iloc[0]}"
    )

    print(
        f"Last validation timestamp: "
        f"{validation['time'].iloc[-1]}"
    )

    print("Chronological boundaries: PASSED")

    return validation_start, validation_end


# ============================================================
# VALIDATE V2 REGION PARAMETERS
# ============================================================

def configure_v2_parameters():

    print("\nConfiguring original V2 region algorithm...")

    v2.MAX_REGION_WIDTH_ATR = (
        MAX_REGION_WIDTH_ATR
    )

    v2.MIN_ZONES_PER_REGION = (
        MIN_ZONES_PER_REGION
    )

    if not np.isclose(
        v2.MAX_REGION_WIDTH_ATR,
        MAX_REGION_WIDTH_ATR
    ):

        raise ValueError(
            "V2 maximum region width configuration mismatch."
        )

    if (
        v2.MIN_ZONES_PER_REGION
        != MIN_ZONES_PER_REGION
    ):

        raise ValueError(
            "V2 minimum zone count configuration mismatch."
        )

    print(
        f"Maximum region width: "
        f"{v2.MAX_REGION_WIDTH_ATR} ATR"
    )

    print(
        f"Minimum zones per region: "
        f"{v2.MIN_ZONES_PER_REGION}"
    )

    print("V2 parameters: PASSED")


# ============================================================
# LOAD VALIDATION-PERIOD ZONE SNAPSHOTS
# ============================================================

def load_validation_zones(
    validation_start,
    validation_end,
    market
):

    print("\nLoading original zone history...")

    zones = v2.load_zone_history()

    zones["index"] = zones["index"].astype(int)

    validation_zones = zones[
        (zones["index"] >= validation_start)
        & (zones["index"] <= validation_end)
    ].copy()

    if validation_zones.empty:

        raise ValueError(
            "No validation-period zone snapshots found."
        )

    required_columns = [
        "index",
        "zone_id",
        "status",
        "lower",
        "upper",
        "middle",
        "atr",
        "time",
        "touches",
        "zone_type"
    ]

    missing = [
        column
        for column in required_columns
        if column not in validation_zones.columns
    ]

    if missing:

        raise ValueError(
            f"Zone history missing columns: {missing}"
        )

    print(
        f"Validation zone observations: "
        f"{len(validation_zones):,}"
    )

    print(
        f"Validation candles with zone observations: "
        f"{validation_zones['index'].nunique():,}"
    )

    # --------------------------------------------------------
    # Validate timestamps
    # --------------------------------------------------------

    indices = validation_zones["index"].to_numpy(
        dtype=int
    )

    expected_times = (
        market["time"]
        .iloc[indices]
        .reset_index(drop=True)
    )

    actual_times = pd.to_datetime(
        validation_zones["time"],
        utc=True
    ).reset_index(drop=True)

    if not np.array_equal(
        actual_times.to_numpy(),
        expected_times.to_numpy()
    ):

        raise ValueError(
            "Zone timestamps do not match market timestamps."
        )

    # --------------------------------------------------------
    # Validate ATR alignment
    # --------------------------------------------------------

    market_atr = pd.to_numeric(
        market["atr_14"],
        errors="coerce"
    )

    expected_atr = (
        market_atr
        .iloc[indices]
        .to_numpy(dtype=float)
    )

    actual_atr = pd.to_numeric(
        validation_zones["atr"],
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
            "Zone ATR values do not match market ATR."
        )

    print("Timestamp alignment: PASSED")
    print("ATR alignment: PASSED")

    # --------------------------------------------------------
    # Select active zones
    # --------------------------------------------------------

    active_zones = validation_zones[
        validation_zones["status"] == "active"
    ].copy()

    if active_zones.empty:

        raise ValueError(
            "No active validation zones found."
        )

    print("\nZONE ELIGIBILITY")
    print("-" * 65)

    print(
        f"All validation observations: "
        f"{len(validation_zones):,}"
    )

    print(
        f"Active zone observations: "
        f"{len(active_zones):,}"
    )

    print(
        f"Excluded non-active observations: "
        f"{len(validation_zones) - len(active_zones):,}"
    )

    return validation_zones, active_zones


# ============================================================
# VALIDATE REGION OUTPUT
# ============================================================

def validate_region_output(
    regions,
    threshold,
    validation_start,
    validation_end
):

    if regions.empty:

        raise ValueError(
            f"No regions generated at {threshold} ATR."
        )

    required_columns = [
        "index",
        "region_id",
        "proximity_threshold_atr",
        "zone_count",
        "lower",
        "upper",
        "middle",
        "width",
        "width_atr",
        "atr"
    ]

    missing = [
        column
        for column in required_columns
        if column not in regions.columns
    ]

    if missing:

        raise ValueError(
            f"Region output missing columns: {missing}"
        )

    # --------------------------------------------------------
    # Validation boundaries
    # --------------------------------------------------------

    if (
        regions["index"].min() < validation_start
        or regions["index"].max() > validation_end
    ):

        raise ValueError(
            "Regions outside validation period."
        )

    # --------------------------------------------------------
    # Threshold consistency
    # --------------------------------------------------------

    thresholds = regions[
        "proximity_threshold_atr"
    ].unique()

    if (
        len(thresholds) != 1
        or not np.isclose(
            thresholds[0],
            threshold
        )
    ):

        raise ValueError(
            "Region proximity threshold mismatch."
        )

    # --------------------------------------------------------
    # Minimum zone count
    # --------------------------------------------------------

    if (
        regions["zone_count"]
        < MIN_ZONES_PER_REGION
    ).any():

        raise ValueError(
            "Region contains fewer than the minimum number of zones."
        )

    # --------------------------------------------------------
    # Geometry checks
    # --------------------------------------------------------

    if (
        regions["upper"] < regions["lower"]
    ).any():

        raise ValueError(
            "Invalid region boundaries detected."
        )

    calculated_width = (
        regions["upper"] - regions["lower"]
    )

    if not np.allclose(
        calculated_width.to_numpy(dtype=float),
        regions["width"].to_numpy(dtype=float),
        rtol=1e-9,
        atol=1e-9
    ):

        raise ValueError(
            "Region width calculation mismatch."
        )

    maximum_allowed_width = (
        MAX_REGION_WIDTH_ATR * regions["atr"]
    )

    if (
        calculated_width
        > maximum_allowed_width + WIDTH_TOLERANCE
    ).any():

        raise ValueError(
            "A region exceeds the maximum permitted width."
        )

    if (
        regions["width_atr"] < 0
    ).any():

        raise ValueError(
            "Negative normalized region width detected."
        )

    if not np.isfinite(
        regions[
            [
                "lower",
                "upper",
                "middle",
                "width",
                "width_atr",
                "atr"
            ]
        ].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Non-finite region geometry detected."
        )

    # --------------------------------------------------------
    # Duplicate snapshot IDs
    # --------------------------------------------------------

    if regions["region_id"].duplicated().any():

        raise ValueError(
            "Duplicate region IDs detected."
        )

    print(
        f"Output validation passed for {threshold} ATR."
    )


# ============================================================
# BUILD ONE CONFIGURATION
# ============================================================

def build_configuration(
    active_zones,
    threshold,
    validation_start,
    validation_end
):

    threshold_label = (
        f"{int(round(threshold * 100)):03d}"
    )

    print("\n" + "=" * 75)

    print(
        f"V20.11 REGION RECONSTRUCTION "
        f"| {threshold:.2f} ATR"
    )

    print("=" * 75)

    # --------------------------------------------------------
    # Run original V2 grouping algorithm
    # --------------------------------------------------------

    regions = v2.build_region_history(
        active_zones,
        threshold
    )

    # --------------------------------------------------------
    # Validate output
    # --------------------------------------------------------

    validate_region_output(
        regions,
        threshold,
        validation_start,
        validation_end
    )

    # --------------------------------------------------------
    # Output paths
    # --------------------------------------------------------

    output_file = (
        REGIONS_DIR
        / f"validation_regions_{threshold_label}.csv"
    )

    manifest_file = (
        MANIFESTS_DIR
        / f"regions_{threshold_label}_manifest.json"
    )

    # --------------------------------------------------------
    # Save region dataset
    # --------------------------------------------------------

    regions.to_csv(
        output_file,
        index=False
    )

    # --------------------------------------------------------
    # Calculate diagnostics
    # --------------------------------------------------------

    regions_per_candle = (
        regions.groupby("index")
        .size()
    )

    diagnostics = {

        "region_snapshots": int(
            len(regions)
        ),

        "unique_candles_with_regions": int(
            regions["index"].nunique()
        ),

        "unique_region_ids": int(
            regions["region_id"].nunique()
        ),

        "average_zones_per_region": float(
            regions["zone_count"].mean()
        ),

        "median_zones_per_region": float(
            regions["zone_count"].median()
        ),

        "average_region_width_atr": float(
            regions["width_atr"].mean()
        ),

        "median_region_width_atr": float(
            regions["width_atr"].median()
        ),

        "maximum_region_width_atr": float(
            regions["width_atr"].max()
        ),

        "average_regions_per_candle": float(
            regions_per_candle.mean()
        ),

        "mixed_region_snapshots": int(
            (
                regions["composition"] == "Mixed"
            ).sum()
        ),

        "support_region_snapshots": int(
            (
                regions["composition"] == "Support"
            ).sum()
        ),

        "resistance_region_snapshots": int(
            (
                regions["composition"] == "Resistance"
            ).sum()
        )
    }

    # --------------------------------------------------------
    # Save configuration manifest
    # --------------------------------------------------------

    configuration_manifest = {

        "project": "ATLAS V20.11",

        "experiment": "Region proximity sensitivity",

        "configuration": threshold_label,

        "proximity_threshold_atr": float(
            threshold
        ),

        "maximum_region_width_atr": float(
            MAX_REGION_WIDTH_ATR
        ),

        "minimum_zones_per_region": int(
            MIN_ZONES_PER_REGION
        ),

        "region_algorithm": (
            "Original validate_consolidated_regions_v2.py"
        ),

        "grouping_method": (
            "Exact enumeration of compatible zone groups "
            "followed by optimal non-overlapping group selection."
        ),

        "grouping_objective": [

            "Maximize number of grouped zones",

            "Minimize number of regions",

            "Minimize normalized pairwise distance"
        ],

        "development_candles": int(
            validation_start
        ),

        "validation_start_index": int(
            validation_start
        ),

        "validation_end_index": int(
            validation_end
        ),

        "validation_candles": int(
            validation_end - validation_start + 1
        ),

        "zone_history_source": str(
            ZONE_HISTORY_FILE
        ),

        "eligible_zone_status": "active",

        "temporal_tracking": False,

        "snapshot_timing": (
            "Original zone-history snapshots captured "
            "before current-candle breakout detection."
        ),

        "input_validation_zone_observations": int(
            len(active_zones)
        ),

        "input_validation_candles_with_zones": int(
            active_zones["index"].nunique()
        ),

        "diagnostics": diagnostics,

        "output_file": str(
            output_file
        )
    }

    with open(
        manifest_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            configuration_manifest,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\nCONFIGURATION RESULTS")
    print("-" * 75)

    for key, value in diagnostics.items():

        print(
            f"{key}: {value}"
        )

    print("\nSaved files:")

    print(output_file)

    print(manifest_file)

    return {

        "threshold_atr": threshold,

        **diagnostics,

        "region_file": str(output_file),

        "manifest_file": str(manifest_file)
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)

    print(
        "ATLAS V20.11 - REGION PARAMETER SENSITIVITY"
    )

    print("=" * 75)

    create_directories()

    # --------------------------------------------------------
    # 1. Configure original V2 algorithm
    # --------------------------------------------------------

    configure_v2_parameters()

    # --------------------------------------------------------
    # 2. Load market data
    # --------------------------------------------------------

    market, validation = load_market_data()

    # --------------------------------------------------------
    # 3. Load split manifest
    # --------------------------------------------------------

    split_manifest = load_split_manifest()

    # --------------------------------------------------------
    # 4. Validate validation boundaries
    # --------------------------------------------------------

    validation_start, validation_end = (
        validate_validation_boundaries(
            market,
            validation,
            split_manifest
        )
    )

    # --------------------------------------------------------
    # 5. Load common validation zone observations
    # --------------------------------------------------------

    validation_zones, active_zones = (
        load_validation_zones(
            validation_start,
            validation_end,
            market
        )
    )

    # --------------------------------------------------------
    # 6. Build all three configurations
    # --------------------------------------------------------

    comparison_results = []

    for threshold in PROXIMITY_THRESHOLDS:

        result = build_configuration(
            active_zones,
            threshold,
            validation_start,
            validation_end
        )

        comparison_results.append(
            result
        )

    # --------------------------------------------------------
    # 7. Save comparison summary
    # --------------------------------------------------------

    comparison_df = pd.DataFrame(
        comparison_results
    )

    comparison_file = (
        OUTPUT_DIR
        / "v20_11_region_sensitivity_summary.csv"
    )

    comparison_df.to_csv(
        comparison_file,
        index=False
    )

    # --------------------------------------------------------
    # 8. Display final comparison
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print(
        "V20.11 REGION SENSITIVITY COMPARISON"
    )

    print("=" * 75)

    display_columns = [

        "threshold_atr",

        "region_snapshots",

        "unique_candles_with_regions",

        "average_zones_per_region",

        "average_region_width_atr",

        "median_region_width_atr",

        "mixed_region_snapshots"
    ]

    print(
        comparison_df[
            display_columns
        ].to_string(index=False)
    )

    print("\nCOMPARISON FILE")

    print(comparison_file)

    print("\n" + "=" * 75)

    print(
        "V20.11 REGION RECONSTRUCTION COMPLETED."
    )

    print("=" * 75)


if __name__ == "__main__":

    main()