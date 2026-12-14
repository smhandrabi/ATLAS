from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data/processed/v19/v20_11")

REGIONS_DIR = BASE_DIR / "regions"

CONTROLS_DIR = BASE_DIR / "random_controls"

MANIFESTS_DIR = BASE_DIR / "manifests"

MARKET_FILE = Path(
    "data/processed/v19/validation_market_v19.csv"
)

RANDOM_REPEATS = 999

TIME_BLOCK_SIZE = 1440

RANDOM_SEED = 19001

PROXIMITY_THRESHOLDS = [
    0.15,
    0.25,
    0.35
]

ATR_Q25 = 2.126228

ATR_Q50 = 3.343632

ATR_Q75 = 5.322673

VALIDATION_START_INDEX = 94932

EXPECTED_MARKET_LENGTH = 40686

OUTPUT_COLUMNS = [
    "observation_id",
    "index",
    "region_id",
    "repeat",
    "approach",
    "time_block",
    "volatility_bin",
    "close",
    "atr",
    "width",
    "lower",
    "upper",
]


# ============================================================
# VOLATILITY CLASSIFICATION
# ============================================================

def classify_volatility(atr):

    if atr <= ATR_Q25:
        return 0

    if atr <= ATR_Q50:
        return 1

    if atr <= ATR_Q75:
        return 2

    return 3


# ============================================================
# LOAD AND VALIDATE MARKET DATA
# ============================================================

def load_market():

    print("\nLoading validation market data...")

    if not MARKET_FILE.exists():

        raise FileNotFoundError(
            f"Missing market file: {MARKET_FILE}"
        )

    market = pd.read_csv(
        MARKET_FILE
    )

    required_columns = [
        "time",
        "close",
        "atr_14"
    ]

    missing = [
        column
        for column in required_columns
        if column not in market.columns
    ]

    if missing:

        raise ValueError(
            f"Market file missing columns: {missing}"
        )

    if len(market) != EXPECTED_MARKET_LENGTH:

        raise ValueError(
            f"Expected {EXPECTED_MARKET_LENGTH} market candles, "
            f"found {len(market)}."
        )

    market["time"] = pd.to_datetime(
        market["time"],
        utc=True
    )

    market["index"] = (
        np.arange(len(market))
        + VALIDATION_START_INDEX
    )

    if market["time"].duplicated().any():

        raise ValueError(
            "Duplicate market timestamps detected."
        )

    if not market["time"].is_monotonic_increasing:

        raise ValueError(
            "Market timestamps are not chronological."
        )

    market["close"] = pd.to_numeric(
        market["close"],
        errors="coerce"
    )

    market["atr_14"] = pd.to_numeric(
        market["atr_14"],
        errors="coerce"
    )

    if not np.isfinite(
        market[["close", "atr_14"]].to_numpy(
            dtype=float
        )
    ).all():

        raise ValueError(
            "Non-finite market close or ATR values."
        )

    print(
        f"Market candles: {len(market):,}"
    )

    print(
        f"Validation start index: "
        f"{market['index'].min():,}"
    )

    print(
        f"Validation end index: "
        f"{market['index'].max():,}"
    )

    print("Market validation: PASSED")

    return market


# ============================================================
# PREPARE ACTUAL REGION OBSERVATIONS
# ============================================================

def prepare_observations(
    market,
    threshold
):

    threshold_label = (
        f"{int(round(threshold * 100)):03d}"
    )

    region_file = (
        REGIONS_DIR
        / f"validation_regions_{threshold_label}.csv"
    )

    print("\nLoading region configuration...")
    print(region_file)

    if not region_file.exists():

        raise FileNotFoundError(
            f"Missing region file: {region_file}"
        )

    regions = pd.read_csv(
        region_file
    )

    required_columns = [
        "index",
        "time",
        "region_id",
        "lower",
        "upper",
        "atr",
        "proximity_threshold_atr"
    ]

    missing = [
        column
        for column in required_columns
        if column not in regions.columns
    ]

    if missing:

        raise ValueError(
            f"Region file missing columns: {missing}"
        )

    regions["index"] = pd.to_numeric(
        regions["index"],
        errors="coerce"
    )

    regions["lower"] = pd.to_numeric(
        regions["lower"],
        errors="coerce"
    )

    regions["upper"] = pd.to_numeric(
        regions["upper"],
        errors="coerce"
    )

    regions["atr"] = pd.to_numeric(
        regions["atr"],
        errors="coerce"
    )

    regions["time"] = pd.to_datetime(
        regions["time"],
        utc=True
    )

    if regions.isna().any().any():

        raise ValueError(
            "Missing values detected in region data."
        )

    regions["index"] = (
        regions["index"].astype(int)
    )

    # --------------------------------------------------------
    # Validate threshold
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
            "Region file contains an unexpected threshold."
        )

    # --------------------------------------------------------
    # Validate market boundaries
    # --------------------------------------------------------

    if (
        regions["index"].min()
        < VALIDATION_START_INDEX
    ):

        raise ValueError(
            "Region index precedes validation period."
        )

    if (
        regions["index"].max()
        >= VALIDATION_START_INDEX + len(market)
    ):

        raise ValueError(
            "Region index exceeds validation period."
        )

    market_lookup = market.set_index(
        "index"
    )

    market_rows = market_lookup.loc[
        regions["index"].to_numpy()
    ]

    # --------------------------------------------------------
    # Timestamp alignment
    # --------------------------------------------------------

    if not np.array_equal(
        regions["time"].to_numpy(),
        market_rows["time"].to_numpy()
    ):

        raise ValueError(
            "Region timestamp alignment failed."
        )

    # --------------------------------------------------------
    # ATR alignment
    # --------------------------------------------------------

    if not np.allclose(
        regions["atr"].to_numpy(dtype=float),
        market_rows["atr_14"].to_numpy(dtype=float),
        rtol=0,
        atol=1e-6
    ):

        raise ValueError(
            "Region ATR alignment failed."
        )

    print("Timestamp alignment: PASSED")
    print("ATR alignment: PASSED")

    # --------------------------------------------------------
    # Validate region geometry
    # --------------------------------------------------------

    if (
        regions["upper"] < regions["lower"]
    ).any():

        raise ValueError(
            "Invalid region boundaries."
        )

    if (
        regions["atr"] <= 0
    ).any():

        raise ValueError(
            "Non-positive region ATR detected."
        )

    if regions["region_id"].duplicated().any():

        raise ValueError(
            "Duplicate region IDs detected."
        )

    # --------------------------------------------------------
    # Attach market closing price
    # --------------------------------------------------------

    regions = regions.merge(
        market[
            [
                "index",
                "close"
            ]
        ],
        on="index",
        how="left",
        validate="many_to_one"
    )

    if regions["close"].isna().any():

        raise ValueError(
            "Missing closing prices."
        )

    # --------------------------------------------------------
    # Classify approach
    # --------------------------------------------------------

    regions["approach"] = np.select(
        [
            regions["close"] > regions["upper"],

            regions["close"] < regions["lower"]
        ],
        [
            "From Above",

            "From Below"
        ],
        default="Already Inside"
    )

    # --------------------------------------------------------
    # Calculate approach distance
    # --------------------------------------------------------

    regions["distance"] = np.where(

        regions["approach"] == "From Above",

        regions["close"] - regions["upper"],

        np.where(

            regions["approach"] == "From Below",

            regions["lower"] - regions["close"],

            np.nan
        )
    )

    observations = regions[
        regions["approach"].isin(
            [
                "From Above",
                "From Below"
            ]
        )
    ].copy()

    observations = observations[
        (observations["distance"] > 0)
        & (observations["atr"] > 0)
    ].copy()

    # --------------------------------------------------------
    # Region geometry
    # --------------------------------------------------------

    observations["width"] = (
        observations["upper"]
        - observations["lower"]
    )

    observations["width_atr"] = (
        observations["width"]
        / observations["atr"]
    )

    # --------------------------------------------------------
    # Time blocks
    # --------------------------------------------------------

    observations["time_block"] = (

        (
            observations["index"]
            - VALIDATION_START_INDEX
        )

        // TIME_BLOCK_SIZE

    ).astype(int)

    # --------------------------------------------------------
    # Frozen development volatility bins
    # --------------------------------------------------------

    observations["volatility_bin"] = (

        observations["atr"]
        .apply(classify_volatility)
        .astype(int)

    )

    # --------------------------------------------------------
    # Deterministic ordering
    # --------------------------------------------------------

    observations = observations.sort_values(
        [
            "index",
            "region_id"
        ],
        kind="mergesort"
    ).reset_index(
        drop=True
    )

    observations["observation_id"] = np.arange(
        len(observations)
    )

    # --------------------------------------------------------
    # Diagnostics
    # --------------------------------------------------------

    print("\nOBSERVATION PREPARATION")
    print("=" * 70)

    print(
        f"Proximity threshold: {threshold} ATR"
    )

    print(
        f"Total regions: {len(regions):,}"
    )

    print(
        f"Eligible observations: "
        f"{len(observations):,}"
    )

    print("\nApproach distribution:")

    print(
        observations["approach"]
        .value_counts()
        .to_string()
    )

    print("\nVolatility distribution:")

    print(
        observations["volatility_bin"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nTime-block distribution:")

    print(
        observations["time_block"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print(
        "\nUnique time blocks:",
        observations["time_block"].nunique()
    )

    if observations.empty:

        raise ValueError(
            "No eligible approach observations."
        )

    return observations


# ============================================================
# PREPARE RANDOMIZATION STRATA
# ============================================================

def prepare_randomization_groups(
    observations
):

    groups = observations.groupby(
        [
            "approach",
            "time_block",
            "volatility_bin"
        ],
        sort=True
    )

    group_data = []

    singleton_count = 0

    singleton_strata = 0

    for key, group in groups:

        group = group.copy()

        distances = group[
            "distance"
        ].to_numpy(
            dtype=float
        )

        group_data.append(
            (
                key,
                group,
                distances
            )
        )

        if len(distances) == 1:

            singleton_count += 1

            singleton_strata += 1

    print("\nRANDOMIZATION STRATA")
    print("=" * 70)

    print(
        "Matched strata:",
        len(group_data)
    )

    print(
        "Singleton strata:",
        singleton_strata
    )

    print(
        "Observations in singleton strata:",
        singleton_count
    )

    return (
        group_data,
        singleton_count,
        singleton_strata
    )


# ============================================================
# GENERATE ONE RANDOMIZED REPEAT
# ============================================================

def generate_one_repeat(
    group_data,
    rng,
    repeat
):

    repeat_parts = []

    for key, group, distances in group_data:

        randomized_distances = rng.permutation(
            distances
        )

        close = group[
            "close"
        ].to_numpy(dtype=float)

        width = group[
            "width"
        ].to_numpy(dtype=float)

        approach = group[
            "approach"
        ].to_numpy()

        from_above = (
            approach == "From Above"
        )

        lower = np.empty(
            len(group),
            dtype=float
        )

        upper = np.empty(
            len(group),
            dtype=float
        )

        # ----------------------------------------------------
        # FROM ABOVE
        # ----------------------------------------------------

        upper[from_above] = (
            close[from_above]
            - randomized_distances[from_above]
        )

        lower[from_above] = (
            upper[from_above]
            - width[from_above]
        )

        # ----------------------------------------------------
        # FROM BELOW
        # ----------------------------------------------------

        from_below = ~from_above

        lower[from_below] = (
            close[from_below]
            + randomized_distances[from_below]
        )

        upper[from_below] = (
            lower[from_below]
            + width[from_below]
        )

        control = pd.DataFrame({

            "observation_id": (
                group["observation_id"].to_numpy()
            ),

            "index": (
                group["index"].to_numpy()
            ),

            "region_id": (
                group["region_id"].to_numpy()
            ),

            "repeat": repeat,

            "approach": approach,

            "time_block": (
                group["time_block"].to_numpy()
            ),

            "volatility_bin": (
                group["volatility_bin"].to_numpy()
            ),

            "close": close,

            "atr": (
                group["atr"].to_numpy(dtype=float)
            ),

            "width": width,

            "lower": lower,

            "upper": upper

        })

        repeat_parts.append(
            control
        )

    result = pd.concat(
        repeat_parts,
        ignore_index=True
    )

    return result[OUTPUT_COLUMNS]


# ============================================================
# VALIDATE RANDOMIZED DISTANCE DISTRIBUTION
# ============================================================

def validate_distance_permutation(
    observations,
    controls,
    repeat
):

    actual = observations[
        [
            "observation_id",
            "approach",
            "time_block",
            "volatility_bin",
            "distance"
        ]
    ].copy()

    actual = actual.sort_values(
        [
            "approach",
            "time_block",
            "volatility_bin",
            "distance"
        ],
        kind="mergesort"
    )

    randomized = controls.copy()

    randomized["randomized_distance"] = np.where(

        randomized["approach"] == "From Above",

        randomized["close"] - randomized["upper"],

        randomized["lower"] - randomized["close"]
    )

    randomized = randomized[
        [
            "approach",
            "time_block",
            "volatility_bin",
            "randomized_distance"
        ]
    ]

    randomized = randomized.sort_values(
        [
            "approach",
            "time_block",
            "volatility_bin",
            "randomized_distance"
        ],
        kind="mergesort"
    )

    actual_groups = actual.groupby(
        [
            "approach",
            "time_block",
            "volatility_bin"
        ],
        sort=True
    )

    random_groups = randomized.groupby(
        [
            "approach",
            "time_block",
            "volatility_bin"
        ],
        sort=True
    )

    if len(actual_groups) != len(random_groups):

        raise ValueError(
            f"Repeat {repeat}: stratum count mismatch."
        )

    for key, actual_group in actual_groups:

        if key not in random_groups.groups:

            raise ValueError(
                f"Repeat {repeat}: missing stratum {key}."
            )

        random_group = random_groups.get_group(
            key
        )

        actual_distances = np.sort(
            actual_group["distance"].to_numpy(
                dtype=float
            )
        )

        randomized_distances = np.sort(
            random_group[
                "randomized_distance"
            ].to_numpy(
                dtype=float
            )
        )

        if not np.allclose(
            actual_distances,
            randomized_distances,
            rtol=0,
            atol=1e-8
        ):

            raise ValueError(
                f"Repeat {repeat}: distance distribution "
                f"not preserved in stratum {key}."
            )


# ============================================================
# VALIDATE ONE RANDOMIZED REPEAT
# ============================================================

def validate_repeat(
    observations,
    controls,
    repeat
):

    if len(controls) != len(observations):

        raise ValueError(
            f"Repeat {repeat}: unexpected row count."
        )

    if controls["observation_id"].duplicated().any():

        raise ValueError(
            f"Repeat {repeat}: duplicate observation IDs."
        )

    if not np.array_equal(
        np.sort(
            controls["observation_id"].to_numpy()
        ),
        np.arange(len(observations))
    ):

        raise ValueError(
            f"Repeat {repeat}: observation identity mismatch."
        )

    if (
        controls["width"] < 0
    ).any():

        raise ValueError(
            f"Repeat {repeat}: negative widths."
        )

    if not np.isfinite(
        controls[
            [
                "lower",
                "upper"
            ]
        ].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            f"Repeat {repeat}: non-finite boundaries."
        )

    # --------------------------------------------------------
    # Width preservation
    # --------------------------------------------------------

    if not np.allclose(
        controls["upper"] - controls["lower"],
        controls["width"],
        rtol=0,
        atol=1e-9
    ):

        raise ValueError(
            f"Repeat {repeat}: width preservation failed."
        )

    # --------------------------------------------------------
    # Directional geometry
    # --------------------------------------------------------

    above = controls[
        controls["approach"] == "From Above"
    ]

    below = controls[
        controls["approach"] == "From Below"
    ]

    if (
        above["upper"] >= above["close"]
    ).any():

        raise ValueError(
            f"Repeat {repeat}: From Above geometry failed."
        )

    if (
        below["lower"] <= below["close"]
    ).any():

        raise ValueError(
            f"Repeat {repeat}: From Below geometry failed."
        )

    # --------------------------------------------------------
    # Distance permutation
    # --------------------------------------------------------

    validate_distance_permutation(
        observations,
        controls,
        repeat
    )


# ============================================================
# GENERATE CONTROLS IN STREAMING MODE
# ============================================================

def generate_random_controls(
    observations,
    group_data,
    rng,
    output_file
):

    print("\nGENERATING RANDOMIZED CONTROLS")
    print("=" * 70)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Remove previous output.

    if output_file.exists():

        output_file.unlink()

    total_rows = 0

    for repeat in range(
        1,
        RANDOM_REPEATS + 1
    ):

        controls = generate_one_repeat(
            group_data,
            rng,
            repeat
        )

        if (
            repeat == 1
            or repeat % 100 == 0
        ):

            validate_repeat(
                observations,
                controls,
                repeat
            )

        controls.to_csv(

            output_file,

            mode=(
                "w"
                if repeat == 1
                else "a"
            ),

            header=(
                repeat == 1
            ),

            index=False,

            float_format="%.10f"
        )

        total_rows += len(controls)

        if (
            repeat == 1
            or repeat % 50 == 0
            or repeat == RANDOM_REPEATS
        ):

            print(
                f"Completed repeat "
                f"{repeat}/{RANDOM_REPEATS} "
                f"| Rows written: {total_rows:,}"
            )

        del controls

    expected_rows = (
        len(observations)
        * RANDOM_REPEATS
    )

    if total_rows != expected_rows:

        raise ValueError(
            "Final randomized control row count mismatch."
        )

    print("\nStreaming generation: PASSED")

    print(
        f"Expected rows: {expected_rows:,}"
    )

    print(
        f"Written rows: {total_rows:,}"
    )

    return total_rows


# ============================================================
# VALIDATE SAVED CONTROL FILE
# ============================================================

def validate_saved_file(
    observations,
    total_rows,
    output_file
):

    print("\nVALIDATING SAVED CONTROL FILE")
    print("=" * 70)

    counts = {}

    first_repeat_parts = []

    for chunk in pd.read_csv(
        output_file,
        chunksize=100_000
    ):

        repeat_counts = chunk.groupby(
            "repeat"
        ).size()

        for repeat, count in repeat_counts.items():

            counts[repeat] = (
                counts.get(repeat, 0)
                + int(count)
            )

        first_repeat_chunk = chunk[
            chunk["repeat"] == 1
        ]

        if not first_repeat_chunk.empty:

            first_repeat_parts.append(
                first_repeat_chunk
            )

    if len(counts) != RANDOM_REPEATS:

        raise ValueError(
            "Incorrect number of saved repeats."
        )

    if not all(
        count == len(observations)
        for count in counts.values()
    ):

        raise ValueError(
            "Saved repeat row counts are inconsistent."
        )

    if total_rows != (
        len(observations) * RANDOM_REPEATS
    ):

        raise ValueError(
            "Saved total row count mismatch."
        )

    # --------------------------------------------------------
    # Validate first repeat identity
    # --------------------------------------------------------

    if not first_repeat_parts:

        raise ValueError(
            "First repeat not found in saved file."
        )

    first_repeat = pd.concat(
        first_repeat_parts,
        ignore_index=True
    )

    first_repeat = first_repeat.sort_values(
        "observation_id"
    ).reset_index(
        drop=True
    )

    actual = observations.sort_values(
        "observation_id"
    ).reset_index(
        drop=True
    )

    if not np.array_equal(
        first_repeat["observation_id"].to_numpy(),
        actual["observation_id"].to_numpy()
    ):

        raise ValueError(
            "First-repeat observation IDs do not match."
        )

    for column in [
        "index",
        "region_id",
        "approach",
        "time_block",
        "volatility_bin"
    ]:

        if not (
            first_repeat[column].to_numpy()
            == actual[column].to_numpy()
        ).all():

            raise ValueError(
                f"First-repeat identity mismatch: {column}"
            )

    for column in [
        "close",
        "atr",
        "width"
    ]:

        if not np.allclose(
            first_repeat[column].to_numpy(dtype=float),
            actual[column].to_numpy(dtype=float),
            rtol=0,
            atol=1e-6
        ):

            raise ValueError(
                f"First-repeat identity mismatch: {column}"
            )

    print("Saved repeat count: PASSED")
    print("Saved row counts: PASSED")
    print("First-repeat identity: PASSED")


# ============================================================
# SAVE CONFIGURATION MANIFEST
# ============================================================

def save_manifest(
    observations,
    total_rows,
    singleton_count,
    singleton_strata,
    threshold,
    output_file,
    manifest_file,
    child_seed
):

    threshold_label = (
        f"{int(round(threshold * 100)):03d}"
    )

    manifest = {

        "version": "V20.11",

        "experiment": "Region proximity sensitivity",

        "configuration": threshold_label,

        "proximity_threshold_atr": float(
            threshold
        ),

        "source_regions": str(
            REGIONS_DIR
            / f"validation_regions_{threshold_label}.csv"
        ),

        "source_market": str(
            MARKET_FILE
        ),

        "eligible_observations": int(
            len(observations)
        ),

        "approach_counts": {

            str(key): int(value)

            for key, value in (
                observations["approach"]
                .value_counts()
                .items()
            )
        },

        "volatility_bin_counts": {

            str(key): int(value)

            for key, value in (
                observations["volatility_bin"]
                .value_counts()
                .sort_index()
                .items()
            )
        },

        "time_blocks": int(
            observations["time_block"].nunique()
        ),

        "random_repeats": int(
            RANDOM_REPEATS
        ),

        "random_seed_entropy": int(
            RANDOM_SEED
        ),

        "random_seed_spawn_key": list(
            child_seed.spawn_key
        ),

        "time_block_size": int(
            TIME_BLOCK_SIZE
        ),

        "volatility_thresholds": {

            "q25": ATR_Q25,

            "q50": ATR_Q50,

            "q75": ATR_Q75
        },

        "randomization_strata": [

            "approach",

            "time_block",

            "volatility_bin"
        ],

        "matched_strata": int(
            observations.groupby(
                [
                    "approach",
                    "time_block",
                    "volatility_bin"
                ]
            ).ngroups
        ),

        "singleton_strata": int(
            singleton_strata
        ),

        "singleton_observations": int(
            singleton_count
        ),

        "preserved_properties": [

            "observation identity",

            "approach direction",

            "region width",

            "observation time",

            "time block",

            "volatility category",

            "within-stratum distance distribution"
        ],

        "randomized_property": (
            "Approach distance reassigned by permutation "
            "within matching strata."
        ),

        "randomization_validation": (

            "Distance distributions checked within each "
            "stratum for repeats 1, 100, 200, ..., 900."
        ),

        "generation_method": (
            "One repeat generated and written at a time."
        ),

        "randomization_interpretation": (

            "Retrospective conditional randomization null. "
            "Not a real-time trading process and not a "
            "universal random-region null."
        ),

        "output_rows": int(
            total_rows
        ),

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
            manifest,
            file,
            indent=4
        )


# ============================================================
# PROCESS ONE CONFIGURATION
# ============================================================

def process_configuration(
    market,
    threshold,
    child_seed
):

    threshold_label = (
        f"{int(round(threshold * 100)):03d}"
    )

    output_file = (
        CONTROLS_DIR
        / f"validation_random_controls_{threshold_label}.csv"
    )

    manifest_file = (
        MANIFESTS_DIR
        / f"random_controls_{threshold_label}_manifest.json"
    )

    print("\n" + "=" * 75)

    print(
        f"V20.11 RANDOM CONTROL CONFIGURATION "
        f"| {threshold:.2f} ATR"
    )

    print("=" * 75)

    observations = prepare_observations(
        market,
        threshold
    )

    (
        group_data,
        singleton_count,
        singleton_strata
    ) = prepare_randomization_groups(
        observations
    )

    # Each configuration receives an independent RNG stream.

    rng = np.random.default_rng(
        child_seed
    )

    total_rows = generate_random_controls(
        observations,
        group_data,
        rng,
        output_file
    )

    validate_saved_file(
        observations,
        total_rows,
        output_file
    )

    save_manifest(
        observations,
        total_rows,
        singleton_count,
        singleton_strata,
        threshold,
        output_file,
        manifest_file,
        child_seed
    )

    print("\nCONFIGURATION COMPLETED")

    print(
        f"Threshold: {threshold:.2f} ATR"
    )

    print(
        f"Eligible observations: {len(observations):,}"
    )

    print(
        f"Randomized controls: {total_rows:,}"
    )

    print("\nOutput files:")

    print(output_file)

    print(manifest_file)

    return {

        "threshold_atr": threshold,

        "eligible_observations": len(
            observations
        ),

        "random_repeats": RANDOM_REPEATS,

        "randomized_control_rows": total_rows,

        "matched_strata": len(
            group_data
        ),

        "singleton_strata": singleton_strata,

        "singleton_observations": singleton_count,

        "control_file": str(
            output_file
        ),

        "manifest_file": str(
            manifest_file
        )
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)

    print(
        "ATLAS V20.11 - RANDOMIZED CONTROL GENERATION"
    )

    print("=" * 75)

    CONTROLS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MANIFESTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 1. Load common market data
    # --------------------------------------------------------

    market = load_market()

    # --------------------------------------------------------
    # 2. Generate independent random streams
    # --------------------------------------------------------

    seed_sequence = np.random.SeedSequence(
        RANDOM_SEED
    )

    child_seeds = seed_sequence.spawn(
        len(PROXIMITY_THRESHOLDS)
    )

    # --------------------------------------------------------
    # 3. Process all configurations
    # --------------------------------------------------------

    results = []

    for threshold, child_seed in zip(
        PROXIMITY_THRESHOLDS,
        child_seeds
    ):

        result = process_configuration(
            market,
            threshold,
            child_seed
        )

        results.append(
            result
        )

    # --------------------------------------------------------
    # 4. Save comparison summary
    # --------------------------------------------------------

    comparison = pd.DataFrame(
        results
    )

    comparison_file = (
        BASE_DIR
        / "v20_11_random_control_summary.csv"
    )

    comparison.to_csv(
        comparison_file,
        index=False
    )

    # --------------------------------------------------------
    # 5. Display results
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print(
        "V20.11 RANDOM CONTROL SUMMARY"
    )

    print("=" * 75)

    print(
        comparison[
            [
                "threshold_atr",
                "eligible_observations",
                "random_repeats",
                "randomized_control_rows",
                "matched_strata",
                "singleton_strata"
            ]
        ].to_string(index=False)
    )

    print("\nComparison file:")

    print(comparison_file)

    print("\n" + "=" * 75)

    print(
        "V20.11 RANDOM CONTROL GENERATION COMPLETED."
    )

    print("=" * 75)


if __name__ == "__main__":

    main()