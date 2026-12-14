from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

MARKET_FILE = Path(
    "data/processed/v19/validation_market_v19.csv"
)

REGION_FILE = Path(
    "data/processed/v19/validation_regions_v19.csv"
)

OUTPUT_FILE = Path(
    "data/processed/v19/validation_random_controls_v19.csv"
)

MANIFEST_FILE = Path(
    "data/processed/v19/random_controls_manifest_v19.json"
)

RANDOM_REPEATS = 999
TIME_BLOCK_SIZE = 1440
RANDOM_SEED = 19001

ATR_Q25 = 2.126228
ATR_Q50 = 3.343632
ATR_Q75 = 5.322673

VALIDATION_START_INDEX = 94932

EXPECTED_OBSERVATIONS = 17338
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
# PREPARE ACTUAL REGION OBSERVATIONS
# ============================================================

def prepare_observations():

    print("Loading validation market data...")

    market = pd.read_csv(MARKET_FILE)

    print("Loading validation regions...")

    regions = pd.read_csv(REGION_FILE)

    market["time"] = pd.to_datetime(
        market["time"],
        utc=True,
    )

    regions["time"] = pd.to_datetime(
        regions["time"],
        utc=True,
    )

    market["index"] = (
        np.arange(len(market))
        + VALIDATION_START_INDEX
    )

    if len(market) != EXPECTED_MARKET_LENGTH:
        raise ValueError(
            "Unexpected validation market length."
        )

    market_lookup = market.set_index("index")

    for row in regions.itertuples():

        market_row = market_lookup.loc[row.index]

        if market_row["time"] != row.time:
            raise ValueError(
                f"Timestamp mismatch at index {row.index}"
            )

        if not np.isclose(
            market_row["atr_14"],
            row.atr,
            rtol=0,
            atol=1e-6,
        ):
            raise ValueError(
                f"ATR mismatch at index {row.index}"
            )

    print("Timestamp alignment: PASSED")
    print("ATR alignment: PASSED")

    regions = regions.merge(
        market[["index", "close"]],
        on="index",
        how="left",
        validate="many_to_one",
    )

    if regions["close"].isna().any():
        raise ValueError(
            "Missing market closing prices."
        )

    regions["approach"] = np.select(
        [
            regions["close"] > regions["upper"],
            regions["close"] < regions["lower"],
        ],
        [
            "From Above",
            "From Below",
        ],
        default="Already Inside",
    )

    regions["distance"] = np.where(
        regions["approach"] == "From Above",

        regions["close"] - regions["upper"],

        np.where(
            regions["approach"] == "From Below",
            regions["lower"] - regions["close"],
            np.nan,
        ),
    )

    observations = regions[
        regions["approach"].isin(
            ["From Above", "From Below"]
        )
    ].copy()

    observations = observations[
        (observations["distance"] > 0)
        & (observations["atr"] > 0)
    ].copy()

    observations["width"] = (
        observations["upper"]
        - observations["lower"]
    )

    observations["width_atr"] = (
        observations["width"]
        / observations["atr"]
    )

    observations["time_block"] = (
        (
            observations["index"]
            - VALIDATION_START_INDEX
        )
        // TIME_BLOCK_SIZE
    ).astype(int)

    observations["volatility_bin"] = (
        observations["atr"]
        .apply(classify_volatility)
        .astype(int)
    )

    observations = observations.sort_values(
        "index"
    ).reset_index(drop=True)

    observations["observation_id"] = np.arange(
        len(observations)
    )

    print("\nOBSERVATION PREPARATION")
    print("=" * 70)

    print(
        "Total reconstructed regions:",
        len(regions),
    )

    print(
        "Eligible approach observations:",
        len(observations),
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

    print(
        "\nTime blocks:",
        observations["time_block"].nunique(),
    )

    if len(observations) != EXPECTED_OBSERVATIONS:
        raise ValueError(
            f"Expected {EXPECTED_OBSERVATIONS} observations, "
            f"found {len(observations)}."
        )

    return observations


# ============================================================
# PREPARE RANDOMIZATION STRATA
# ============================================================

def prepare_randomization_groups(observations):

    groups = observations.groupby(
        [
            "approach",
            "time_block",
            "volatility_bin",
        ],
        sort=True,
    )

    group_data = []

    for key, group in groups:

        group = group.copy()

        distances = group["distance"].to_numpy(
            dtype=float
        )

        group_data.append(
            (key, group, distances)
        )

    singleton_count = sum(
        len(distances)
        for _, _, distances in group_data
        if len(distances) == 1
    )

    print("\nRANDOMIZATION STRATA")
    print("=" * 70)

    print("Matched strata:", len(group_data))

    print(
        "Observations in singleton strata:",
        singleton_count,
    )

    return group_data, singleton_count


# ============================================================
# GENERATE ONE RANDOMIZED REPEAT
# ============================================================

def generate_one_repeat(
    group_data,
    rng,
    repeat,
):

    repeat_parts = []

    for key, group, distances in group_data:

        randomized_distances = rng.permutation(
            distances
        )

        close = group["close"].to_numpy(dtype=float)

        width = group["width"].to_numpy(dtype=float)

        approach = group["approach"].to_numpy()

        from_above = approach == "From Above"

        lower = np.empty(len(group), dtype=float)
        upper = np.empty(len(group), dtype=float)

        # ----------------------------------------------------
        # FROM ABOVE
        #
        # Current price is above the interval.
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
        #
        # Current price is below the interval.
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

            "index": group["index"].to_numpy(),

            "region_id": group["region_id"].to_numpy(),

            "repeat": repeat,

            "approach": approach,

            "time_block": group[
                "time_block"
            ].to_numpy(),

            "volatility_bin": group[
                "volatility_bin"
            ].to_numpy(),

            "close": close,

            "atr": group["atr"].to_numpy(dtype=float),

            "width": width,

            "lower": lower,

            "upper": upper,

        })

        repeat_parts.append(control)

    result = pd.concat(
        repeat_parts,
        ignore_index=True,
    )

    result = result[OUTPUT_COLUMNS]

    return result


# ============================================================
# VALIDATE ONE RANDOMIZED REPEAT
# ============================================================

def validate_repeat(
    observations,
    controls,
    repeat,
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
        np.sort(controls["observation_id"].to_numpy()),
        np.arange(len(observations)),
    ):
        raise ValueError(
            f"Repeat {repeat}: observation IDs do not match."
        )

    if (controls["width"] < 0).any():
        raise ValueError(
            f"Repeat {repeat}: negative widths."
        )

    if not np.isfinite(
        controls[["lower", "upper"]].to_numpy()
    ).all():
        raise ValueError(
            f"Repeat {repeat}: non-finite boundaries."
        )

    if not np.allclose(
        controls["upper"] - controls["lower"],
        controls["width"],
        rtol=0,
        atol=1e-9,
    ):
        raise ValueError(
            f"Repeat {repeat}: width preservation failed."
        )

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


# ============================================================
# GENERATE CONTROLS IN STREAMING MODE
# ============================================================

def generate_random_controls(
    observations,
    group_data,
):

    print("\nGENERATING RANDOMIZED CONTROLS")
    print("=" * 70)

    rng = np.random.default_rng(RANDOM_SEED)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Remove previous output so an interrupted run
    # cannot accidentally append to an old file.

    if OUTPUT_FILE.exists():
        OUTPUT_FILE.unlink()

    total_rows = 0

    for repeat in range(1, RANDOM_REPEATS + 1):

        controls = generate_one_repeat(
            group_data,
            rng,
            repeat,
        )

        if repeat == 1:
            validate_repeat(
                observations,
                controls,
                repeat,
            )

        elif repeat % 100 == 0:
            validate_repeat(
                observations,
                controls,
                repeat,
            )

        controls.to_csv(
            OUTPUT_FILE,
            mode="w" if repeat == 1 else "a",
            header=(repeat == 1),
            index=False,
            float_format="%.10f",
        )

        total_rows += len(controls)

        if (
            repeat == 1
            or repeat % 50 == 0
            or repeat == RANDOM_REPEATS
        ):

            print(
                f"Completed repeat {repeat}/{RANDOM_REPEATS} "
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
        "Expected rows:",
        f"{expected_rows:,}",
    )

    print(
        "Written rows:",
        f"{total_rows:,}",
    )

    return total_rows


# ============================================================
# VALIDATE SAVED CONTROL FILE
# ============================================================

def validate_saved_file(observations, total_rows):

    print("\nVALIDATING SAVED RANDOMIZED CONTROLS")
    print("=" * 70)

    counts = {}

    first_repeat = None

    for chunk in pd.read_csv(
        OUTPUT_FILE,
        chunksize=100_000,
    ):

        if first_repeat is None:
            first_repeat = chunk[
                chunk["repeat"] == 1
            ].copy()

        repeat_counts = chunk.groupby(
            "repeat"
        ).size()

        for repeat, count in repeat_counts.items():

            counts[repeat] = (
                counts.get(repeat, 0)
                + int(count)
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

    # Verify the first repeat against original observations.

    if first_repeat is None:
        raise ValueError(
            "Could not retrieve first repeat."
        )

    first_repeat = first_repeat[
        first_repeat["repeat"] == 1
    ]

    if len(first_repeat) != len(observations):
        raise ValueError(
            "First repeat has an unexpected row count."
        )

    actual = observations[
        [
            "observation_id",
            "index",
            "region_id",
            "approach",
            "time_block",
            "volatility_bin",
            "close",
            "atr",
            "width",
        ]
    ]

    control = first_repeat[
        [
            "observation_id",
            "index",
            "region_id",
            "approach",
            "time_block",
            "volatility_bin",
            "close",
            "atr",
            "width",
        ]
    ]

    comparison = actual.merge(
        control,
        on="observation_id",
        suffixes=("_actual", "_control"),
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    if not (
        comparison["_merge"] == "both"
    ).all():
        raise ValueError(
            "First-repeat observation identity failed."
        )

    for column in [
        "index",
        "region_id",
        "approach",
        "time_block",
        "volatility_bin",
    ]:

        if not (
            comparison[f"{column}_actual"]
            == comparison[f"{column}_control"]
        ).all():
            raise ValueError(
                f"First-repeat identity mismatch: {column}"
            )

    for column in [
        "close",
        "atr",
        "width",
    ]:

        if not np.allclose(
            comparison[f"{column}_actual"],
            comparison[f"{column}_control"],
            rtol=0,
            atol=1e-6,
        ):
            raise ValueError(
                f"First-repeat identity mismatch: {column}"
            )

    print("Saved repeat count: PASSED")
    print("Saved row counts: PASSED")
    print("First-repeat observation identity: PASSED")


# ============================================================
# MANIFEST
# ============================================================

def save_manifest(
    observations,
    total_rows,
    singleton_count,
):

    manifest = {

        "version": "V19",

        "purpose": (
            "Chronological validation randomized controls"
        ),

        "source_regions": str(REGION_FILE),

        "source_market": str(MARKET_FILE),

        "eligible_observations": int(
            len(observations)
        ),

        "random_repeats": RANDOM_REPEATS,

        "random_seed": RANDOM_SEED,

        "time_block_size": TIME_BLOCK_SIZE,

        "volatility_thresholds": {

            "q25": ATR_Q25,

            "q50": ATR_Q50,

            "q75": ATR_Q75,

        },

        "randomization_strata": [

            "approach",

            "time_block",

            "volatility_bin",

        ],

        "preserved_properties": [

            "region_width",

            "approach_direction",

            "time_block",

            "volatility_category",

            "observation_time",

        ],

        "randomized_property": "approach_distance",

        "singleton_strata": (
            "Distances remain unchanged"
        ),

        "singleton_observations": int(
            singleton_count
        ),

        "zero_width_regions": "Retained",

        "randomization_interpretation": (

            "Retrospective conditional randomization null. "
            "Not a real-time trading process."
        ),

        "directional_geometry": {

            "from_above": (
                "Control interval lies below current close"
            ),

            "from_below": (
                "Control interval lies above current close"
            ),

        },

        "generation_method": (
            "One repeat generated and written at a time"
        ),

        "output_rows": int(total_rows),

        "output_file": str(OUTPUT_FILE),

    }

    with open(
        MANIFEST_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)

    print(
        "ATLAS V19 - RANDOMIZED CONTROL CONSTRUCTION"
    )

    print("=" * 75)

    observations = prepare_observations()

    group_data, singleton_count = (
        prepare_randomization_groups(observations)
    )

    total_rows = generate_random_controls(
        observations,
        group_data,
    )

    validate_saved_file(
        observations,
        total_rows,
    )

    save_manifest(
        observations,
        total_rows,
        singleton_count,
    )

    print("\n" + "=" * 75)

    print("V19 RANDOMIZED CONTROL RESULTS")

    print("=" * 75)

    print(
        "Eligible observations:",
        len(observations),
    )

    print(
        "Random repeats:",
        RANDOM_REPEATS,
    )

    print(
        "Total randomized controls:",
        f"{total_rows:,}",
    )

    print("\nOUTPUT FILES")

    print(OUTPUT_FILE)
    print(MANIFEST_FILE)

    print(
        "\nV19 RANDOMIZED CONTROL CONSTRUCTION COMPLETED."
    )


if __name__ == "__main__":
    main()