from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data/processed/v19")

ACTUAL_FILE = BASE_DIR / "validation_actual_interactions_v19.csv"
CONTROL_FILE = BASE_DIR / "validation_random_interactions_v19.csv"

V20_OVERALL_FILE = BASE_DIR / "v20_volatility_interaction_overall.csv"
V20_BLOCKS_FILE = BASE_DIR / "v20_volatility_interaction_blocks.csv"
V20_BOOTSTRAP_FILE = BASE_DIR / "v20_volatility_interaction_bootstrap.csv"

OUTPUT_OVERALL = BASE_DIR / "v20_1_partial_block_overall.csv"
OUTPUT_BLOCKS = BASE_DIR / "v20_1_partial_block_chronology.csv"
OUTPUT_BOOTSTRAP = BASE_DIR / "v20_1_partial_block_bootstrap.csv"
OUTPUT_COMPARISON = BASE_DIR / "v20_1_partial_block_comparison.csv"
OUTPUT_MANIFEST = BASE_DIR / "v20_1_partial_block_manifest.json"


# ============================================================
# EXPERIMENT STRUCTURE
# ============================================================

HORIZONS = [3, 6, 12]

APPROACHES = [
    "From Above",
    "From Below",
]

VOLATILITY_BINS = [0, 1, 2, 3]

PRIMARY_METRIC = "entered_count"

GROUP_COLUMNS = [
    "horizon",
    "approach",
    "time_block",
    "volatility_bin",
]

EXPECTED_REPEATS = 999

EXPECTED_BLOCKS = 29

EXCLUDED_BLOCK = 28

ANALYSIS_BLOCKS = 28

BOOTSTRAP_REPLICATES = 10000

BOOTSTRAP_BLOCK_LENGTHS = [5, 10, 15]

RANDOM_SEED = 19031


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("Loading actual interaction data...")

    actual = pd.read_csv(ACTUAL_FILE)

    print("Loading randomized interaction data...")

    controls = pd.read_csv(CONTROL_FILE)

    print("Actual rows:", len(actual))
    print("Control rows:", len(controls))

    return actual, controls


# ============================================================
# VALIDATION
# ============================================================

def validate_data(actual, controls):

    print("\nVALIDATING INPUT DATA")
    print("=" * 75)

    actual = actual.copy()
    controls = controls.copy()

    required_actual = [
        *GROUP_COLUMNS,
        "observations",
        PRIMARY_METRIC,
    ]

    required_controls = [
        "repeat",
        *required_actual,
    ]

    for column in required_actual:

        if column not in actual.columns:
            raise ValueError(
                f"Missing actual column: {column}"
            )

    for column in required_controls:

        if column not in controls.columns:
            raise ValueError(
                f"Missing control column: {column}"
            )

    integer_columns = [
        "horizon",
        "time_block",
        "volatility_bin",
        "observations",
        PRIMARY_METRIC,
    ]

    for column in integer_columns:

        for name, frame in [
            ("actual", actual),
            ("controls", controls),
        ]:

            values = pd.to_numeric(
                frame[column],
                errors="raise",
            ).to_numpy(dtype=float)

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Non-finite {column} in {name}."
                )

            if not np.all(values == np.floor(values)):
                raise ValueError(
                    f"Non-integer {column} in {name}."
                )

            frame[column] = values.astype(int)

    repeat_values = pd.to_numeric(
        controls["repeat"],
        errors="raise",
    ).to_numpy(dtype=float)

    if not np.isfinite(repeat_values).all():
        raise ValueError(
            "Non-finite repeat identifiers."
        )

    if not np.all(
        repeat_values == np.floor(repeat_values)
    ):
        raise ValueError(
            "Non-integer repeat identifiers."
        )

    controls["repeat"] = repeat_values.astype(int)

    # --------------------------------------------------------
    # CATEGORY VALIDATION
    # --------------------------------------------------------

    if set(actual["horizon"].unique()) != set(HORIZONS):
        raise ValueError("Unexpected actual horizons.")

    if set(controls["horizon"].unique()) != set(HORIZONS):
        raise ValueError("Unexpected control horizons.")

    if set(actual["approach"].unique()) != set(APPROACHES):
        raise ValueError("Unexpected actual approaches.")

    if set(controls["approach"].unique()) != set(APPROACHES):
        raise ValueError("Unexpected control approaches.")

    if not set(actual["volatility_bin"].unique()).issubset(
        set(VOLATILITY_BINS)
    ):
        raise ValueError("Unexpected actual volatility bins.")

    if not set(controls["volatility_bin"].unique()).issubset(
        set(VOLATILITY_BINS)
    ):
        raise ValueError("Unexpected control volatility bins.")

    if not set(actual["time_block"].unique()).issubset(
        set(range(EXPECTED_BLOCKS))
    ):
        raise ValueError("Unexpected actual time blocks.")

    if not set(controls["time_block"].unique()).issubset(
        set(range(EXPECTED_BLOCKS))
    ):
        raise ValueError("Unexpected control time blocks.")

    # --------------------------------------------------------
    # REPEAT VALIDATION
    # --------------------------------------------------------

    expected_repeats = np.arange(
        1,
        EXPECTED_REPEATS + 1,
    )

    observed_repeats = np.sort(
        controls["repeat"].unique()
    )

    if not np.array_equal(
        expected_repeats,
        observed_repeats,
    ):
        raise ValueError(
            "Expected exactly 999 repeats, numbered 1-999."
        )

    # --------------------------------------------------------
    # UNIQUENESS
    # --------------------------------------------------------

    if actual.duplicated(GROUP_COLUMNS).any():
        raise ValueError(
            "Duplicate actual aggregation groups."
        )

    control_keys = [
        "repeat",
        *GROUP_COLUMNS,
    ]

    if controls.duplicated(control_keys).any():
        raise ValueError(
            "Duplicate randomized aggregation groups."
        )

    # --------------------------------------------------------
    # COUNT INTEGRITY
    # --------------------------------------------------------

    for name, frame in [
        ("actual", actual),
        ("controls", controls),
    ]:

        if (frame["observations"] <= 0).any():
            raise ValueError(
                f"Non-positive observations in {name}."
            )

        if (frame[PRIMARY_METRIC] < 0).any():
            raise ValueError(
                f"Negative entry counts in {name}."
            )

        if (
            frame[PRIMARY_METRIC]
            > frame["observations"]
        ).any():

            raise ValueError(
                f"Entry count exceeds observations in {name}."
            )

    # --------------------------------------------------------
    # EXACT POPULATION MATCHING
    # --------------------------------------------------------

    print("Checking exact population matching...")

    actual_population = (
        actual[
            GROUP_COLUMNS + ["observations"]
        ]
        .sort_values(GROUP_COLUMNS)
        .reset_index(drop=True)
    )

    for repeat in expected_repeats:

        current = (
            controls[
                controls["repeat"] == repeat
            ][GROUP_COLUMNS + ["observations"]]
            .sort_values(GROUP_COLUMNS)
            .reset_index(drop=True)
        )

        if not current.equals(actual_population):
            raise ValueError(
                f"Population mismatch in repeat {repeat}."
            )

    print("Category validation: PASSED")
    print("Repeat validation: PASSED")
    print("Uniqueness validation: PASSED")
    print("Count validation: PASSED")
    print("Exact population matching: PASSED")

    # --------------------------------------------------------
    # BLOCK 28 VALIDATION
    # --------------------------------------------------------

    block_counts = (
        actual.groupby("time_block")["observations"]
        .sum()
    )

    if EXCLUDED_BLOCK not in block_counts.index:
        raise ValueError(
            "Expected incomplete block 28 was not found."
        )

    if not set(range(ANALYSIS_BLOCKS)).issubset(
        set(block_counts.index)
    ):
        raise ValueError(
            "One or more complete blocks are missing."
        )

    print("\nCHRONOLOGICAL BLOCK POPULATIONS")

    print(
        block_counts.to_string()
    )

    print(
        "\nBlock 28 will be excluded from V20.1."
    )

    return actual, controls


# ============================================================
# HOLM CORRECTION
# ============================================================

def holm_adjust(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    n = len(p_values)

    order = np.argsort(p_values)

    sorted_p = p_values[order]

    adjusted_sorted = np.empty(
        n,
        dtype=float,
    )

    running_max = 0.0

    for i, p in enumerate(sorted_p):

        adjusted = (n - i) * p

        running_max = max(
            running_max,
            adjusted,
        )

        adjusted_sorted[i] = min(
            running_max,
            1.0,
        )

    adjusted = np.empty(
        n,
        dtype=float,
    )

    adjusted[order] = adjusted_sorted

    return adjusted


# ============================================================
# BUILD ARRAYS
# ============================================================

def build_arrays(actual, controls, horizon, approach):

    a = actual[
        (actual["horizon"] == horizon)
        & (actual["approach"] == approach)
        & (actual["time_block"] < ANALYSIS_BLOCKS)
    ]

    c = controls[
        (controls["horizon"] == horizon)
        & (controls["approach"] == approach)
        & (controls["time_block"] < ANALYSIS_BLOCKS)
    ]

    a_success = np.zeros(
        (ANALYSIS_BLOCKS, 4),
        dtype=np.int64,
    )

    a_obs = np.zeros(
        (ANALYSIS_BLOCKS, 4),
        dtype=np.int64,
    )

    c_success = np.zeros(
        (EXPECTED_REPEATS, ANALYSIS_BLOCKS, 4),
        dtype=np.int64,
    )

    c_obs = np.zeros(
        (EXPECTED_REPEATS, ANALYSIS_BLOCKS, 4),
        dtype=np.int64,
    )

    grouped_actual = (
        a.groupby(
            ["time_block", "volatility_bin"]
        )
        .agg(
            successes=(PRIMARY_METRIC, "sum"),
            observations=("observations", "sum"),
        )
    )

    for (block, bin_id), row in grouped_actual.iterrows():

        b = int(block)
        v = int(bin_id)

        a_success[b, v] = int(row["successes"])
        a_obs[b, v] = int(row["observations"])

    grouped_controls = (
        c.groupby(
            [
                "repeat",
                "time_block",
                "volatility_bin",
            ]
        )
        .agg(
            successes=(PRIMARY_METRIC, "sum"),
            observations=("observations", "sum"),
        )
    )

    for (repeat, block, bin_id), row in grouped_controls.iterrows():

        r = int(repeat) - 1
        b = int(block)
        v = int(bin_id)

        c_success[r, b, v] = int(row["successes"])
        c_obs[r, b, v] = int(row["observations"])

    # Population equality.

    if not np.array_equal(
        c_obs,
        np.broadcast_to(
            a_obs,
            c_obs.shape,
        ),
    ):
        raise ValueError(
            f"Array population mismatch: {horizon}, {approach}"
        )

    return a_success, a_obs, c_success, c_obs


# ============================================================
# RATE CALCULATIONS
# ============================================================

def calculate_interaction(
    actual_successes,
    actual_observations,
    control_successes,
    control_observations,
):

    actual_rates = np.zeros(4, dtype=float)

    random_rates = np.zeros(
        (EXPECTED_REPEATS, 4),
        dtype=float,
    )

    for bin_id in VOLATILITY_BINS:

        actual_obs = actual_observations[:, bin_id].sum()

        actual_success = actual_successes[:, bin_id].sum()

        if actual_obs <= 0:
            raise ValueError(
                f"Zero actual population in bin {bin_id}."
            )

        actual_rates[bin_id] = (
            actual_success / actual_obs
        )

        random_obs = (
            control_observations[:, :, bin_id].sum(axis=1)
        )

        random_success = (
            control_successes[:, :, bin_id].sum(axis=1)
        )

        if (random_obs <= 0).any():
            raise ValueError(
                f"Zero random population in bin {bin_id}."
            )

        random_rates[:, bin_id] = (
            random_success / random_obs
        )

    actual_contrast = (
        actual_rates[3] - actual_rates[2]
    )

    random_contrasts = (
        random_rates[:, 3] - random_rates[:, 2]
    )

    random_mean = float(
        np.mean(random_contrasts)
    )

    interaction = (
        actual_contrast - random_mean
    )

    return {
        "actual_rates": actual_rates,
        "random_rates": random_rates,
        "actual_contrast": actual_contrast,
        "random_contrasts": random_contrasts,
        "random_mean": random_mean,
        "interaction": interaction,
    }


# ============================================================
# OVERALL POOLED ANALYSIS
# ============================================================

def analyze_overall(actual, controls):

    print("\nV20.1 POOLED INTERACTION ANALYSIS")
    print("=" * 75)

    rows = []

    for horizon in HORIZONS:

        for approach in APPROACHES:

            arrays = build_arrays(
                actual,
                controls,
                horizon,
                approach,
            )

            a_success, a_obs, c_success, c_obs = arrays

            result = calculate_interaction(
                a_success,
                a_obs,
                c_success,
                c_obs,
            )

            actual_rates = result["actual_rates"]
            random_rates = result["random_rates"]

            random_contrasts = result["random_contrasts"]

            interaction = result["interaction"]

            # ------------------------------------------------
            # MONTE CARLO TEST
            # ------------------------------------------------

            distance = abs(interaction)

            random_distances = np.abs(
                random_contrasts - result["random_mean"]
            )

            two_sided_p = (
                1 + np.sum(random_distances >= distance)
            ) / (
                EXPECTED_REPEATS + 1
            )

            lower_tail_p = (
                1 + np.sum(
                    random_contrasts
                    <= result["actual_contrast"]
                )
            ) / (
                EXPECTED_REPEATS + 1
            )

            # ------------------------------------------------
            # POOLED BIN RESULTS
            # ------------------------------------------------

            row = {

                "horizon": horizon,

                "approach": approach,

                "included_blocks": ANALYSIS_BLOCKS,

                "excluded_block": EXCLUDED_BLOCK,

                "bin2_observations": int(
                    a_obs[:, 2].sum()
                ),

                "bin3_observations": int(
                    a_obs[:, 3].sum()
                ),

                "bin2_actual_rate_pct": (
                    actual_rates[2] * 100
                ),

                "bin2_random_rate_pct": (
                    random_rates[:, 2].mean() * 100
                ),

                "bin2_difference_pp": (
                    (
                        actual_rates[2]
                        - random_rates[:, 2].mean()
                    ) * 100
                ),

                "bin3_actual_rate_pct": (
                    actual_rates[3] * 100
                ),

                "bin3_random_rate_pct": (
                    random_rates[:, 3].mean() * 100
                ),

                "bin3_difference_pp": (
                    (
                        actual_rates[3]
                        - random_rates[:, 3].mean()
                    ) * 100
                ),

                "actual_bin3_minus_bin2_pp": (
                    result["actual_contrast"] * 100
                ),

                "random_bin3_minus_bin2_mean_pp": (
                    result["random_mean"] * 100
                ),

                "interaction_difference_pp": (
                    interaction * 100
                ),

                "random_interaction_sd_pp": (
                    np.std(
                        random_contrasts,
                        ddof=1,
                    ) * 100
                ),

                "randomization_two_sided_p": (
                    two_sided_p
                ),

                "randomization_lower_tail_p": (
                    lower_tail_p
                ),

            }

            rows.append(row)

    result = pd.DataFrame(rows)

    result["holm_two_sided_p"] = holm_adjust(
        result["randomization_two_sided_p"].to_numpy()
    )

    result["holm_lower_tail_p"] = holm_adjust(
        result["randomization_lower_tail_p"].to_numpy()
    )

    print(
        result.round(4).to_string(index=False)
    )

    return result


# ============================================================
# CHRONOLOGICAL ANALYSIS
# ============================================================

def analyze_blocks(actual, controls):

    print("\nV20.1 CHRONOLOGICAL ANALYSIS")
    print("=" * 75)

    rows = []

    for horizon in HORIZONS:

        for approach in APPROACHES:

            arrays = build_arrays(
                actual,
                controls,
                horizon,
                approach,
            )

            a_success, a_obs, c_success, c_obs = arrays

            for block in range(ANALYSIS_BLOCKS):

                bin_results = {}

                for bin_id in [2, 3]:

                    observations = int(
                        a_obs[block, bin_id]
                    )

                    if observations <= 0:
                        bin_results[bin_id] = None
                        continue

                    actual_rate = (
                        a_success[block, bin_id]
                        / observations
                    )

                    random_rates = (
                        c_success[:, block, bin_id]
                        / c_obs[:, block, bin_id]
                    )

                    random_mean = float(
                        np.mean(random_rates)
                    )

                    bin_results[bin_id] = {

                        "observations": observations,

                        "actual_rate": actual_rate,

                        "random_rate": random_mean,

                        "difference": (
                            actual_rate - random_mean
                        ),

                    }

                bin2 = bin_results[2]
                bin3 = bin_results[3]

                if bin2 is None or bin3 is None:
                    continue

                interaction = (
                    bin3["difference"]
                    - bin2["difference"]
                )

                rows.append({

                    "horizon": horizon,

                    "approach": approach,

                    "time_block": block,

                    "bin2_observations": (
                        bin2["observations"]
                    ),

                    "bin3_observations": (
                        bin3["observations"]
                    ),

                    "bin2_difference_pp": (
                        bin2["difference"] * 100
                    ),

                    "bin3_difference_pp": (
                        bin3["difference"] * 100
                    ),

                    "interaction_difference_pp": (
                        interaction * 100
                    ),

                })

    result = pd.DataFrame(rows)

    if result.empty:
        raise ValueError(
            "No valid chronological interactions."
        )

    # --------------------------------------------------------
    # EQUAL-BLOCK SUMMARY
    # --------------------------------------------------------

    summary = (
        result.groupby(
            ["horizon", "approach"]
        )
        .agg(
            valid_blocks=("time_block", "count"),

            negative_blocks=(
                "interaction_difference_pp",
                lambda x: int((x < 0).sum()),
            ),

            positive_blocks=(
                "interaction_difference_pp",
                lambda x: int((x > 0).sum()),
            ),

            zero_blocks=(
                "interaction_difference_pp",
                lambda x: int((x == 0).sum()),
            ),

            equal_block_mean_interaction_pp=(
                "interaction_difference_pp",
                "mean",
            ),

            equal_block_median_interaction_pp=(
                "interaction_difference_pp",
                "median",
            ),

        )
        .reset_index()
    )

    print("\nCHRONOLOGICAL BLOCK RESULTS")

    print(
        result.round(4).to_string(index=False)
    )

    print("\nEQUAL-BLOCK SUMMARY")

    print(
        summary.round(4).to_string(index=False)
    )

    return result, summary


# ============================================================
# MOVING-BLOCK BOOTSTRAP
# ============================================================

def make_bootstrap_indices(
    n_blocks,
    block_length,
    replicates,
    rng,
):

    number_of_starts = int(
        np.ceil(n_blocks / block_length)
    )

    starts = rng.integers(
        0,
        n_blocks - block_length + 1,
        size=(replicates, number_of_starts),
    )

    indices = np.empty(
        (replicates, n_blocks),
        dtype=np.int64,
    )

    for i in range(replicates):

        sampled = np.concatenate([
            np.arange(
                start,
                start + block_length,
            )
            for start in starts[i]
        ])

        indices[i] = sampled[:n_blocks]

    return indices


def bootstrap_interaction(
    a_success,
    a_obs,
    c_success,
    c_obs,
    block_length,
    rng,
):

    indices = make_bootstrap_indices(
        ANALYSIS_BLOCKS,
        block_length,
        BOOTSTRAP_REPLICATES,
        rng,
    )

    selected_repeats = rng.integers(
        0,
        EXPECTED_REPEATS,
        size=BOOTSTRAP_REPLICATES,
    )

    # --------------------------------------------------------
    # ACTUAL COUNTS
    # --------------------------------------------------------

    sampled_a_success = (
        a_success[indices].sum(axis=1)
    )

    sampled_a_obs = (
        a_obs[indices].sum(axis=1)
    )

    # --------------------------------------------------------
    # RANDOMIZED COUNTS
    # --------------------------------------------------------

    sampled_c_success = (
        c_success[
            selected_repeats[:, None],
            indices,
        ].sum(axis=1)
    )

    sampled_c_obs = (
        c_obs[
            selected_repeats[:, None],
            indices,
        ].sum(axis=1)
    )

    # --------------------------------------------------------
    # RATE CALCULATIONS
    # --------------------------------------------------------

    for bin_id in [2, 3]:

        if (
            sampled_a_obs[:, bin_id] <= 0
        ).any():

            raise ValueError(
                f"Zero actual bootstrap population in bin {bin_id}."
            )

        if (
            sampled_c_obs[:, bin_id] <= 0
        ).any():

            raise ValueError(
                f"Zero randomized bootstrap population in bin {bin_id}."
            )

    actual_rate_2 = (
        sampled_a_success[:, 2]
        / sampled_a_obs[:, 2]
    )

    actual_rate_3 = (
        sampled_a_success[:, 3]
        / sampled_a_obs[:, 3]
    )

    random_rate_2 = (
        sampled_c_success[:, 2]
        / sampled_c_obs[:, 2]
    )

    random_rate_3 = (
        sampled_c_success[:, 3]
        / sampled_c_obs[:, 3]
    )

    effects = (
        (actual_rate_3 - random_rate_3)
        - (actual_rate_2 - random_rate_2)
    ) * 100

    if not np.isfinite(effects).all():
        raise ValueError(
            "Invalid bootstrap interaction values."
        )

    return effects


# ============================================================
# BOOTSTRAP ANALYSIS
# ============================================================

def analyze_bootstrap(actual, controls):

    print("\nV20.1 MOVING-BLOCK BOOTSTRAP")
    print("=" * 75)

    rows = []

    master_rng = np.random.default_rng(
        RANDOM_SEED
    )

    for horizon in HORIZONS:

        for approach in APPROACHES:

            arrays = build_arrays(
                actual,
                controls,
                horizon,
                approach,
            )

            a_success, a_obs, c_success, c_obs = arrays

            point = calculate_interaction(
                a_success,
                a_obs,
                c_success,
                c_obs,
            )

            point_effect = (
                point["interaction"] * 100
            )

            for block_length in BOOTSTRAP_BLOCK_LENGTHS:

                effects = bootstrap_interaction(
                    a_success,
                    a_obs,
                    c_success,
                    c_obs,
                    block_length,
                    master_rng,
                )

                lower = float(
                    np.quantile(effects, 0.025)
                )

                upper = float(
                    np.quantile(effects, 0.975)
                )

                rows.append({

                    "horizon": horizon,

                    "approach": approach,

                    "block_length": block_length,

                    "bootstrap_replicates": (
                        BOOTSTRAP_REPLICATES
                    ),

                    "point_interaction_pp": (
                        point_effect
                    ),

                    "bootstrap_mean_pp": (
                        float(np.mean(effects))
                    ),

                    "ci_95_lower_pp": lower,

                    "ci_95_upper_pp": upper,

                    "ci_excludes_zero": (
                        lower > 0 or upper < 0
                    ),

                })

    result = pd.DataFrame(rows)

    print(
        result.round(4).to_string(index=False)
    )

    return result


# ============================================================
# COMPARISON WITH ORIGINAL V20
# ============================================================

def analyze_comparison(overall, blocks, bootstrap):

    print("\nCOMPARISON WITH ORIGINAL V20")
    print("=" * 75)

    if not V20_OVERALL_FILE.exists():
        raise FileNotFoundError(
            f"Missing original V20 file: {V20_OVERALL_FILE}"
        )

    if not V20_BLOCKS_FILE.exists():
        raise FileNotFoundError(
            f"Missing original V20 file: {V20_BLOCKS_FILE}"
        )

    if not V20_BOOTSTRAP_FILE.exists():
        raise FileNotFoundError(
            f"Missing original V20 file: {V20_BOOTSTRAP_FILE}"
        )

    old_overall = pd.read_csv(V20_OVERALL_FILE)
    old_blocks = pd.read_csv(V20_BLOCKS_FILE)
    old_bootstrap = pd.read_csv(V20_BOOTSTRAP_FILE)

    # --------------------------------------------------------
    # POOLED ESTIMATE COMPARISON
    # --------------------------------------------------------

    comparison = overall[
        [
            "horizon",
            "approach",
            "interaction_difference_pp",
            "randomization_two_sided_p",
            "holm_two_sided_p",
        ]
    ].merge(
        old_overall[
            [
                "horizon",
                "approach",
                "interaction_difference_pp",
                "randomization_two_sided_p",
                "holm_two_sided_p",
            ]
        ],
        on=["horizon", "approach"],
        suffixes=("_v20_1", "_v20"),
        validate="one_to_one",
    )

    comparison["interaction_change_pp"] = (
        comparison["interaction_difference_pp_v20_1"]
        - comparison["interaction_difference_pp_v20"]
    )

    # --------------------------------------------------------
    # CHRONOLOGICAL COMPARISON
    # --------------------------------------------------------

    old_chronology = (
        old_blocks.groupby(
            ["horizon", "approach"]
        )
        .agg(
            v20_equal_block_mean_pp=(
                "interaction_difference_pp",
                "mean",
            ),

            v20_negative_blocks=(
                "interaction_difference_pp",
                lambda x: int((x < 0).sum()),
            ),

            v20_valid_blocks=(
                "time_block",
                "count",
            ),

        )
        .reset_index()
    )

    new_chronology = (
        blocks.groupby(
            ["horizon", "approach"]
        )
        .agg(
            v20_1_equal_block_mean_pp=(
                "interaction_difference_pp",
                "mean",
            ),

            v20_1_negative_blocks=(
                "interaction_difference_pp",
                lambda x: int((x < 0).sum()),
            ),

            v20_1_valid_blocks=(
                "time_block",
                "count",
            ),

        )
        .reset_index()
    )

    comparison = comparison.merge(
        old_chronology,
        on=["horizon", "approach"],
        validate="one_to_one",
    )

    comparison = comparison.merge(
        new_chronology,
        on=["horizon", "approach"],
        validate="one_to_one",
    )

    comparison["equal_block_mean_change_pp"] = (
        comparison["v20_1_equal_block_mean_pp"]
        - comparison["v20_equal_block_mean_pp"]
    )

    # --------------------------------------------------------
    # BOOTSTRAP COMPARISON
    # --------------------------------------------------------

    bootstrap_comparison = bootstrap[
        [
            "horizon",
            "approach",
            "block_length",
            "ci_95_lower_pp",
            "ci_95_upper_pp",
        ]
    ].merge(
        old_bootstrap[
            [
                "horizon",
                "approach",
                "block_length",
                "ci_95_lower_pp",
                "ci_95_upper_pp",
            ]
        ],
        on=[
            "horizon",
            "approach",
            "block_length",
        ],
        suffixes=("_v20_1", "_v20"),
        validate="one_to_one",
    )

    print("\nPOOLED AND CHRONOLOGICAL COMPARISON")

    print(
        comparison.round(4).to_string(index=False)
    )

    print("\nBOOTSTRAP INTERVAL COMPARISON")

    print(
        bootstrap_comparison.round(4).to_string(index=False)
    )

    return comparison, bootstrap_comparison


# ============================================================
# SAVE MANIFEST
# ============================================================

def save_manifest(
    overall,
    blocks,
    bootstrap,
    comparison,
    bootstrap_comparison,
):

    manifest = {

        "project": "ATLAS",

        "version": "V20.1",

        "analysis": "Partial chronological block sensitivity",

        "source_version": "V19",

        "source_files": {

            "actual": str(ACTUAL_FILE),

            "randomized": str(CONTROL_FILE),

            "original_v20_overall": str(V20_OVERALL_FILE),

            "original_v20_blocks": str(V20_BLOCKS_FILE),

            "original_v20_bootstrap": str(V20_BOOTSTRAP_FILE),

        },

        "primary_metric": PRIMARY_METRIC,

        "randomization_repeats": EXPECTED_REPEATS,

        "original_blocks": EXPECTED_BLOCKS,

        "included_blocks": ANALYSIS_BLOCKS,

        "excluded_blocks": [EXCLUDED_BLOCK],

        "excluded_block_reason": (
            "Block 28 contains only 366 candles, "
            "compared with 1440 candles in blocks 0-27."
        ),

        "primary_contrast": (
            "(Actual bin 3 - Random bin 3) "
            "- (Actual bin 2 - Random bin 2)"
        ),

        "randomization_test": {

            "method": (
                "Two-sided Monte Carlo randomization test "
                "using the 28 complete chronological blocks."
            ),

            "plus_one_correction": True,

            "multiple_testing_correction": "Holm",

            "tests": len(overall),

        },

        "chronological_analysis": {

            "included_blocks": ANALYSIS_BLOCKS,

            "equal_block_summary": True,

            "observation_weighted_pooled_summary": True,

            "descriptive_only": True,

        },

        "bootstrap": {

            "method": (
                "Non-circular moving-block bootstrap "
                "using 28 complete chronological blocks."
            ),

            "replicates": BOOTSTRAP_REPLICATES,

            "block_lengths": BOOTSTRAP_BLOCK_LENGTHS,

            "randomization_handling": (
                "One complete randomization repeat selected "
                "per bootstrap replicate and retained across "
                "all sampled blocks."
            ),

            "seed": RANDOM_SEED,

            "interval": "Percentile 95% interval",

        },

        "comparison": {

            "original_v20_comparison": True,

            "pooled_interaction_comparison": True,

            "chronological_comparison": True,

            "bootstrap_interval_comparison": True,

        },

        "limitations": [

            "Only one chronological validation period is examined.",

            "Chronological blocks may be dependent.",

            "The moving-block bootstrap depends on its resampling assumptions.",

            "Randomized controls inherit the V19 conditional randomization assumptions.",

            "Subgroup contrasts do not establish a causal volatility effect.",

            "This analysis does not establish profitability.",

            "This analysis does not establish a trading strategy.",

        ],

        "output_rows": {

            "overall": len(overall),

            "chronological": len(blocks),

            "bootstrap": len(bootstrap),

            "comparison": len(comparison),

        },

    }

    with open(
        OUTPUT_MANIFEST,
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

    print("=" * 85)

    print(
        "ATLAS V20.1 - PARTIAL-BLOCK SENSITIVITY ANALYSIS"
    )

    print("=" * 85)

    actual, controls = load_data()

    actual, controls = validate_data(
        actual,
        controls,
    )

    # --------------------------------------------------------
    # POOLED ANALYSIS
    # --------------------------------------------------------

    overall = analyze_overall(
        actual,
        controls,
    )

    # --------------------------------------------------------
    # CHRONOLOGICAL ANALYSIS
    # --------------------------------------------------------

    blocks, summary = analyze_blocks(
        actual,
        controls,
    )

    # --------------------------------------------------------
    # BOOTSTRAP
    # --------------------------------------------------------

    bootstrap = analyze_bootstrap(
        actual,
        controls,
    )

    # --------------------------------------------------------
    # COMPARISON WITH V20
    # --------------------------------------------------------

    comparison, bootstrap_comparison = analyze_comparison(
        overall,
        blocks,
        bootstrap,
    )

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    overall.to_csv(
        OUTPUT_OVERALL,
        index=False,
    )

    blocks.to_csv(
        OUTPUT_BLOCKS,
        index=False,
    )

    bootstrap.to_csv(
        OUTPUT_BOOTSTRAP,
        index=False,
    )

    comparison.to_csv(
        OUTPUT_COMPARISON,
        index=False,
    )

    save_manifest(
        overall,
        blocks,
        bootstrap,
        comparison,
        bootstrap_comparison,
    )

    print("\nOUTPUT FILES")
    print("=" * 75)

    print(OUTPUT_OVERALL)
    print(OUTPUT_BLOCKS)
    print(OUTPUT_BOOTSTRAP)
    print(OUTPUT_COMPARISON)
    print(OUTPUT_MANIFEST)

    print(
        "\nV20.1 PARTIAL-BLOCK SENSITIVITY ANALYSIS COMPLETED."
    )


if __name__ == "__main__":
    main()