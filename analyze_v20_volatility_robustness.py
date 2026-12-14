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

OUTPUT_OVERALL = BASE_DIR / "v20_volatility_interaction_overall.csv"
OUTPUT_BLOCKS = BASE_DIR / "v20_volatility_interaction_blocks.csv"
OUTPUT_BOOTSTRAP = BASE_DIR / "v20_volatility_interaction_bootstrap.csv"
OUTPUT_MANIFEST = BASE_DIR / "v20_volatility_robustness_manifest.json"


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

BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_BLOCK_LENGTHS = [5, 10, 15]

RANDOM_SEED = 19030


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
# VALIDATE DATA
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
    # CATEGORY CHECKS
    # --------------------------------------------------------

    if set(actual["horizon"].unique()) != set(HORIZONS):
        raise ValueError(
            "Unexpected actual horizons."
        )

    if set(controls["horizon"].unique()) != set(HORIZONS):
        raise ValueError(
            "Unexpected control horizons."
        )

    if not set(actual["approach"].unique()).issubset(
        set(APPROACHES)
    ):
        raise ValueError(
            "Unexpected actual approaches."
        )

    if not set(controls["approach"].unique()).issubset(
        set(APPROACHES)
    ):
        raise ValueError(
            "Unexpected control approaches."
        )

    if not set(actual["volatility_bin"].unique()).issubset(
        set(VOLATILITY_BINS)
    ):
        raise ValueError(
            "Unexpected actual volatility bins."
        )

    if not set(controls["volatility_bin"].unique()).issubset(
        set(VOLATILITY_BINS)
    ):
        raise ValueError(
            "Unexpected control volatility bins."
        )

    if not set(actual["time_block"].unique()).issubset(
        set(range(EXPECTED_BLOCKS))
    ):
        raise ValueError(
            "Unexpected actual time blocks."
        )

    if not set(controls["time_block"].unique()).issubset(
        set(range(EXPECTED_BLOCKS))
    ):
        raise ValueError(
            "Unexpected control time blocks."
        )

    # --------------------------------------------------------
    # REPEAT CHECKS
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
    # COUNT VALIDATION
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

    return actual, controls


# ============================================================
# RATE HELPERS
# ============================================================

def safe_rate(successes, observations):

    if observations <= 0:
        return np.nan

    return successes / observations


# ============================================================
# OVERALL VOLATILITY INTERACTION
# ============================================================

def analyze_overall(actual, controls):

    print("\nOVERALL VOLATILITY INTERACTION")
    print("=" * 75)

    rows = []

    for horizon in HORIZONS:

        for approach in APPROACHES:

            actual_subset = actual[
                (actual["horizon"] == horizon)
                & (actual["approach"] == approach)
            ]

            control_subset = controls[
                (controls["horizon"] == horizon)
                & (controls["approach"] == approach)
            ]

            # ------------------------------------------------
            # BUILD ARRAYS FOR THIS HORIZON AND APPROACH
            # ------------------------------------------------

            a_success = np.zeros(
                (EXPECTED_BLOCKS, 4),
                dtype=np.int64,
            )

            a_obs = np.zeros(
                (EXPECTED_BLOCKS, 4),
                dtype=np.int64,
            )

            c_success = np.zeros(
                (EXPECTED_REPEATS, EXPECTED_BLOCKS, 4),
                dtype=np.int64,
            )

            c_obs = np.zeros(
                (EXPECTED_REPEATS, EXPECTED_BLOCKS, 4),
                dtype=np.int64,
            )

            grouped_actual = (
                actual_subset.groupby(
                    ["time_block", "volatility_bin"]
                )
                .agg(
                    successes=(PRIMARY_METRIC, "sum"),
                    observations=("observations", "sum"),
                )
            )

            for (block, bin_id), row in grouped_actual.iterrows():

                a_success[int(block), int(bin_id)] = int(
                    row["successes"]
                )

                a_obs[int(block), int(bin_id)] = int(
                    row["observations"]
                )

            grouped_controls = (
                control_subset.groupby(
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

                c_success[r, b, v] = int(
                    row["successes"]
                )

                c_obs[r, b, v] = int(
                    row["observations"]
                )

            # ------------------------------------------------
            # BIN-LEVEL DIFFERENCES
            # ------------------------------------------------

            bin_results = {}

            for bin_id in VOLATILITY_BINS:

                actual_total_obs = int(
                    a_obs[:, bin_id].sum()
                )

                actual_total_success = int(
                    a_success[:, bin_id].sum()
                )

                actual_rate = safe_rate(
                    actual_total_success,
                    actual_total_obs,
                )

                random_success = (
                    c_success[:, :, bin_id].sum(axis=1)
                )

                random_obs = (
                    c_obs[:, :, bin_id].sum(axis=1)
                )

                if (random_obs <= 0).any():
                    raise ValueError(
                        f"Zero randomized population in volatility bin {bin_id}."
                    )

                random_rates = (
                    random_success / random_obs
                )

                random_mean = float(
                    np.mean(random_rates)
                )

                difference = (
                    actual_rate - random_mean
                )

                bin_results[bin_id] = {

                    "actual_observations": actual_total_obs,

                    "actual_entries": actual_total_success,

                    "actual_rate": actual_rate,

                    "random_mean_rate": random_mean,

                    "difference": difference,

                    "random_sd": float(
                        np.std(random_rates, ddof=1)
                    ),

                }

            # ------------------------------------------------
            # BIN 2 VS BIN 3 INTERACTION
            # ------------------------------------------------

            bin2 = bin_results[2]
            bin3 = bin_results[3]

            if (
                bin2["actual_observations"] <= 0
                or bin3["actual_observations"] <= 0
            ):
                raise ValueError(
                    "Insufficient population for bin 2/bin 3 contrast."
                )

            actual_contrast = (
                bin3["actual_rate"]
                - bin2["actual_rate"]
            )

            random_bin2 = (
                c_success[:, :, 2].sum(axis=1)
                / c_obs[:, :, 2].sum(axis=1)
            )

            random_bin3 = (
                c_success[:, :, 3].sum(axis=1)
                / c_obs[:, :, 3].sum(axis=1)
            )

            random_contrasts = (
                random_bin3 - random_bin2
            )

            random_contrast_mean = float(
                np.mean(random_contrasts)
            )

            interaction = (
                actual_contrast
                - random_contrast_mean
            )

            # ------------------------------------------------
            # TWO-SIDED RANDOMIZATION TEST
            # ------------------------------------------------

            distance = abs(
                actual_contrast
                - random_contrast_mean
            )

            random_distances = np.abs(
                random_contrasts
                - random_contrast_mean
            )

            p_value = (
                1 + np.sum(random_distances >= distance)
            ) / (
                EXPECTED_REPEATS + 1
            )

            # ------------------------------------------------
            # LOWER-TAIL SENSITIVITY
            # ------------------------------------------------

            lower_p = (
                1 + np.sum(
                    random_contrasts <= actual_contrast
                )
            ) / (
                EXPECTED_REPEATS + 1
            )

            # ------------------------------------------------
            # POOLED HIGH-VOLATILITY RESULT
            # ------------------------------------------------

            high_actual_obs = int(
                a_obs[:, 2:4].sum()
            )

            high_actual_success = int(
                a_success[:, 2:4].sum()
            )

            high_actual_rate = (
                high_actual_success
                / high_actual_obs
            )

            high_random_success = (
                c_success[:, :, 2:4].sum(axis=(1, 2))
            )

            high_random_obs = (
                c_obs[:, :, 2:4].sum(axis=(1, 2))
            )

            if (high_random_obs <= 0).any():
                raise ValueError(
                    "Zero randomized high-volatility population."
                )

            high_random_rates = (
                high_random_success / high_random_obs
            )

            high_random_mean = float(
                np.mean(high_random_rates)
            )

            high_difference = (
                high_actual_rate - high_random_mean
            )

            # ------------------------------------------------
            # RECORD
            # ------------------------------------------------

            rows.append({

                "horizon": horizon,

                "approach": approach,

                "bin2_observations": (
                    bin2["actual_observations"]
                ),

                "bin3_observations": (
                    bin3["actual_observations"]
                ),

                "bin2_actual_rate_pct": (
                    bin2["actual_rate"] * 100
                ),

                "bin2_random_rate_pct": (
                    bin2["random_mean_rate"] * 100
                ),

                "bin2_difference_pp": (
                    bin2["difference"] * 100
                ),

                "bin3_actual_rate_pct": (
                    bin3["actual_rate"] * 100
                ),

                "bin3_random_rate_pct": (
                    bin3["random_mean_rate"] * 100
                ),

                "bin3_difference_pp": (
                    bin3["difference"] * 100
                ),

                "actual_bin3_minus_bin2_pp": (
                    actual_contrast * 100
                ),

                "random_bin3_minus_bin2_mean_pp": (
                    random_contrast_mean * 100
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

                "random_interaction_q025_pp": (
                    np.quantile(
                        random_contrasts,
                        0.025,
                    ) * 100
                ),

                "random_interaction_q975_pp": (
                    np.quantile(
                        random_contrasts,
                        0.975,
                    ) * 100
                ),

                "randomization_two_sided_p": (
                    p_value
                ),

                "randomization_lower_tail_p": (
                    lower_p
                ),

                "high_volatility_observations": (
                    high_actual_obs
                ),

                "high_volatility_actual_rate_pct": (
                    high_actual_rate * 100
                ),

                "high_volatility_random_rate_pct": (
                    high_random_mean * 100
                ),

                "high_volatility_difference_pp": (
                    high_difference * 100
                ),

            })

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
# HOLM MULTIPLE-TEST CORRECTION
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
# CHRONOLOGICAL INTERACTION ANALYSIS
# ============================================================

def analyze_blocks(actual, controls):

    print("\nCHRONOLOGICAL INTERACTION ANALYSIS")
    print("=" * 75)

    rows = []

    for horizon in HORIZONS:

        for approach in APPROACHES:

            a = actual[
                (actual["horizon"] == horizon)
                & (actual["approach"] == approach)
            ]

            c = controls[
                (controls["horizon"] == horizon)
                & (controls["approach"] == approach)
            ]

            for block in range(EXPECTED_BLOCKS):

                block_results = {}

                for bin_id in [2, 3]:

                    actual_part = a[
                        (a["time_block"] == block)
                        & (
                            a["volatility_bin"] == bin_id
                        )
                    ]

                    control_part = c[
                        (c["time_block"] == block)
                        & (
                            c["volatility_bin"] == bin_id
                        )
                    ]

                    observations = int(
                        actual_part["observations"].sum()
                    )

                    if observations == 0:
                        block_results[bin_id] = None
                        continue

                    actual_successes = int(
                        actual_part[PRIMARY_METRIC].sum()
                    )

                    actual_rate = (
                        actual_successes / observations
                    )

                    random_totals = (
                        control_part.groupby("repeat")
                        .agg(
                            successes=(PRIMARY_METRIC, "sum"),
                            observations=("observations", "sum"),
                        )
                        .sort_index()
                    )

                    if len(random_totals) != EXPECTED_REPEATS:
                        raise ValueError(
                            "Missing repeats in chronological analysis."
                        )

                    if not (
                        random_totals["observations"]
                        == observations
                    ).all():

                        raise ValueError(
                            "Block population mismatch."
                        )

                    random_rates = (
                        random_totals["successes"]
                        / random_totals["observations"]
                    ).to_numpy()

                    random_mean = float(
                        np.mean(random_rates)
                    )

                    block_results[bin_id] = {

                        "observations": observations,

                        "actual_rate": actual_rate,

                        "random_rate": random_mean,

                        "difference": (
                            actual_rate - random_mean
                        ),

                    }

                bin2 = block_results[2]
                bin3 = block_results[3]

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

    print(
        result.round(4).to_string(index=False)
    )

    print("\nCHRONOLOGICAL SUMMARY")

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

            mean_interaction_pp=(
                "interaction_difference_pp",
                "mean",
            ),

            median_interaction_pp=(
                "interaction_difference_pp",
                "median",
            ),

        )
        .reset_index()
    )

    print(
        summary.round(4).to_string(index=False)
    )

    return result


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
    actual_successes,
    actual_observations,
    control_successes,
    control_observations,
    block_length,
    rng,
):

    n_blocks = EXPECTED_BLOCKS

    bootstrap_indices = make_bootstrap_indices(
        n_blocks,
        block_length,
        BOOTSTRAP_REPLICATES,
        rng,
    )

    selected_repeats = rng.integers(
        0,
        EXPECTED_REPEATS,
        size=BOOTSTRAP_REPLICATES,
    )

    sampled_actual_successes = (
        actual_successes[bootstrap_indices]
        .sum(axis=1)
    )

    sampled_actual_observations = (
        actual_observations[bootstrap_indices]
        .sum(axis=1)
    )

    sampled_control_successes = (
        control_successes[
            selected_repeats[:, None],
            bootstrap_indices,
        ].sum(axis=1)
    )

    sampled_control_observations = (
        control_observations[
            selected_repeats[:, None],
            bootstrap_indices,
        ].sum(axis=1)
    )

    # Guard against zero denominators.
    for bin_id in [2, 3]:

        if (
            sampled_actual_observations[:, bin_id] <= 0
        ).any():

            raise ValueError(
                f"Zero actual bootstrap population in bin {bin_id}."
            )

        if (
            sampled_control_observations[:, bin_id] <= 0
        ).any():

            raise ValueError(
                f"Zero randomized bootstrap population in bin {bin_id}."
            )

    actual_rate_2 = (
        sampled_actual_successes[:, 2]
        / sampled_actual_observations[:, 2]
    )

    actual_rate_3 = (
        sampled_actual_successes[:, 3]
        / sampled_actual_observations[:, 3]
    )

    random_rate_2 = (
        sampled_control_successes[:, 2]
        / sampled_control_observations[:, 2]
    )

    random_rate_3 = (
        sampled_control_successes[:, 3]
        / sampled_control_observations[:, 3]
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

    print("\nMOVING-BLOCK BOOTSTRAP")
    print("=" * 75)

    rows = []

    master_rng = np.random.default_rng(
        RANDOM_SEED
    )

    for horizon in HORIZONS:

        for approach in APPROACHES:

            a = actual[
                (actual["horizon"] == horizon)
                & (actual["approach"] == approach)
            ]

            c = controls[
                (controls["horizon"] == horizon)
                & (controls["approach"] == approach)
            ]

            a_success = np.zeros(
                (EXPECTED_BLOCKS, 4),
                dtype=np.int64,
            )

            a_obs = np.zeros(
                (EXPECTED_BLOCKS, 4),
                dtype=np.int64,
            )

            c_success = np.zeros(
                (EXPECTED_REPEATS, EXPECTED_BLOCKS, 4),
                dtype=np.int64,
            )

            c_obs = np.zeros(
                (EXPECTED_REPEATS, EXPECTED_BLOCKS, 4),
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

                a_success[int(block), int(bin_id)] = int(
                    row["successes"]
                )

                a_obs[int(block), int(bin_id)] = int(
                    row["observations"]
                )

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

                c_success[r, b, v] = int(
                    row["successes"]
                )

                c_obs[r, b, v] = int(
                    row["observations"]
                )

            # ------------------------------------------------
            # POINT ESTIMATE
            # ------------------------------------------------

            actual_rate_2 = (
                a_success[:, 2].sum()
                / a_obs[:, 2].sum()
            )

            actual_rate_3 = (
                a_success[:, 3].sum()
                / a_obs[:, 3].sum()
            )

            random_rate_2 = (
                c_success[:, :, 2].sum(axis=1)
                / c_obs[:, :, 2].sum(axis=1)
            )

            random_rate_3 = (
                c_success[:, :, 3].sum(axis=1)
                / c_obs[:, :, 3].sum(axis=1)
            )

            point_effect = (
                actual_rate_3
                - actual_rate_2
                - np.mean(random_rate_3 - random_rate_2)
            ) * 100

            # ------------------------------------------------
            # BOOTSTRAP
            # ------------------------------------------------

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
# SAVE MANIFEST
# ============================================================

def save_manifest(
    overall,
    blocks,
    bootstrap,
):

    manifest = {

        "project": "ATLAS",

        "version": "V20",

        "analysis": "Volatility interaction robustness",

        "source_version": "V19",

        "source_files": {

            "actual": str(ACTUAL_FILE),

            "randomized": str(CONTROL_FILE),

        },

        "primary_metric": PRIMARY_METRIC,

        "randomization_repeats": EXPECTED_REPEATS,

        "time_blocks": EXPECTED_BLOCKS,

        "horizons": HORIZONS,

        "approaches": APPROACHES,

        "volatility_categories": VOLATILITY_BINS,

        "primary_contrast": {

            "description": (
                "Difference between actual-minus-random "
                "entry effects in volatility bin 3 and bin 2."
            ),

            "formula": (
                "(Actual rate bin 3 - Random mean rate bin 3) "
                "- (Actual rate bin 2 - Random mean rate bin 2)"
            ),

        },

        "randomization_test": {

            "method": (
                "Two-sided Monte Carlo comparison of the "
                "observed bin-3-minus-bin-2 actual contrast "
                "against the 999 randomized bin-3-minus-bin-2 contrasts."
            ),

            "plus_one_correction": True,

            "multiple_testing_correction": "Holm",

            "tests": len(overall),

        },

        "bootstrap": {

            "method": (
                "Non-circular moving-block bootstrap over "
                "chronological time blocks."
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

        "chronological_analysis": {

            "descriptive_only": True,

            "blocks_may_be_dependent": True,

            "final_block_is_shorter": True,

        },

        "validation": {

            "exact_repeat_population_matching": True,

            "unique_actual_groups": True,

            "unique_control_groups": True,

            "count_integrity": True,

        },

        "limitations": [

            "Volatility categories were defined using development data.",

            "The analysis uses one chronological validation period.",

            "Randomized controls inherit the assumptions of the V19 "
            "conditional randomization design.",

            "Subgroup contrasts are not proof of a causal volatility effect.",

            "Bootstrap intervals depend on the moving-block assumptions.",

            "The final chronological block is shorter than the preceding blocks.",

            "This analysis does not establish profitability.",

            "This analysis does not establish a trading strategy.",

        ],

        "output_rows": {

            "overall": len(overall),

            "chronological": len(blocks),

            "bootstrap": len(bootstrap),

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
        "ATLAS V20 - VOLATILITY INTERACTION ROBUSTNESS"
    )

    print("=" * 85)

    actual, controls = load_data()

    actual, controls = validate_data(
        actual,
        controls,
    )

    overall = analyze_overall(
        actual,
        controls,
    )

    blocks = analyze_blocks(
        actual,
        controls,
    )

    bootstrap = analyze_bootstrap(
        actual,
        controls,
    )

    # --------------------------------------------------------
    # SAVE RESULTS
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

    save_manifest(
        overall,
        blocks,
        bootstrap,
    )

    print("\nOUTPUT FILES")
    print("=" * 75)

    print(OUTPUT_OVERALL)
    print(OUTPUT_BLOCKS)
    print(OUTPUT_BOOTSTRAP)
    print(OUTPUT_MANIFEST)

    print(
        "\nV20 VOLATILITY ROBUSTNESS ANALYSIS COMPLETED."
    )


if __name__ == "__main__":
    main()