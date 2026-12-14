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

OUTPUT_DISTRIBUTIONS = BASE_DIR / "audit_randomization_distributions_v19.csv"
OUTPUT_TESTS = BASE_DIR / "audit_randomization_tests_v19.csv"
OUTPUT_BLOCKS = BASE_DIR / "audit_chronological_blocks_v19.csv"
OUTPUT_BOOTSTRAP = BASE_DIR / "audit_bootstrap_sensitivity_v19.csv"
OUTPUT_MANIFEST = BASE_DIR / "audit_manifest_v19.json"

EXPECTED_REPEATS = 999
EXPECTED_TIME_BLOCKS = 29

HORIZONS = [3, 6, 12]

APPROACHES = [
    "From Above",
    "From Below",
]

PRIMARY_METRIC = "entry"
PRIMARY_COLUMN = "entered_count"

BLOCK_LENGTHS = [5, 10, 15]

BOOTSTRAP_REPEATS = 10000

RANDOM_SEED = 19020


# ============================================================
# LOAD DATA
# ============================================================

def load_inputs():

    print("Loading actual interaction results...")

    actual = pd.read_csv(ACTUAL_FILE)

    print("Loading randomized interaction results...")

    controls = pd.read_csv(CONTROL_FILE)

    required_actual = [
        "horizon",
        "approach",
        "time_block",
        "volatility_bin",
        "observations",
        PRIMARY_COLUMN,
    ]

    required_controls = [
        "repeat",
        *required_actual,
    ]

    missing_actual = [
        column for column in required_actual
        if column not in actual.columns
    ]

    missing_controls = [
        column for column in required_controls
        if column not in controls.columns
    ]

    if missing_actual:
        raise ValueError(
            f"Missing actual columns: {missing_actual}"
        )

    if missing_controls:
        raise ValueError(
            f"Missing control columns: {missing_controls}"
        )

    print("Actual rows:", len(actual))
    print("Control rows:", len(controls))

    return actual, controls


# ============================================================
# VALIDATE INPUTS
# ============================================================

def validate_inputs(actual, controls):

    print("\nVALIDATING AUDIT INPUTS")
    print("=" * 75)

    actual = actual.copy()
    controls = controls.copy()

    integer_columns = [
        "horizon",
        "time_block",
        "volatility_bin",
        "observations",
        PRIMARY_COLUMN,
    ]

    for column in integer_columns:

        actual[column] = pd.to_numeric(
            actual[column],
            errors="raise",
        )

        controls[column] = pd.to_numeric(
            controls[column],
            errors="raise",
        )

        if not np.isfinite(
            actual[column].to_numpy(dtype=float)
        ).all():

            raise ValueError(
                f"Non-finite actual values: {column}"
            )

        if not np.isfinite(
            controls[column].to_numpy(dtype=float)
        ).all():

            raise ValueError(
                f"Non-finite control values: {column}"
            )

        if not np.all(
            actual[column] == actual[column].astype(int)
        ):

            raise ValueError(
                f"Non-integer actual values: {column}"
            )

        if not np.all(
            controls[column] == controls[column].astype(int)
        ):

            raise ValueError(
                f"Non-integer control values: {column}"
            )

        actual[column] = actual[column].astype(int)
        controls[column] = controls[column].astype(int)

    controls["repeat"] = pd.to_numeric(
        controls["repeat"],
        errors="raise",
    )

    if not np.isfinite(
        controls["repeat"].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Non-finite repeat identifiers."
        )

    if not np.all(
        controls["repeat"] == controls["repeat"].astype(int)
    ):

        raise ValueError(
            "Non-integer repeat identifiers."
        )

    controls["repeat"] = controls["repeat"].astype(int)

    if set(actual["horizon"].unique()) != set(HORIZONS):
        raise ValueError("Unexpected actual horizons.")

    if set(controls["horizon"].unique()) != set(HORIZONS):
        raise ValueError("Unexpected control horizons.")

    if not set(actual["approach"].unique()).issubset(
        set(APPROACHES)
    ):
        raise ValueError("Unexpected actual approaches.")

    if not set(controls["approach"].unique()).issubset(
        set(APPROACHES)
    ):
        raise ValueError("Unexpected control approaches.")

    # --------------------------------------------------------
    # VERIFY TIME BLOCK RANGE
    # --------------------------------------------------------

    expected_blocks = set(
        range(EXPECTED_TIME_BLOCKS)
    )

    actual_blocks = set(
        actual["time_block"].unique()
    )

    control_blocks = set(
        controls["time_block"].unique()
    )

    if not actual_blocks.issubset(expected_blocks):
        raise ValueError(
            "Unexpected actual time-block identifiers."
        )

    if not control_blocks.issubset(expected_blocks):
        raise ValueError(
            "Unexpected control time-block identifiers."
        )

    # --------------------------------------------------------
    # VERIFY REPEAT IDENTIFIERS
    # --------------------------------------------------------

    expected_repeats = np.arange(
        1,
        EXPECTED_REPEATS + 1,
    )

    observed_repeats = np.sort(
        controls["repeat"].unique()
    )

    if not np.array_equal(
        observed_repeats,
        expected_repeats,
    ):

        raise ValueError(
            "Expected randomized repeats 1-999."
        )

    # --------------------------------------------------------
    # VERIFY AGGREGATION GROUP UNIQUENESS
    # --------------------------------------------------------

    actual_group_columns = [
        "horizon",
        "approach",
        "time_block",
        "volatility_bin",
    ]

    control_group_columns = [
        "repeat",
        *actual_group_columns,
    ]

    if actual.duplicated(
        actual_group_columns
    ).any():

        raise ValueError(
            "Duplicate actual aggregation groups."
        )

    if controls.duplicated(
        control_group_columns
    ).any():

        raise ValueError(
            "Duplicate randomized aggregation groups."
        )

    # --------------------------------------------------------
    # COUNT INTEGRITY
    # --------------------------------------------------------

    for frame_name, frame in [
        ("actual", actual),
        ("controls", controls),
    ]:

        if (frame["observations"] <= 0).any():
            raise ValueError(
                f"Non-positive observations in {frame_name}."
            )

        if (frame[PRIMARY_COLUMN] < 0).any():
            raise ValueError(
                f"Negative entries in {frame_name}."
            )

        if (
            frame[PRIMARY_COLUMN]
            > frame["observations"]
        ).any():

            raise ValueError(
                f"Entries exceed observations in {frame_name}."
            )

    # --------------------------------------------------------
    # VERIFY POPULATION MATCHING
    #
    # IMPORTANT:
    # Multiple volatility bins may exist within one time block.
    # Aggregate across volatility bins before comparing.
    # --------------------------------------------------------

    print("\nChecking actual/control population matching...")

    matching_columns = [
        "horizon",
        "approach",
        "time_block",
    ]

    actual_population = (
        actual.groupby(
            matching_columns,
            as_index=False,
        )
        .agg(
            observations=("observations", "sum")
        )
        .sort_values(matching_columns)
        .reset_index(drop=True)
    )

    for repeat in expected_repeats:

        current = (
            controls[
                controls["repeat"] == repeat
            ]
            .groupby(
                matching_columns,
                as_index=False,
            )
            .agg(
                observations=("observations", "sum")
            )
            .sort_values(matching_columns)
            .reset_index(drop=True)
        )

        if not current.equals(actual_population):

            raise ValueError(
                f"Population mismatch in repeat {repeat}."
            )

    print("Repeat identifiers: PASSED")
    print("Aggregation uniqueness: PASSED")
    print("Count integrity: PASSED")
    print("All repeat populations match: PASSED")

    print("\nAUDIT INPUT VALIDATION PASSED")

    return actual, controls


# ============================================================
# HOLM MULTIPLE-TEST CORRECTION
# ============================================================

def holm_adjust(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    count = len(p_values)

    order = np.argsort(p_values)

    adjusted = np.empty(count)

    running_max = 0.0

    for rank, original_index in enumerate(order):

        value = (
            count - rank
        ) * p_values[original_index]

        running_max = max(
            running_max,
            value,
        )

        adjusted[original_index] = min(
            running_max,
            1.0,
        )

    return adjusted


# ============================================================
# RANDOMIZATION DISTRIBUTION AUDIT
# ============================================================

def build_randomization_distributions(
    actual,
    controls,
):

    print("\nANALYZING RANDOMIZATION DISTRIBUTIONS")
    print("=" * 75)

    rows = []

    distribution_map = {}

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

            actual_successes = (
                actual_subset[PRIMARY_COLUMN].sum()
            )

            actual_observations = (
                actual_subset["observations"].sum()
            )

            actual_rate = (
                actual_successes
                / actual_observations
            )

            randomized_total = (
                control_subset.groupby("repeat")
                .agg(
                    successes=(PRIMARY_COLUMN, "sum"),
                    observations=("observations", "sum"),
                )
                .sort_index()
            )

            random_rates = (
                randomized_total["successes"]
                / randomized_total["observations"]
            ).to_numpy(dtype=float)

            if len(random_rates) != EXPECTED_REPEATS:
                raise ValueError(
                    "Unexpected randomization distribution size."
                )

            random_mean = float(
                np.mean(random_rates)
            )

            random_sd = float(
                np.std(random_rates, ddof=1)
            )

            random_skew = float(
                pd.Series(random_rates).skew()
            )

            q25 = float(
                np.quantile(random_rates, 0.25)
            )

            q75 = float(
                np.quantile(random_rates, 0.75)
            )

            iqr = q75 - q25

            lower_fence = q25 - 1.5 * iqr
            upper_fence = q75 + 1.5 * iqr

            outlier_count = int(
                (
                    (random_rates < lower_fence)
                    | (random_rates > upper_fence)
                ).sum()
            )

            rows.append({
                "horizon": horizon,
                "approach": approach,
                "actual_rate_pct": actual_rate * 100,
                "random_mean_pct": random_mean * 100,
                "random_sd_pp": random_sd * 100,
                "random_skewness": random_skew,
                "random_min_pct": np.min(random_rates) * 100,
                "random_q025_pct": np.quantile(
                    random_rates, 0.025
                ) * 100,
                "random_q25_pct": q25 * 100,
                "random_median_pct": np.median(
                    random_rates
                ) * 100,
                "random_q75_pct": q75 * 100,
                "random_q975_pct": np.quantile(
                    random_rates, 0.975
                ) * 100,
                "random_max_pct": np.max(random_rates) * 100,
                "iqr_outlier_count": outlier_count,
                "iqr_outlier_pct": (
                    outlier_count
                    / len(random_rates)
                    * 100
                ),
                "actual_minus_random_mean_pp": (
                    actual_rate - random_mean
                ) * 100,
            })

            distribution_map[
                (horizon, approach)
            ] = {
                "actual_rate": actual_rate,
                "random_rates": random_rates,
            }

    distributions = pd.DataFrame(rows)

    print(
        distributions[
            [
                "horizon",
                "approach",
                "random_skewness",
                "random_sd_pp",
                "random_q025_pct",
                "random_median_pct",
                "random_q975_pct",
                "iqr_outlier_count",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    return distributions, distribution_map


# ============================================================
# RANDOMIZATION TEST SENSITIVITY
# ============================================================

def build_randomization_tests(
    distribution_map,
):

    print("\nCOMPARING RANDOMIZATION TEST METHODS")
    print("=" * 75)

    rows = []

    for (horizon, approach), data in distribution_map.items():

        actual_rate = data["actual_rate"]
        random_rates = data["random_rates"]

        random_mean = np.mean(random_rates)

        observed_difference = (
            actual_rate - random_mean
        )

        # Existing V19 centered two-sided test.

        observed_distance = abs(
            actual_rate - random_mean
        )

        simulated_distances = np.abs(
            random_rates - random_mean
        )

        existing_extreme = int(
            (
                simulated_distances
                >= observed_distance
            ).sum()
        )

        p_existing = (
            1 + existing_extreme
        ) / (
            len(random_rates) + 1
        )

        # Empirical lower and upper tails.

        lower_extreme = int(
            (random_rates <= actual_rate).sum()
        )

        upper_extreme = int(
            (random_rates >= actual_rate).sum()
        )

        p_lower = (
            1 + lower_extreme
        ) / (
            len(random_rates) + 1
        )

        p_upper = (
            1 + upper_extreme
        ) / (
            len(random_rates) + 1
        )

        p_doubled = min(
            1.0,
            2.0 * min(
                p_lower,
                p_upper,
            ),
        )

        rows.append({
            "horizon": horizon,
            "approach": approach,
            "actual_minus_random_mean_pp": (
                observed_difference * 100
            ),
            "p_existing_centered_two_sided": p_existing,
            "p_lower_tail": p_lower,
            "p_upper_tail": p_upper,
            "p_doubled_smaller_tail": p_doubled,
            "lower_tail_extreme_count": lower_extreme,
            "upper_tail_extreme_count": upper_extreme,
            "random_repeats": len(random_rates),
        })

    tests = pd.DataFrame(rows)

    tests["holm_lower_tail_p"] = holm_adjust(
        tests["p_lower_tail"].to_numpy()
    )

    tests["holm_doubled_tail_p"] = holm_adjust(
        tests["p_doubled_smaller_tail"].to_numpy()
    )

    print(
        tests.round(4).to_string(index=False)
    )

    return tests


# ============================================================
# PREPARE CHRONOLOGICAL BLOCK MATRICES
# ============================================================

def prepare_block_matrices(
    actual,
    controls,
    horizon,
    approach,
):

    actual_subset = actual[
        (actual["horizon"] == horizon)
        & (actual["approach"] == approach)
    ]

    control_subset = controls[
        (controls["horizon"] == horizon)
        & (controls["approach"] == approach)
    ]

    block_ids = np.arange(
        EXPECTED_TIME_BLOCKS
    )

    # Aggregate across volatility bins.

    actual_block = (
        actual_subset.groupby("time_block")
        .agg(
            observations=("observations", "sum"),
            successes=(PRIMARY_COLUMN, "sum"),
        )
        .reindex(
            block_ids,
            fill_value=0,
        )
    )

    actual_obs = actual_block[
        "observations"
    ].to_numpy(dtype=float)

    actual_success = actual_block[
        "successes"
    ].to_numpy(dtype=float)

    # Aggregate randomized outcomes across volatility bins.

    control_block = (
        control_subset.groupby(
            ["repeat", "time_block"]
        )
        .agg(
            observations=("observations", "sum"),
            successes=(PRIMARY_COLUMN, "sum"),
        )
        .reset_index()
    )

    control_obs = (
        control_block.pivot(
            index="repeat",
            columns="time_block",
            values="observations",
        )
        .reindex(
            columns=block_ids,
            fill_value=0,
        )
        .sort_index()
        .to_numpy(dtype=float)
    )

    control_success = (
        control_block.pivot(
            index="repeat",
            columns="time_block",
            values="successes",
        )
        .reindex(
            columns=block_ids,
            fill_value=0,
        )
        .sort_index()
        .to_numpy(dtype=float)
    )

    expected_observations = np.broadcast_to(
        actual_obs,
        control_obs.shape,
    )

    if not np.array_equal(
        control_obs,
        expected_observations,
    ):

        raise ValueError(
            "Block-level observation populations do not match."
        )

    return {
        "block_ids": block_ids,
        "actual_obs": actual_obs,
        "actual_success": actual_success,
        "control_obs": control_obs,
        "control_success": control_success,
    }


# ============================================================
# CHRONOLOGICAL BLOCK CONSISTENCY
# ============================================================

def build_chronological_diagnostics(
    actual,
    controls,
):

    print("\nANALYZING CHRONOLOGICAL BLOCK CONSISTENCY")
    print("=" * 75)

    rows = []

    for horizon in HORIZONS:

        for approach in APPROACHES:

            data = prepare_block_matrices(
                actual,
                controls,
                horizon,
                approach,
            )

            actual_obs = data["actual_obs"]
            actual_success = data["actual_success"]

            control_obs = data["control_obs"]
            control_success = data["control_success"]

            actual_rates = np.divide(
                actual_success,
                actual_obs,
                out=np.full_like(
                    actual_success,
                    np.nan,
                ),
                where=actual_obs > 0,
            )

            control_rates = np.divide(
                control_success,
                control_obs,
                out=np.full_like(
                    control_success,
                    np.nan,
                ),
                where=control_obs > 0,
            )

            random_mean_rates = np.nanmean(
                control_rates,
                axis=0,
            )

            differences = (
                actual_rates - random_mean_rates
            ) * 100

            valid = np.isfinite(differences)

            negative = int(
                np.sum(differences[valid] < 0)
            )

            positive = int(
                np.sum(differences[valid] > 0)
            )

            zero = int(
                np.sum(differences[valid] == 0)
            )

            valid_count = int(
                np.sum(valid)
            )

            negative_pct = (
                negative / valid_count * 100
                if valid_count > 0
                else np.nan
            )

            print(
                f"Horizon {horizon:2} | "
                f"{approach:10} | "
                f"Negative: {negative:2} | "
                f"Positive: {positive:2} | "
                f"Zero: {zero:2} | "
                f"Negative %: {negative_pct:.1f}"
            )

            for index, block in enumerate(
                data["block_ids"]
            ):

                rows.append({
                    "horizon": horizon,
                    "approach": approach,
                    "time_block": int(block),
                    "actual_observations": actual_obs[index],
                    "actual_entry_rate_pct": (
                        actual_rates[index] * 100
                        if np.isfinite(actual_rates[index])
                        else np.nan
                    ),
                    "random_entry_rate_mean_pct": (
                        random_mean_rates[index] * 100
                        if np.isfinite(random_mean_rates[index])
                        else np.nan
                    ),
                    "difference_pp": differences[index],
                    "negative_difference": (
                        bool(differences[index] < 0)
                        if np.isfinite(differences[index])
                        else None
                    ),
                })

    return pd.DataFrame(rows)


# ============================================================
# MOVING-BLOCK BOOTSTRAP
# ============================================================

def moving_block_bootstrap_audit(
    data,
    block_length,
    rng,
):

    actual_obs = data["actual_obs"]
    actual_success = data["actual_success"]

    control_obs = data["control_obs"]
    control_success = data["control_success"]

    number_of_blocks = len(actual_obs)
    number_of_repeats = control_success.shape[0]

    if block_length > number_of_blocks:
        raise ValueError(
            "Bootstrap block length exceeds available blocks."
        )

    number_of_segments = int(
        np.ceil(
            number_of_blocks / block_length
        )
    )

    conditional_results = np.empty(
        BOOTSTRAP_REPEATS,
        dtype=float,
    )

    joint_results = np.empty(
        BOOTSTRAP_REPEATS,
        dtype=float,
    )

    # Conditional control mean, calculated once.

    mean_control_success = (
        control_success.mean(axis=0)
    )

    mean_control_obs = (
        control_obs.mean(axis=0)
    )

    for batch_start in range(
        0,
        BOOTSTRAP_REPEATS,
        500,
    ):

        batch_size = min(
            500,
            BOOTSTRAP_REPEATS - batch_start,
        )

        starts = rng.integers(
            0,
            number_of_blocks - block_length + 1,
            size=(
                batch_size,
                number_of_segments,
            ),
        )

        offsets = np.arange(
            block_length
        )

        sampled_blocks = (
            starts[:, :, None]
            + offsets[None, None, :]
        )

        sampled_blocks = sampled_blocks.reshape(
            batch_size,
            -1,
        )[:, :number_of_blocks]

        # ----------------------------------------------------
        # RESAMPLED ACTUAL RATES
        # ----------------------------------------------------

        sampled_actual_obs = (
            actual_obs[sampled_blocks].sum(axis=1)
        )

        sampled_actual_success = (
            actual_success[sampled_blocks].sum(axis=1)
        )

        actual_rates = (
            sampled_actual_success
            / sampled_actual_obs
        )

        # ----------------------------------------------------
        # CONDITIONAL CONTROL
        # ----------------------------------------------------

        sampled_control_obs = (
            mean_control_obs[sampled_blocks].sum(axis=1)
        )

        sampled_control_success = (
            mean_control_success[sampled_blocks].sum(axis=1)
        )

        conditional_rates = (
            sampled_control_success
            / sampled_control_obs
        )

        conditional_results[
            batch_start:batch_start + batch_size
        ] = (
            actual_rates - conditional_rates
        ) * 100

        # ----------------------------------------------------
        # JOINT CONTROL
        #
        # One complete randomization repeat is selected for
        # each bootstrap replicate.
        # ----------------------------------------------------

        selected_repeats = rng.integers(
            0,
            number_of_repeats,
            size=batch_size,
        )

        selected_control_success = (
            control_success[
                selected_repeats[:, None],
                sampled_blocks,
            ]
        )

        selected_control_obs = (
            control_obs[
                selected_repeats[:, None],
                sampled_blocks,
            ]
        )

        joint_control_success = (
            selected_control_success.sum(axis=1)
        )

        joint_control_obs = (
            selected_control_obs.sum(axis=1)
        )

        joint_rates = (
            joint_control_success
            / joint_control_obs
        )

        joint_results[
            batch_start:batch_start + batch_size
        ] = (
            actual_rates - joint_rates
        ) * 100

    return {
        "conditional_ci_lower_pp": float(
            np.quantile(
                conditional_results,
                0.025,
            )
        ),
        "conditional_ci_upper_pp": float(
            np.quantile(
                conditional_results,
                0.975,
            )
        ),
        "joint_ci_lower_pp": float(
            np.quantile(
                joint_results,
                0.025,
            )
        ),
        "joint_ci_upper_pp": float(
            np.quantile(
                joint_results,
                0.975,
            )
        ),
        "bootstrap_replicates": BOOTSTRAP_REPEATS,
    }


# ============================================================
# BOOTSTRAP SENSITIVITY ANALYSIS
# ============================================================

def build_bootstrap_sensitivity(
    actual,
    controls,
):

    print("\nRUNNING BOOTSTRAP SENSITIVITY AUDIT")
    print("=" * 75)

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    rows = []

    for horizon in HORIZONS:

        for approach in APPROACHES:

            data = prepare_block_matrices(
                actual,
                controls,
                horizon,
                approach,
            )

            for block_length in BLOCK_LENGTHS:

                result = moving_block_bootstrap_audit(
                    data,
                    block_length,
                    rng,
                )

                rows.append({
                    "horizon": horizon,
                    "approach": approach,
                    "block_length": block_length,
                    **result,
                })

                print(
                    f"Horizon {horizon:2} | "
                    f"{approach:10} | "
                    f"Block {block_length:2} | "
                    f"Conditional CI "
                    f"[{result['conditional_ci_lower_pp']:+.3f}, "
                    f"{result['conditional_ci_upper_pp']:+.3f}] | "
                    f"Joint CI "
                    f"[{result['joint_ci_lower_pp']:+.3f}, "
                    f"{result['joint_ci_upper_pp']:+.3f}]"
                )

    return pd.DataFrame(rows)


# ============================================================
# SAVE MANIFEST
# ============================================================

def save_manifest(
    distributions,
    tests,
    blocks,
    bootstrap,
):

    manifest = {
        "project": "ATLAS V19",
        "stage": "Statistical audit",
        "randomization_repeats": EXPECTED_REPEATS,
        "primary_metric": PRIMARY_METRIC,
        "primary_comparisons": 6,
        "time_blocks": EXPECTED_TIME_BLOCKS,
        "aggregation": {
            "uniqueness_includes_volatility_bin": True,
            "chronological_diagnostics_aggregate_volatility_bins": True,
            "population_matching_aggregates_volatility_bins": True,
        },
        "randomization_distribution_audit": {
            "skewness": True,
            "quantiles": True,
            "iqr_outlier_diagnostic": True,
        },
        "randomization_test_sensitivity": {
            "existing_centered_two_sided": True,
            "lower_tail": True,
            "upper_tail": True,
            "doubled_smaller_tail": True,
            "holm_adjustment": True,
            "lower_tail_tests_are_sensitivity_analysis": True,
        },
        "chronological_consistency": {
            "block_level_differences": True,
            "positive_negative_counts_are_descriptive": True,
            "inferential_sign_test_omitted_due_to_temporal_dependence": True,
        },
        "bootstrap": {
            "method": "Non-circular moving-block bootstrap",
            "block_lengths": BLOCK_LENGTHS,
            "repeats": BOOTSTRAP_REPEATS,
            "conditional_control": (
                "Uses average randomized successes across repeats."
            ),
            "joint_control": (
                "Selects one complete randomized repeat per "
                "bootstrap replicate and resamples chronological blocks."
            ),
            "seed": RANDOM_SEED,
        },
        "interpretation_limits": [
            "This audit does not establish profitability.",
            "The randomization test depends on the validity of the conditional randomization design.",
            "The 29 chronological blocks may be temporally dependent.",
            "Bootstrap intervals are sensitivity estimates, not proof of a stable trading effect.",
            "Lower-tail tests are sensitivity analyses and do not replace the original two-sided tests.",
            "Chronological block sign counts are descriptive, not independent-sample significance tests.",
        ],
        "output_rows": {
            "randomization_distributions": len(distributions),
            "randomization_tests": len(tests),
            "chronological_block_rows": len(blocks),
            "bootstrap_rows": len(bootstrap),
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

    print("=" * 90)
    print("ATLAS V19 - STATISTICAL AUDIT")
    print("=" * 90)

    actual, controls = load_inputs()

    actual, controls = validate_inputs(
        actual,
        controls,
    )

    distributions, distribution_map = (
        build_randomization_distributions(
            actual,
            controls,
        )
    )

    tests = build_randomization_tests(
        distribution_map
    )

    blocks = build_chronological_diagnostics(
        actual,
        controls,
    )

    bootstrap = build_bootstrap_sensitivity(
        actual,
        controls,
    )

    distributions.to_csv(
        OUTPUT_DISTRIBUTIONS,
        index=False,
    )

    tests.to_csv(
        OUTPUT_TESTS,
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
        distributions,
        tests,
        blocks,
        bootstrap,
    )

    print("\nOUTPUT FILES")
    print("=" * 75)

    print(OUTPUT_DISTRIBUTIONS)
    print(OUTPUT_TESTS)
    print(OUTPUT_BLOCKS)
    print(OUTPUT_BOOTSTRAP)
    print(OUTPUT_MANIFEST)

    print("\nV19 STATISTICAL AUDIT COMPLETED.")


if __name__ == "__main__":
    main()