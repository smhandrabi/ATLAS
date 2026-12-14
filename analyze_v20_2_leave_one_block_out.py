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

V20_1_FILE = BASE_DIR / "v20_1_partial_block_overall.csv"

OUTPUT_ALL = BASE_DIR / "v20_2_leave_one_block_out_all.csv"
OUTPUT_SUMMARY = BASE_DIR / "v20_2_leave_one_block_out_summary.csv"
OUTPUT_MANIFEST = BASE_DIR / "v20_2_leave_one_block_out_manifest.json"

HORIZONS = [3, 6, 12]

APPROACHES = [
    "From Above",
    "From Below",
]

GROUP_COLUMNS = [
    "horizon",
    "approach",
    "time_block",
    "volatility_bin",
]

PRIMARY_METRIC = "entered_count"

EXPECTED_REPEATS = 999

COMPLETE_BLOCKS = list(range(28))

EXCLUDED_PARTIAL_BLOCK = 28

RANDOM_SEED = 19032


# ============================================================
# HOLM CORRECTION
# ============================================================

def holm_adjust(p_values):

    p_values = np.asarray(p_values, dtype=float)

    n = len(p_values)

    order = np.argsort(p_values)

    sorted_p = p_values[order]

    adjusted_sorted = np.empty(n, dtype=float)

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

    adjusted = np.empty(n, dtype=float)

    adjusted[order] = adjusted_sorted

    return adjusted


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
        raise ValueError("Unexpected actual horizons.")

    if set(controls["horizon"].unique()) != set(HORIZONS):
        raise ValueError("Unexpected control horizons.")

    if set(actual["approach"].unique()) != set(APPROACHES):
        raise ValueError("Unexpected actual approaches.")

    if set(controls["approach"].unique()) != set(APPROACHES):
        raise ValueError("Unexpected control approaches.")

    if not set(actual["volatility_bin"].unique()).issubset(
        {0, 1, 2, 3}
    ):
        raise ValueError("Unexpected actual volatility bins.")

    if not set(controls["volatility_bin"].unique()).issubset(
        {0, 1, 2, 3}
    ):
        raise ValueError("Unexpected control volatility bins.")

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
    print("Count integrity: PASSED")
    print("Exact population matching: PASSED")

    # --------------------------------------------------------
    # BLOCK VALIDATION
    # --------------------------------------------------------

    observed_blocks = set(
        actual["time_block"].unique()
    )

    if not set(COMPLETE_BLOCKS).issubset(observed_blocks):
        raise ValueError(
            "One or more complete blocks are missing."
        )

    if EXCLUDED_PARTIAL_BLOCK not in observed_blocks:
        raise ValueError(
            "Expected partial block 28 is missing."
        )

    print("\nBlock 28 will be excluded.")

    return actual, controls


# ============================================================
# CALCULATE ONE INTERACTION
# ============================================================

def calculate_one(
    actual,
    controls,
    horizon,
    approach,
    excluded_block,
):

    # --------------------------------------------------------
    # SELECT COMPLETE BLOCKS
    # --------------------------------------------------------

    included_blocks = [
        block
        for block in COMPLETE_BLOCKS
        if block != excluded_block
    ]

    a = actual[
        (actual["horizon"] == horizon)
        & (actual["approach"] == approach)
        & (actual["time_block"].isin(included_blocks))
    ]

    c = controls[
        (controls["horizon"] == horizon)
        & (controls["approach"] == approach)
        & (controls["time_block"].isin(included_blocks))
    ]

    # --------------------------------------------------------
    # ACTUAL POOLED RATES
    # --------------------------------------------------------

    actual_rates = {}

    random_rates = {}

    for bin_id in [2, 3]:

        a_bin = a[
            a["volatility_bin"] == bin_id
        ]

        actual_observations = int(
            a_bin["observations"].sum()
        )

        actual_successes = int(
            a_bin[PRIMARY_METRIC].sum()
        )

        if actual_observations <= 0:
            raise ValueError(
                f"Zero actual observations: "
                f"{horizon}, {approach}, bin {bin_id}"
            )

        actual_rates[bin_id] = (
            actual_successes / actual_observations
        )

        c_bin = c[
            c["volatility_bin"] == bin_id
        ]

        grouped_random = (
            c_bin.groupby("repeat")
            .agg(
                successes=(PRIMARY_METRIC, "sum"),
                observations=("observations", "sum"),
            )
            .reindex(
                range(1, EXPECTED_REPEATS + 1)
            )
        )

        if grouped_random.isna().any().any():
            raise ValueError(
                "Missing randomized repeat population."
            )

        if (grouped_random["observations"] <= 0).any():
            raise ValueError(
                "Zero randomized observations."
            )

        random_rates[bin_id] = (
            grouped_random["successes"].to_numpy()
            /
            grouped_random["observations"].to_numpy()
        )

    # --------------------------------------------------------
    # INTERACTION
    # --------------------------------------------------------

    actual_contrast = (
        actual_rates[3] - actual_rates[2]
    )

    random_contrasts = (
        random_rates[3] - random_rates[2]
    )

    random_mean = float(
        np.mean(random_contrasts)
    )

    interaction = (
        actual_contrast - random_mean
    )

    # --------------------------------------------------------
    # RANDOMIZATION TEST
    # --------------------------------------------------------

    random_distances = np.abs(
        random_contrasts - random_mean
    )

    observed_distance = abs(interaction)

    two_sided_p = (
        1 + np.sum(
            random_distances >= observed_distance
        )
    ) / (
        EXPECTED_REPEATS + 1
    )

    lower_tail_p = (
        1 + np.sum(
            random_contrasts <= actual_contrast
        )
    ) / (
        EXPECTED_REPEATS + 1
    )

    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    return {

        "horizon": horizon,

        "approach": approach,

        "excluded_block": excluded_block,

        "included_blocks": len(included_blocks),

        "bin2_observations": int(
            a[
                a["volatility_bin"] == 2
            ]["observations"].sum()
        ),

        "bin3_observations": int(
            a[
                a["volatility_bin"] == 3
            ]["observations"].sum()
        ),

        "bin2_difference_pp": (
            actual_rates[2]
            - random_rates[2].mean()
        ) * 100,

        "bin3_difference_pp": (
            actual_rates[3]
            - random_rates[3].mean()
        ) * 100,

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


# ============================================================
# RUN ALL LEAVE-ONE-BLOCK-OUT ANALYSES
# ============================================================

def run_analysis(actual, controls):

    print("\nLEAVE-ONE-BLOCK-OUT ANALYSIS")
    print("=" * 75)

    rows = []

    total = len(COMPLETE_BLOCKS)

    for index, excluded_block in enumerate(
        COMPLETE_BLOCKS,
        start=1,
    ):

        print(
            f"Analysis {index}/{total}: "
            f"excluding block {excluded_block}"
        )

        current_rows = []

        for horizon in HORIZONS:

            for approach in APPROACHES:

                result = calculate_one(
                    actual,
                    controls,
                    horizon,
                    approach,
                    excluded_block,
                )

                current_rows.append(result)

        # Holm correction across the six comparisons
        # within this leave-one-block-out analysis.

        p_values = [
            row["randomization_two_sided_p"]
            for row in current_rows
        ]

        adjusted = holm_adjust(p_values)

        lower_p_values = [
            row["randomization_lower_tail_p"]
            for row in current_rows
        ]

        adjusted_lower = holm_adjust(
            lower_p_values
        )

        for i, row in enumerate(current_rows):

            row["holm_two_sided_p"] = float(
                adjusted[i]
            )

            row["holm_lower_tail_p"] = float(
                adjusted_lower[i]
            )

            rows.append(row)

    result = pd.DataFrame(rows)

    expected_rows = (
        len(COMPLETE_BLOCKS)
        * len(HORIZONS)
        * len(APPROACHES)
    )

    if len(result) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} results, "
            f"received {len(result)}."
        )

    print("\nALL LEAVE-ONE-BLOCK-OUT RESULTS")

    print(
        result.round(4).to_string(index=False)
    )

    return result


# ============================================================
# BASELINE V20.1 COMPARISON
# ============================================================

def compare_baseline(result):

    print("\nCOMPARISON WITH V20.1 BASELINE")
    print("=" * 75)

    if not V20_1_FILE.exists():
        raise FileNotFoundError(
            f"Missing V20.1 baseline: {V20_1_FILE}"
        )

    baseline = pd.read_csv(V20_1_FILE)

    required = [
        "horizon",
        "approach",
        "interaction_difference_pp",
        "randomization_two_sided_p",
        "holm_two_sided_p",
    ]

    for column in required:

        if column not in baseline.columns:
            raise ValueError(
                f"Missing baseline column: {column}"
            )

    baseline = baseline[
        required
    ].copy()

    baseline = baseline.rename(
        columns={
            "interaction_difference_pp":
                "v20_1_interaction_pp",

            "randomization_two_sided_p":
                "v20_1_two_sided_p",

            "holm_two_sided_p":
                "v20_1_holm_p",
        }
    )

    comparison = result.merge(
        baseline,
        on=["horizon", "approach"],
        validate="many_to_one",
    )

    comparison["interaction_change_from_baseline_pp"] = (
        comparison["interaction_difference_pp"]
        - comparison["v20_1_interaction_pp"]
    )

    print(
        comparison[
            [
                "horizon",
                "approach",
                "excluded_block",
                "interaction_difference_pp",
                "interaction_change_from_baseline_pp",
                "randomization_two_sided_p",
                "holm_two_sided_p",
            ]
        ].round(4).to_string(index=False)
    )

    return comparison


# ============================================================
# SUMMARY
# ============================================================

def create_summary(result):

    print("\nLEAVE-ONE-BLOCK-OUT SUMMARY")
    print("=" * 75)

    rows = []

    for (horizon, approach), group in result.groupby(
        ["horizon", "approach"]
    ):

        effects = group[
            "interaction_difference_pp"
        ].to_numpy()

        p_values = group[
            "randomization_two_sided_p"
        ].to_numpy()

        holm_values = group[
            "holm_two_sided_p"
        ].to_numpy()

        rows.append({

            "horizon": horizon,

            "approach": approach,

            "analyses": len(group),

            "minimum_interaction_pp": (
                float(np.min(effects))
            ),

            "maximum_interaction_pp": (
                float(np.max(effects))
            ),

            "mean_interaction_pp": (
                float(np.mean(effects))
            ),

            "median_interaction_pp": (
                float(np.median(effects))
            ),

            "negative_interaction_analyses": int(
                np.sum(effects < 0)
            ),

            "positive_interaction_analyses": int(
                np.sum(effects > 0)
            ),

            "minimum_two_sided_p": (
                float(np.min(p_values))
            ),

            "maximum_two_sided_p": (
                float(np.max(p_values))
            ),

            "minimum_holm_p": (
                float(np.min(holm_values))
            ),

            "maximum_holm_p": (
                float(np.max(holm_values))
            ),

            "holm_significant_analyses": int(
                np.sum(holm_values < 0.05)
            ),

            "all_interactions_negative": bool(
                np.all(effects < 0)
            ),

            "all_holm_p_below_005": bool(
                np.all(holm_values < 0.05)
            ),

        })

    summary = pd.DataFrame(rows)

    print(
        summary.round(4).to_string(index=False)
    )

    # --------------------------------------------------------
    # MAIN FINDING
    # --------------------------------------------------------

    primary = summary[
        (summary["horizon"] == 12)
        & (summary["approach"] == "From Above")
    ]

    if len(primary) != 1:
        raise ValueError(
            "Could not identify primary comparison."
        )

    primary = primary.iloc[0]

    print("\nPRIMARY RESULT: 12 CANDLES FROM ABOVE")
    print("-" * 75)

    print(
        "Negative interaction in:",
        f"{int(primary['negative_interaction_analyses'])}/28 analyses",
    )

    print(
        "Positive interaction in:",
        f"{int(primary['positive_interaction_analyses'])}/28 analyses",
    )

    print(
        "Minimum interaction:",
        round(primary["minimum_interaction_pp"], 4),
        "pp",
    )

    print(
        "Maximum interaction:",
        round(primary["maximum_interaction_pp"], 4),
        "pp",
    )

    print(
        "Minimum Holm p-value:",
        round(primary["minimum_holm_p"], 4),
    )

    print(
        "Maximum Holm p-value:",
        round(primary["maximum_holm_p"], 4),
    )

    print(
        "Holm-significant analyses:",
        int(primary["holm_significant_analyses"]),
        "/ 28",
    )

    return summary


# ============================================================
# SAVE MANIFEST
# ============================================================

def save_manifest(result, summary):

    primary = summary[
        (summary["horizon"] == 12)
        & (summary["approach"] == "From Above")
    ].iloc[0]

    manifest = {

        "project": "ATLAS",

        "version": "V20.2",

        "analysis": "Leave-one-block-out influence analysis",

        "source_version": "V19",

        "source_files": {

            "actual": str(ACTUAL_FILE),

            "controls": str(CONTROL_FILE),

            "baseline": str(V20_1_FILE),

        },

        "randomization_repeats": EXPECTED_REPEATS,

        "complete_blocks": len(COMPLETE_BLOCKS),

        "excluded_partial_block": EXCLUDED_PARTIAL_BLOCK,

        "leave_one_block_out_analyses": len(COMPLETE_BLOCKS),

        "comparisons_per_analysis": 6,

        "total_result_rows": len(result),

        "primary_comparison": {

            "horizon": 12,

            "approach": "From Above",

            "negative_interaction_analyses": int(
                primary["negative_interaction_analyses"]
            ),

            "positive_interaction_analyses": int(
                primary["positive_interaction_analyses"]
            ),

            "minimum_interaction_pp": float(
                primary["minimum_interaction_pp"]
            ),

            "maximum_interaction_pp": float(
                primary["maximum_interaction_pp"]
            ),

            "minimum_holm_p": float(
                primary["minimum_holm_p"]
            ),

            "maximum_holm_p": float(
                primary["maximum_holm_p"]
            ),

            "holm_significant_analyses": int(
                primary["holm_significant_analyses"]
            ),

        },

        "multiple_testing": {

            "method": "Holm correction",

            "family": (
                "Six comparisons within each "
                "leave-one-block-out analysis."
            ),

        },

        "limitations": [

            "The 28 leave-one-block-out analyses overlap heavily.",

            "They are not independent replications.",

            "The analysis measures sensitivity to individual blocks.",

            "It does not resolve all chronological dependence.",

            "It does not establish causality.",

            "It does not establish profitability.",

        ],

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
        "ATLAS V20.2 - LEAVE-ONE-BLOCK-OUT INFLUENCE ANALYSIS"
    )

    print("=" * 85)

    actual, controls = load_data()

    actual, controls = validate_data(
        actual,
        controls,
    )

    result = run_analysis(
        actual,
        controls,
    )

    comparison = compare_baseline(
        result,
    )

    summary = create_summary(
        result,
    )

    result.to_csv(
        OUTPUT_ALL,
        index=False,
    )

    summary.to_csv(
        OUTPUT_SUMMARY,
        index=False,
    )

    save_manifest(
        result,
        summary,
    )

    print("\nOUTPUT FILES")
    print("=" * 75)

    print(OUTPUT_ALL)
    print(OUTPUT_SUMMARY)
    print(OUTPUT_MANIFEST)

    print(
        "\nV20.2 LEAVE-ONE-BLOCK-OUT ANALYSIS COMPLETED."
    )


if __name__ == "__main__":
    main()