from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data/processed/v19")

ACTUAL_FILE = (
    BASE_DIR / "validation_actual_interactions_v19.csv"
)

CONTROL_FILE = (
    BASE_DIR / "validation_random_interactions_v19.csv"
)

OUTPUT_SUMMARY = (
    BASE_DIR / "volatility_regime_summary_v19.csv"
)

OUTPUT_CHRONOLOGY = (
    BASE_DIR / "volatility_regime_chronology_v19.csv"
)

OUTPUT_CONTRIBUTION = (
    BASE_DIR / "volatility_regime_contribution_v19.csv"
)

OUTPUT_MANIFEST = (
    BASE_DIR / "volatility_regime_manifest_v19.json"
)


# ============================================================
# EXPECTED EXPERIMENT STRUCTURE
# ============================================================

EXPECTED_REPEATS = 999

EXPECTED_TIME_BLOCKS = 29

HORIZONS = [3, 6, 12]

APPROACHES = [
    "From Above",
    "From Below",
]

VOLATILITY_BINS = [0, 1, 2, 3]

PRIMARY_COLUMN = "entered_count"

GROUP_COLUMNS = [
    "horizon",
    "approach",
    "time_block",
    "volatility_bin",
]


# ============================================================
# LOAD INPUTS
# ============================================================

def load_inputs():

    print("Loading actual interaction results...")

    actual = pd.read_csv(ACTUAL_FILE)

    print("Loading randomized interaction results...")

    controls = pd.read_csv(CONTROL_FILE)

    required_actual = [
        *GROUP_COLUMNS,
        "observations",
        PRIMARY_COLUMN,
    ]

    required_controls = [
        "repeat",
        *required_actual,
    ]

    missing_actual = [
        column
        for column in required_actual
        if column not in actual.columns
    ]

    missing_controls = [
        column
        for column in required_controls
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

    print("\nVALIDATING INPUT DATA")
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

        for name, frame in [
            ("actual", actual),
            ("controls", controls),
        ]:

            values = frame[column].to_numpy(
                dtype=float
            )

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Non-finite {name} values: {column}"
                )

            if not np.all(values == np.floor(values)):
                raise ValueError(
                    f"Non-integer {name} values: {column}"
                )

            frame[column] = frame[column].astype(int)

    controls["repeat"] = pd.to_numeric(
        controls["repeat"],
        errors="raise",
    )

    repeat_values = controls["repeat"].to_numpy(
        dtype=float
    )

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

    controls["repeat"] = controls["repeat"].astype(int)

    # --------------------------------------------------------
    # CATEGORY VALIDATION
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

    expected_blocks = set(
        range(EXPECTED_TIME_BLOCKS)
    )

    if not set(actual["time_block"].unique()).issubset(
        expected_blocks
    ):
        raise ValueError(
            "Unexpected actual time blocks."
        )

    if not set(controls["time_block"].unique()).issubset(
        expected_blocks
    ):
        raise ValueError(
            "Unexpected control time blocks."
        )

    # --------------------------------------------------------
    # REPEAT IDENTIFIERS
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
    # GROUP UNIQUENESS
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

        if (frame[PRIMARY_COLUMN] < 0).any():
            raise ValueError(
                f"Negative entry counts in {name}."
            )

        if (
            frame[PRIMARY_COLUMN]
            > frame["observations"]
        ).any():

            raise ValueError(
                f"Entry counts exceed observations in {name}."
            )

    # --------------------------------------------------------
    # EXACT POPULATION MATCHING
    #
    # Match at the full aggregation level:
    # horizon, approach, time block, volatility bin.
    # --------------------------------------------------------

    print("\nChecking actual/control population matching...")

    actual_population = (
        actual[GROUP_COLUMNS + ["observations"]]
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
    print("Repeat identifiers: PASSED")
    print("Aggregation uniqueness: PASSED")
    print("Count integrity: PASSED")
    print("Exact population matching: PASSED")

    print("\nINPUT VALIDATION PASSED")

    return actual, controls


# ============================================================
# OVERALL VOLATILITY REGIME COMPARISON
# ============================================================

def build_regime_summary(actual, controls):

    print("\nBUILDING VOLATILITY REGIME SUMMARY")
    print("=" * 75)

    rows = []

    for horizon in HORIZONS:

        for approach in APPROACHES:

            for volatility_bin in VOLATILITY_BINS:

                actual_subset = actual[
                    (actual["horizon"] == horizon)
                    & (actual["approach"] == approach)
                    & (
                        actual["volatility_bin"]
                        == volatility_bin
                    )
                ]

                control_subset = controls[
                    (controls["horizon"] == horizon)
                    & (controls["approach"] == approach)
                    & (
                        controls["volatility_bin"]
                        == volatility_bin
                    )
                ]

                observations = int(
                    actual_subset["observations"].sum()
                )

                if observations == 0:
                    continue

                actual_successes = int(
                    actual_subset[PRIMARY_COLUMN].sum()
                )

                actual_rate = (
                    actual_successes / observations
                )

                random_totals = (
                    control_subset.groupby("repeat")
                    .agg(
                        successes=(PRIMARY_COLUMN, "sum"),
                        observations=("observations", "sum"),
                    )
                    .sort_index()
                )

                if len(random_totals) != EXPECTED_REPEATS:
                    raise ValueError(
                        "Incorrect repeat count in regime summary."
                    )

                if not (
                    random_totals["observations"]
                    == observations
                ).all():

                    raise ValueError(
                        "Randomized regime population mismatch."
                    )

                random_rates = (
                    random_totals["successes"]
                    / random_totals["observations"]
                ).to_numpy(dtype=float)

                random_mean = float(
                    np.mean(random_rates)
                )

                random_sd = float(
                    np.std(random_rates, ddof=1)
                )

                rows.append({

                    "horizon": horizon,

                    "approach": approach,

                    "volatility_bin": volatility_bin,

                    "observations": observations,

                    "actual_entries": actual_successes,

                    "actual_entry_rate_pct": (
                        actual_rate * 100
                    ),

                    "random_mean_entry_rate_pct": (
                        random_mean * 100
                    ),

                    "random_sd_pp": (
                        random_sd * 100
                    ),

                    "difference_pp": (
                        actual_rate - random_mean
                    ) * 100,

                    "random_q025_pct": (
                        np.quantile(random_rates, 0.025)
                        * 100
                    ),

                    "random_median_pct": (
                        np.median(random_rates)
                        * 100
                    ),

                    "random_q975_pct": (
                        np.quantile(random_rates, 0.975)
                        * 100
                    ),

                })

    result = pd.DataFrame(rows)

    result = result.sort_values(
        [
            "horizon",
            "approach",
            "volatility_bin",
        ]
    ).reset_index(drop=True)

    print(
        result.round(4).to_string(index=False)
    )

    return result


# ============================================================
# CHRONOLOGICAL ANALYSIS WITHIN VOLATILITY REGIMES
# ============================================================

def build_chronological_analysis(actual, controls):

    print("\nBUILDING VOLATILITY CHRONOLOGY")
    print("=" * 75)

    rows = []

    for horizon in HORIZONS:

        for approach in APPROACHES:

            for volatility_bin in VOLATILITY_BINS:

                actual_subset = actual[
                    (actual["horizon"] == horizon)
                    & (actual["approach"] == approach)
                    & (
                        actual["volatility_bin"]
                        == volatility_bin
                    )
                ]

                control_subset = controls[
                    (controls["horizon"] == horizon)
                    & (controls["approach"] == approach)
                    & (
                        controls["volatility_bin"]
                        == volatility_bin
                    )
                ]

                for time_block in range(
                    EXPECTED_TIME_BLOCKS
                ):

                    actual_block = actual_subset[
                        actual_subset["time_block"]
                        == time_block
                    ]

                    control_block = control_subset[
                        control_subset["time_block"]
                        == time_block
                    ]

                    observations = int(
                        actual_block["observations"].sum()
                    )

                    if observations == 0:
                        continue

                    actual_successes = int(
                        actual_block[PRIMARY_COLUMN].sum()
                    )

                    actual_rate = (
                        actual_successes / observations
                    )

                    random_totals = (
                        control_block.groupby("repeat")
                        .agg(
                            successes=(PRIMARY_COLUMN, "sum"),
                            observations=("observations", "sum"),
                        )
                        .sort_index()
                    )

                    if len(random_totals) != EXPECTED_REPEATS:
                        raise ValueError(
                            "Missing randomized block repeats."
                        )

                    if not (
                        random_totals["observations"]
                        == observations
                    ).all():

                        raise ValueError(
                            "Chronological population mismatch."
                        )

                    random_rates = (
                        random_totals["successes"]
                        / random_totals["observations"]
                    ).to_numpy(dtype=float)

                    random_mean = float(
                        np.mean(random_rates)
                    )

                    rows.append({

                        "horizon": horizon,

                        "approach": approach,

                        "volatility_bin": volatility_bin,

                        "time_block": time_block,

                        "observations": observations,

                        "actual_entries": actual_successes,

                        "actual_entry_rate_pct": (
                            actual_rate * 100
                        ),

                        "random_mean_entry_rate_pct": (
                            random_mean * 100
                        ),

                        "difference_pp": (
                            actual_rate - random_mean
                        ) * 100,

                        "negative_difference": (
                            actual_rate < random_mean
                        ),

                    })

    result = pd.DataFrame(rows)

    if result.empty:
        raise ValueError(
            "No chronological regime results generated."
        )

    print(
        "Chronological regime rows:",
        len(result),
    )

    return result


# ============================================================
# VOLATILITY CONTRIBUTION TO OVERALL DIFFERENCE
# ============================================================

def build_contribution_analysis(summary):

    print("\nBUILDING VOLATILITY CONTRIBUTION ANALYSIS")
    print("=" * 75)

    rows = []

    for horizon in HORIZONS:

        for approach in APPROACHES:

            subset = summary[
                (summary["horizon"] == horizon)
                & (summary["approach"] == approach)
            ].copy()

            if subset.empty:
                continue

            total_observations = int(
                subset["observations"].sum()
            )

            overall_actual_entries = int(
                subset["actual_entries"].sum()
            )

            overall_actual_rate = (
                overall_actual_entries
                / total_observations
            )

            # Weighted aggregate randomized rate.
            #
            # Each volatility category is weighted by
            # its actual observation population.

            subset["population_weight"] = (
                subset["observations"]
                / total_observations
            )

            subset["contribution_pp"] = (
                subset["population_weight"]
                * subset["difference_pp"]
            )

            overall_random_rate = (
                subset["population_weight"]
                * subset["random_mean_entry_rate_pct"]
            ).sum()

            overall_difference = (
                overall_actual_rate * 100
                - overall_random_rate
            )

            contribution_sum = (
                subset["contribution_pp"].sum()
            )

            if not np.isclose(
                overall_difference,
                contribution_sum,
                rtol=0,
                atol=1e-8,
            ):
                raise ValueError(
                    "Volatility contribution decomposition failed."
                )

            for _, row in subset.iterrows():

                contribution = float(
                    row["contribution_pp"]
                )

                if overall_difference != 0:

                    contribution_share = (
                        contribution / overall_difference
                    ) * 100

                else:
                    contribution_share = np.nan

                rows.append({

                    "horizon": horizon,

                    "approach": approach,

                    "volatility_bin": int(
                        row["volatility_bin"]
                    ),

                    "observations": int(
                        row["observations"]
                    ),

                    "population_weight_pct": (
                        row["population_weight"] * 100
                    ),

                    "difference_pp": (
                        row["difference_pp"]
                    ),

                    "contribution_pp": contribution,

                    "share_of_overall_difference_pct": (
                        contribution_share
                    ),

                    "overall_difference_pp": (
                        overall_difference
                    ),

                })

    result = pd.DataFrame(rows)

    print(
        result.round(4).to_string(index=False)
    )

    return result


# ============================================================
# CHRONOLOGICAL SUMMARY
# ============================================================

def print_chronological_summary(chronology):

    print("\nCHRONOLOGICAL CONSISTENCY SUMMARY")
    print("=" * 75)

    grouped = (
        chronology.groupby(
            [
                "horizon",
                "approach",
                "volatility_bin",
            ]
        )
        .agg(
            blocks=("time_block", "count"),
            negative_blocks=("negative_difference", "sum"),
            mean_block_difference_pp=("difference_pp", "mean"),
            median_block_difference_pp=("difference_pp", "median"),
        )
        .reset_index()
    )

    grouped["negative_block_pct"] = (
        grouped["negative_blocks"]
        / grouped["blocks"]
        * 100
    )

    print(
        grouped.round(4).to_string(index=False)
    )


# ============================================================
# SAVE MANIFEST
# ============================================================

def save_manifest(
    actual,
    controls,
    summary,
    chronology,
    contribution,
):

    manifest = {

        "project": "ATLAS V19",

        "stage": "Volatility regime analysis",

        "purpose": (
            "Descriptive investigation of actual-minus-random "
            "entry differences across development-frozen "
            "volatility categories."
        ),

        "inputs": {
            "actual": str(ACTUAL_FILE),
            "controls": str(CONTROL_FILE),
        },

        "randomization_repeats": EXPECTED_REPEATS,

        "time_blocks": EXPECTED_TIME_BLOCKS,

        "horizons": HORIZONS,

        "approaches": APPROACHES,

        "volatility_bins": VOLATILITY_BINS,

        "primary_metric": "entry",

        "aggregation": {

            "actual_rate": (
                "Total actual entries divided by total observations."
            ),

            "randomized_rate": (
                "Entry rate calculated separately for each "
                "randomization repeat."
            ),

            "randomized_mean": (
                "Arithmetic mean of the 999 repeat-level rates."
            ),

            "difference": (
                "Actual entry rate minus mean randomized entry rate, "
                "expressed in percentage points."
            ),

            "contribution": (
                "Volatility population weight multiplied by "
                "the volatility-specific actual-minus-random difference."
            ),

        },

        "chronology": {

            "time_block_size_candles": 1440,

            "candle_interval_minutes": 5,

            "final_block_is_shorter": True,

            "block_diagnostics_are_descriptive": True,

        },

        "validation": {

            "exact_population_matching": True,

            "repeat_identifiers_validated": True,

            "aggregation_uniqueness_validated": True,

            "count_integrity_validated": True,

        },

        "statistical_testing": False,

        "interpretation_limits": [

            "Volatility subgroup differences are descriptive.",

            "No subgroup significance tests are performed.",

            "Chronological blocks may be temporally dependent.",

            "Small volatility subgroups may have unstable estimates.",

            "Randomization validity depends on the original "
            "conditional randomization design.",

            "The analysis does not establish profitability.",

            "The analysis does not establish a tradable signal.",

        ],

        "output_rows": {

            "summary": len(summary),

            "chronology": len(chronology),

            "contribution": len(contribution),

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
        "ATLAS V19 - VOLATILITY REGIME ANALYSIS"
    )

    print("=" * 85)

    actual, controls = load_inputs()

    actual, controls = validate_inputs(
        actual,
        controls,
    )

    summary = build_regime_summary(
        actual,
        controls,
    )

    chronology = build_chronological_analysis(
        actual,
        controls,
    )

    contribution = build_contribution_analysis(
        summary
    )

    print_chronological_summary(
        chronology
    )

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    summary.to_csv(
        OUTPUT_SUMMARY,
        index=False,
    )

    chronology.to_csv(
        OUTPUT_CHRONOLOGY,
        index=False,
    )

    contribution.to_csv(
        OUTPUT_CONTRIBUTION,
        index=False,
    )

    save_manifest(
        actual,
        controls,
        summary,
        chronology,
        contribution,
    )

    print("\nOUTPUT FILES")
    print("=" * 75)

    print(OUTPUT_SUMMARY)
    print(OUTPUT_CHRONOLOGY)
    print(OUTPUT_CONTRIBUTION)
    print(OUTPUT_MANIFEST)

    print(
        "\nV19 VOLATILITY REGIME ANALYSIS COMPLETED."
    )


if __name__ == "__main__":
    main()