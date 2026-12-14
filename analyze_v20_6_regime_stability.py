from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data/processed/v19")

INPUT_FILE = BASE_DIR / "v20_5_regime_blocks.csv"

OUTPUT_LOO = BASE_DIR / "v20_6_regime_leave_one_out.csv"
OUTPUT_SUMMARY = BASE_DIR / "v20_6_regime_stability_summary.csv"
OUTPUT_MANIFEST = BASE_DIR / "v20_6_regime_stability_manifest.json"

EXPECTED_BLOCKS = 28
EXPECTED_REGIME_BLOCKS = 7

EXPECTED_REGIMES = [
    "Q1_Low",
    "Q2_Lower_Middle",
    "Q3_Upper_Middle",
    "Q4_High",
]

TOLERANCE = 1e-7


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLOADING V20.5 REGIME BLOCK DATA")
    print("=" * 75)

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"V20.5 input file not found: {INPUT_FILE}"
        )

    data = pd.read_csv(INPUT_FILE)

    print("Input rows:", len(data))

    required_columns = [

        "time_block",
        "mean_atr",
        "atr_regime",

        "total_observations",

        "bin2_entry_observations",
        "bin3_entry_observations",

        "bin2_difference_pp",
        "bin3_difference_pp",

        "bin2_actual_entry_pct",
        "bin3_actual_entry_pct",

        "bin2_random_entry_pct",
        "bin3_random_entry_pct",

        "bin2_weighted_contribution_pp",
        "bin3_weighted_contribution_pp",

        "interaction_contribution_pp",

    ]

    for column in required_columns:

        if column not in data.columns:

            raise ValueError(
                f"Missing V20.5 column: {column}"
            )

    print("Required columns: PASSED")

    return data


# ============================================================
# VALIDATE INPUT
# ============================================================

def validate_data(data):

    print("\nVALIDATING V20.5 DATA")
    print("=" * 75)

    data = data.copy()

    # --------------------------------------------------------
    # BLOCK IDENTIFIERS
    # --------------------------------------------------------

    block_values = pd.to_numeric(
        data["time_block"],
        errors="raise",
    ).to_numpy(dtype=float)

    if not np.isfinite(block_values).all():

        raise ValueError(
            "Non-finite block identifiers."
        )

    if not np.all(
        block_values == np.floor(block_values)
    ):

        raise ValueError(
            "Non-integer block identifiers."
        )

    data["time_block"] = block_values.astype(int)

    expected_blocks = set(range(EXPECTED_BLOCKS))

    if set(data["time_block"]) != expected_blocks:

        raise ValueError(
            "Unexpected chronological block population."
        )

    if data["time_block"].duplicated().any():

        raise ValueError(
            "Duplicate chronological blocks."
        )

    # --------------------------------------------------------
    # NUMERIC VALIDATION
    # --------------------------------------------------------

    numeric_columns = [

        "mean_atr",

        "total_observations",

        "bin2_entry_observations",
        "bin3_entry_observations",

        "bin2_difference_pp",
        "bin3_difference_pp",

        "bin2_actual_entry_pct",
        "bin3_actual_entry_pct",

        "bin2_random_entry_pct",
        "bin3_random_entry_pct",

        "bin2_weighted_contribution_pp",
        "bin3_weighted_contribution_pp",

        "interaction_contribution_pp",

    ]

    for column in numeric_columns:

        data[column] = pd.to_numeric(
            data[column],
            errors="raise",
        )

        values = data[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():

            raise ValueError(
                f"Non-finite values in {column}."
            )

    # --------------------------------------------------------
    # REGIME VALIDATION
    # --------------------------------------------------------

    observed_regimes = set(
        data["atr_regime"].astype(str)
    )

    if observed_regimes != set(EXPECTED_REGIMES):

        raise ValueError(
            "Unexpected ATR regime population."
        )

    regime_counts = data.groupby(
        "atr_regime"
    ).size()

    for regime in EXPECTED_REGIMES:

        count = int(regime_counts.get(regime, 0))

        if count != EXPECTED_REGIME_BLOCKS:

            raise ValueError(
                f"{regime} contains {count} blocks; "
                f"expected {EXPECTED_REGIME_BLOCKS}."
            )

    # --------------------------------------------------------
    # POPULATION VALIDATION
    # --------------------------------------------------------

    if (data["total_observations"] <= 0).any():

        raise ValueError(
            "Non-positive total observation population."
        )

    for column in [

        "bin2_entry_observations",
        "bin3_entry_observations",

    ]:

        if (data[column] <= 0).any():

            raise ValueError(
                f"Non-positive comparison population in {column}."
            )

    if (data["mean_atr"] <= 0).any():

        raise ValueError(
            "Non-positive mean ATR."
        )

    # --------------------------------------------------------
    # ENTRY DIFFERENCE VALIDATION
    # --------------------------------------------------------

    expected_bin2 = (

        data["bin2_actual_entry_pct"]

        - data["bin2_random_entry_pct"]

    )

    expected_bin3 = (

        data["bin3_actual_entry_pct"]

        - data["bin3_random_entry_pct"]

    )

    if not np.allclose(
        expected_bin2,
        data["bin2_difference_pp"],
        atol=TOLERANCE,
        rtol=0,
    ):

        raise ValueError(
            "Bin 2 difference does not reconcile."
        )

    if not np.allclose(
        expected_bin3,
        data["bin3_difference_pp"],
        atol=TOLERANCE,
        rtol=0,
    ):

        raise ValueError(
            "Bin 3 difference does not reconcile."
        )

    # --------------------------------------------------------
    # CONTRIBUTION VALIDATION
    # --------------------------------------------------------

    expected_contribution = (

        data["bin3_weighted_contribution_pp"]

        - data["bin2_weighted_contribution_pp"]

    )

    if not np.allclose(
        expected_contribution,
        data["interaction_contribution_pp"],
        atol=TOLERANCE,
        rtol=0,
    ):

        raise ValueError(
            "Interaction contribution does not reconcile."
        )

    data = data.sort_values(
        "time_block"
    ).reset_index(drop=True)

    print("Block identifiers: PASSED")
    print("Numeric validation: PASSED")
    print("Regime assignment validation: PASSED")
    print("Regime population validation: PASSED")
    print("Observation population validation: PASSED")
    print("Entry difference validation: PASSED")
    print("Contribution validation: PASSED")

    print("\nV20.5 input validation: PASSED")

    return data


# ============================================================
# CALCULATE WEIGHTED INTERACTION
# ============================================================

def calculate_interaction(subset):

    bin2_difference = np.average(

        subset["bin2_difference_pp"],

        weights=subset["bin2_entry_observations"],

    )

    bin3_difference = np.average(

        subset["bin3_difference_pp"],

        weights=subset["bin3_entry_observations"],

    )

    interaction = (
        bin3_difference - bin2_difference
    )

    return {

        "bin2_difference_pp": float(
            bin2_difference
        ),

        "bin3_difference_pp": float(
            bin3_difference
        ),

        "interaction_pp": float(
            interaction
        ),

        "bin2_observations": int(
            subset["bin2_entry_observations"].sum()
        ),

        "bin3_observations": int(
            subset["bin3_entry_observations"].sum()
        ),

        "blocks": len(subset),

    }


# ============================================================
# FULL REGIME BASELINES
# ============================================================

def calculate_baselines(data):

    print("\nCALCULATING FULL REGIME BASELINES")
    print("=" * 75)

    baselines = {}

    for regime in EXPECTED_REGIMES:

        subset = data[
            data["atr_regime"] == regime
        ].copy()

        result = calculate_interaction(
            subset
        )

        baselines[regime] = result

        print(
            f"{regime}: "
            f"{result['interaction_pp']:+.6f} pp"
        )

    return baselines


# ============================================================
# LEAVE-ONE-BLOCK-OUT ANALYSIS
# ============================================================

def calculate_leave_one_out(data, baselines):

    print("\nRUNNING LEAVE-ONE-BLOCK-OUT ANALYSIS")
    print("=" * 75)

    rows = []

    for regime in EXPECTED_REGIMES:

        regime_data = data[
            data["atr_regime"] == regime
        ].copy()

        baseline = baselines[regime]

        baseline_interaction = (
            baseline["interaction_pp"]
        )

        for excluded_block in regime_data[
            "time_block"
        ].tolist():

            remaining = regime_data[
                regime_data["time_block"] != excluded_block
            ].copy()

            result = calculate_interaction(
                remaining
            )

            interaction = result["interaction_pp"]

            change = (
                interaction - baseline_interaction
            )

            direction_changed = (

                np.sign(interaction)
                != np.sign(baseline_interaction)

                if abs(interaction) > TOLERANCE
                and abs(baseline_interaction) > TOLERANCE

                else False

            )

            rows.append({

                "atr_regime": regime,

                "excluded_block": int(
                    excluded_block
                ),

                "baseline_interaction_pp": (
                    baseline_interaction
                ),

                "loo_bin2_difference_pp": (
                    result["bin2_difference_pp"]
                ),

                "loo_bin3_difference_pp": (
                    result["bin3_difference_pp"]
                ),

                "loo_interaction_pp": interaction,

                "interaction_change_pp": change,

                "absolute_interaction_change_pp": abs(
                    change
                ),

                "direction_changed": bool(
                    direction_changed
                ),

                "remaining_blocks": result["blocks"],

                "remaining_bin2_observations": (
                    result["bin2_observations"]
                ),

                "remaining_bin3_observations": (
                    result["bin3_observations"]
                ),

            })

    loo = pd.DataFrame(rows)

    expected_rows = (
        EXPECTED_BLOCKS
    )

    if len(loo) != expected_rows:

        raise ValueError(
            "Unexpected leave-one-out result population."
        )

    if loo["excluded_block"].duplicated().any():

        raise ValueError(
            "Duplicate leave-one-out exclusions."
        )

    print("Leave-one-out rows:", len(loo))
    print("Expected rows:", expected_rows)
    print("Leave-one-out population: PASSED")

    return loo


# ============================================================
# REGIME STABILITY SUMMARY
# ============================================================

def calculate_stability_summary(
    data,
    loo,
    baselines,
):

    print("\nCALCULATING REGIME STABILITY SUMMARY")
    print("=" * 75)

    rows = []

    for regime in EXPECTED_REGIMES:

        subset = loo[
            loo["atr_regime"] == regime
        ].copy()

        baseline = baselines[regime]

        values = subset[
            "loo_interaction_pp"
        ].to_numpy(dtype=float)

        negative_count = int(
            (values < -TOLERANCE).sum()
        )

        positive_count = int(
            (values > TOLERANCE).sum()
        )

        zero_count = int(
            (
                np.abs(values) <= TOLERANCE
            ).sum()
        )

        maximum_change_index = (
            subset[
                "absolute_interaction_change_pp"
            ].idxmax()
        )

        maximum_change_row = subset.loc[
            maximum_change_index
        ]

        sign_flips = int(
            subset["direction_changed"].sum()
        )

        rows.append({

            "atr_regime": regime,

            "blocks": EXPECTED_REGIME_BLOCKS,

            "baseline_interaction_pp": (
                baseline["interaction_pp"]
            ),

            "baseline_bin2_difference_pp": (
                baseline["bin2_difference_pp"]
            ),

            "baseline_bin3_difference_pp": (
                baseline["bin3_difference_pp"]
            ),

            "loo_negative_count": negative_count,

            "loo_positive_count": positive_count,

            "loo_zero_count": zero_count,

            "loo_negative_pct": (
                negative_count
                / len(subset)
                * 100
            ),

            "loo_mean_interaction_pp": float(
                np.mean(values)
            ),

            "loo_median_interaction_pp": float(
                np.median(values)
            ),

            "loo_min_interaction_pp": float(
                np.min(values)
            ),

            "loo_max_interaction_pp": float(
                np.max(values)
            ),

            "sign_flips": sign_flips,

            "maximum_absolute_change_pp": float(
                maximum_change_row[
                    "absolute_interaction_change_pp"
                ]
            ),

            "most_influential_excluded_block": int(
                maximum_change_row[
                    "excluded_block"
                ]
            ),

            "direction_stable": bool(
                sign_flips == 0
            ),

            "loo_direction_consistent": bool(
                negative_count == len(subset)
                or positive_count == len(subset)
            ),

        })

    summary = pd.DataFrame(rows)

    print(
        summary.round(4).to_string(index=False)
    )

    return summary


# ============================================================
# FINAL VALIDATION
# ============================================================

def validate_results(
    data,
    loo,
    summary,
    baselines,
):

    print("\nVALIDATING V20.6 RESULTS")
    print("=" * 75)

    # --------------------------------------------------------
    # LEAVE-ONE-OUT COUNTS
    # --------------------------------------------------------

    for regime in EXPECTED_REGIMES:

        subset = loo[
            loo["atr_regime"] == regime
        ]

        if len(subset) != EXPECTED_REGIME_BLOCKS:

            raise ValueError(
                f"Incorrect LOO count for {regime}."
            )

        if subset["excluded_block"].nunique() != (
            EXPECTED_REGIME_BLOCKS
        ):

            raise ValueError(
                f"Duplicate or missing exclusions in {regime}."
            )

    # --------------------------------------------------------
    # BASELINE RECONCILIATION
    # --------------------------------------------------------

    for regime in EXPECTED_REGIMES:

        subset = data[
            data["atr_regime"] == regime
        ]

        reconstructed = calculate_interaction(
            subset
        )

        if not np.isclose(
            reconstructed["interaction_pp"],
            baselines[regime]["interaction_pp"],
            atol=TOLERANCE,
            rtol=0,
        ):

            raise ValueError(
                f"Baseline interaction mismatch in {regime}."
            )

    # --------------------------------------------------------
    # SUMMARY RECONCILIATION
    # --------------------------------------------------------

    if len(summary) != len(EXPECTED_REGIMES):

        raise ValueError(
            "Unexpected regime summary population."
        )

    print("Leave-one-out exclusion counts: PASSED")
    print("Baseline reconciliation: PASSED")
    print("Regime summary validation: PASSED")


# ============================================================
# SAVE MANIFEST
# ============================================================

def save_manifest(
    data,
    loo,
    summary,
):

    manifest = {

        "project": "ATLAS",

        "version": "V20.6",

        "analysis": (
            "Leave-one-block-out volatility regime stability analysis"
        ),

        "input_file": str(INPUT_FILE),

        "expected_blocks": EXPECTED_BLOCKS,

        "expected_regimes": EXPECTED_REGIMES,

        "blocks_per_regime": EXPECTED_REGIME_BLOCKS,

        "leave_one_out_rows": len(loo),

        "regime_count": len(summary),

        "method": {

            "description": (
                "For each ATR regime, remove one chronological "
                "block at a time and recalculate the observation-"
                "weighted bin 3 minus bin 2 actual-random interaction."
            ),

            "bin2_weight": "bin2_entry_observations",

            "bin3_weight": "bin3_entry_observations",

            "interaction_formula": (
                "weighted_bin3_difference - weighted_bin2_difference"
            ),

        },

        "regime_stability": summary.to_dict(
            orient="records"
        ),

        "limitations": [

            "This is a descriptive sensitivity analysis.",

            "Leave-one-block-out results are overlapping analyses.",

            "The seven blocks within each regime are not independent replications.",

            "No inferential significance tests are performed.",

            "ATR regimes were assigned using the full V20.4 validation-period block means.",

            "Removing one block changes the observation weights and population.",

            "The analysis does not establish causality.",

            "The analysis does not establish profitability.",

            "The analysis does not establish a tradable predictive relationship.",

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
        "ATLAS V20.6 - LEAVE-ONE-BLOCK-OUT REGIME STABILITY"
    )

    print("=" * 85)

    data = load_data()

    data = validate_data(
        data
    )

    baselines = calculate_baselines(
        data
    )

    loo = calculate_leave_one_out(
        data,
        baselines,
    )

    summary = calculate_stability_summary(
        data,
        loo,
        baselines,
    )

    validate_results(
        data,
        loo,
        summary,
        baselines,
    )

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    loo.to_csv(
        OUTPUT_LOO,
        index=False,
    )

    summary.to_csv(
        OUTPUT_SUMMARY,
        index=False,
    )

    save_manifest(
        data,
        loo,
        summary,
    )

    print("\nOUTPUT FILES")
    print("=" * 75)

    print(OUTPUT_LOO)
    print(OUTPUT_SUMMARY)
    print(OUTPUT_MANIFEST)

    print("\nV20.6 COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()