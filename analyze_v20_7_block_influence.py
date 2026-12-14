from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data/processed/v19")

BLOCKS_FILE = BASE_DIR / "v20_5_regime_blocks.csv"
LOO_FILE = BASE_DIR / "v20_6_regime_leave_one_out.csv"

OUTPUT_BLOCKS = BASE_DIR / "v20_7_block_influence.csv"
OUTPUT_SUMMARY = BASE_DIR / "v20_7_regime_influence_summary.csv"
OUTPUT_MANIFEST = BASE_DIR / "v20_7_block_influence_manifest.json"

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

    print("\nLOADING V20.5 AND V20.6 DATA")
    print("=" * 75)

    for file_path in [BLOCKS_FILE, LOO_FILE]:

        if not file_path.exists():

            raise FileNotFoundError(
                f"Required input file not found: {file_path}"
            )

    blocks = pd.read_csv(BLOCKS_FILE)
    loo = pd.read_csv(LOO_FILE)

    print("V20.5 block rows:", len(blocks))
    print("V20.6 leave-one-out rows:", len(loo))

    required_block_columns = [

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

    required_loo_columns = [

        "atr_regime",
        "excluded_block",

        "baseline_interaction_pp",
        "loo_interaction_pp",

        "interaction_change_pp",
        "absolute_interaction_change_pp",

        "direction_changed",

    ]

    for column in required_block_columns:

        if column not in blocks.columns:

            raise ValueError(
                f"Missing V20.5 column: {column}"
            )

    for column in required_loo_columns:

        if column not in loo.columns:

            raise ValueError(
                f"Missing V20.6 column: {column}"
            )

    print("Required V20.5 columns: PASSED")
    print("Required V20.6 columns: PASSED")

    return blocks, loo


# ============================================================
# VALIDATE BLOCK DATA
# ============================================================

def validate_blocks(data):

    print("\nVALIDATING V20.5 BLOCK DATA")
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

    if set(data["time_block"]) != set(
        range(EXPECTED_BLOCKS)
    ):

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

    if set(data["atr_regime"].astype(str)) != set(
        EXPECTED_REGIMES
    ):

        raise ValueError(
            "Unexpected ATR regime population."
        )

    regime_counts = data.groupby(
        "atr_regime"
    ).size()

    for regime in EXPECTED_REGIMES:

        if int(regime_counts.get(regime, 0)) != (
            EXPECTED_REGIME_BLOCKS
        ):

            raise ValueError(
                f"Incorrect block count in {regime}."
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
                f"Non-positive observations in {column}."
            )

    if (data["mean_atr"] <= 0).any():

        raise ValueError(
            "Non-positive mean ATR."
        )

    # --------------------------------------------------------
    # DIFFERENCE VALIDATION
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
            "Bin 2 differences do not reconcile."
        )

    if not np.allclose(
        expected_bin3,
        data["bin3_difference_pp"],
        atol=TOLERANCE,
        rtol=0,
    ):

        raise ValueError(
            "Bin 3 differences do not reconcile."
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
            "Interaction contributions do not reconcile."
        )

    data = data.sort_values(
        "time_block"
    ).reset_index(drop=True)

    print("Block identifiers: PASSED")
    print("Numeric validation: PASSED")
    print("Regime validation: PASSED")
    print("Population validation: PASSED")
    print("Difference validation: PASSED")
    print("Contribution validation: PASSED")

    return data


# ============================================================
# VALIDATE LEAVE-ONE-OUT DATA
# ============================================================

def validate_loo(loo, blocks):

    print("\nVALIDATING V20.6 LEAVE-ONE-OUT DATA")
    print("=" * 75)

    loo = loo.copy()

    loo["excluded_block"] = pd.to_numeric(
        loo["excluded_block"],
        errors="raise",
    )

    loo["excluded_block"] = loo[
        "excluded_block"
    ].astype(int)

    numeric_columns = [

        "baseline_interaction_pp",
        "loo_interaction_pp",
        "interaction_change_pp",
        "absolute_interaction_change_pp",

    ]

    for column in numeric_columns:

        loo[column] = pd.to_numeric(
            loo[column],
            errors="raise",
        )

        if not np.isfinite(
            loo[column].to_numpy(dtype=float)
        ).all():

            raise ValueError(
                f"Non-finite V20.6 values in {column}."
            )

    if len(loo) != EXPECTED_BLOCKS:

        raise ValueError(
            "Unexpected V20.6 row population."
        )

    if loo.duplicated(
        subset=["atr_regime", "excluded_block"]
    ).any():

        raise ValueError(
            "Duplicate V20.6 exclusion records."
        )

    for regime in EXPECTED_REGIMES:

        subset = loo[
            loo["atr_regime"] == regime
        ]

        expected_ids = set(
            blocks.loc[
                blocks["atr_regime"] == regime,
                "time_block",
            ]
        )

        observed_ids = set(
            subset["excluded_block"]
        )

        if observed_ids != expected_ids:

            raise ValueError(
                f"V20.6 exclusion population mismatch: {regime}"
            )

    expected_change = (

        loo["loo_interaction_pp"]
        - loo["baseline_interaction_pp"]

    )

    if not np.allclose(
        expected_change,
        loo["interaction_change_pp"],
        atol=TOLERANCE,
        rtol=0,
    ):

        raise ValueError(
            "V20.6 interaction changes do not reconcile."
        )

    expected_absolute = np.abs(
        loo["interaction_change_pp"]
    )

    if not np.allclose(
        expected_absolute,
        loo["absolute_interaction_change_pp"],
        atol=TOLERANCE,
        rtol=0,
    ):

        raise ValueError(
            "V20.6 absolute changes do not reconcile."
        )

    print("V20.6 row population: PASSED")
    print("Exclusion identifiers: PASSED")
    print("Interaction change reconciliation: PASSED")
    print("Absolute change reconciliation: PASSED")

    return loo


# ============================================================
# BUILD BLOCK INFLUENCE TABLE
# ============================================================

def build_block_influence(blocks, loo):

    print("\nBUILDING BLOCK INFLUENCE TABLE")
    print("=" * 75)

    # --------------------------------------------------------
    # MATCH EACH BLOCK TO ITS LOO EXCLUSION
    # --------------------------------------------------------

    influence = loo.rename(
        columns={
            "excluded_block": "time_block",
        }
    ).copy()

    columns_to_keep = [

        "atr_regime",
        "time_block",

        "baseline_interaction_pp",
        "loo_interaction_pp",

        "interaction_change_pp",
        "absolute_interaction_change_pp",

        "direction_changed",

    ]

    influence = influence[
        columns_to_keep
    ]

    result = blocks.merge(
        influence,
        on=["atr_regime", "time_block"],
        how="left",
        validate="one_to_one",
    )

    if result["loo_interaction_pp"].isna().any():

        raise ValueError(
            "Some blocks could not be matched to V20.6."
        )

    # --------------------------------------------------------
    # OBSERVATION CONCENTRATION
    # --------------------------------------------------------

    result["comparison_observations"] = (

        result["bin2_entry_observations"]
        + result["bin3_entry_observations"]

    )

    result["bin2_observation_share_pct"] = (

        result["bin2_entry_observations"]
        / result["comparison_observations"]
        * 100

    )

    result["bin3_observation_share_pct"] = (

        result["bin3_entry_observations"]
        / result["comparison_observations"]
        * 100

    )

    result["bin3_to_bin2_observation_ratio"] = (

        result["bin3_entry_observations"]
        / result["bin2_entry_observations"]

    )

    # --------------------------------------------------------
    # DIFFERENCE EXTREMENESS
    # --------------------------------------------------------

    result["absolute_bin2_difference_pp"] = np.abs(
        result["bin2_difference_pp"]
    )

    result["absolute_bin3_difference_pp"] = np.abs(
        result["bin3_difference_pp"]
    )

    result["absolute_bin_difference_gap_pp"] = np.abs(

        result["bin3_difference_pp"]
        - result["bin2_difference_pp"]

    )

    # --------------------------------------------------------
    # CONTRIBUTION MAGNITUDE
    # --------------------------------------------------------

    result["absolute_interaction_contribution_pp"] = np.abs(
        result["interaction_contribution_pp"]
    )

    # --------------------------------------------------------
    # WITHIN-REGIME RANKINGS
    # --------------------------------------------------------

    ranking_columns = {

        "comparison_observations": (
            "observation_population_rank"
        ),

        "bin2_observation_share_pct": (
            "bin2_share_rank"
        ),

        "bin3_observation_share_pct": (
            "bin3_share_rank"
        ),

        "absolute_bin2_difference_pp": (
            "bin2_difference_extremeness_rank"
        ),

        "absolute_bin3_difference_pp": (
            "bin3_difference_extremeness_rank"
        ),

        "absolute_bin_difference_gap_pp": (
            "difference_gap_rank"
        ),

        "absolute_interaction_contribution_pp": (
            "contribution_magnitude_rank"
        ),

        "absolute_interaction_change_pp": (
            "loo_influence_rank"
        ),

    }

    for source_column, rank_column in ranking_columns.items():

        result[rank_column] = result.groupby(
            "atr_regime"
        )[source_column].rank(
            method="min",
            ascending=False,
        ).astype(int)

    # --------------------------------------------------------
    # IDENTIFY MOST INFLUENTIAL BLOCK
    # --------------------------------------------------------

    result["most_influential_block"] = (

        result["loo_influence_rank"] == 1

    )

    result = result.sort_values(
        ["atr_regime", "loo_influence_rank", "time_block"]
    ).reset_index(drop=True)

    print("Block influence matching: PASSED")
    print("Observation concentration calculations: PASSED")
    print("Difference extremeness calculations: PASSED")
    print("Contribution calculations: PASSED")
    print("Within-regime rankings: PASSED")

    return result


# ============================================================
# REGIME-LEVEL INFLUENCE SUMMARY
# ============================================================

def build_regime_summary(result):

    print("\nBUILDING REGIME INFLUENCE SUMMARY")
    print("=" * 75)

    rows = []

    for regime in EXPECTED_REGIMES:

        subset = result[
            result["atr_regime"] == regime
        ].copy()

        influential = subset[
            subset["most_influential_block"]
        ]

        if len(influential) != 1:

            raise ValueError(
                f"Expected exactly one influential block in {regime}."
            )

        block = influential.iloc[0]

        other_blocks = subset[
            subset["time_block"] != block["time_block"]
        ]

        # ----------------------------------------------------
        # COMPARE INFLUENTIAL BLOCK TO OTHER REGIME BLOCKS
        # ----------------------------------------------------

        median_population = float(
            other_blocks["comparison_observations"].median()
        )

        population_ratio = (

            float(block["comparison_observations"])
            / median_population

            if median_population > 0

            else np.nan

        )

        median_bin3_share = float(
            other_blocks["bin3_observation_share_pct"].median()
        )

        median_abs_bin3_difference = float(
            other_blocks["absolute_bin3_difference_pp"].median()
        )

        median_abs_contribution = float(
            other_blocks[
                "absolute_interaction_contribution_pp"
            ].median()
        )

        rows.append({

            "atr_regime": regime,

            "blocks": len(subset),

            "baseline_interaction_pp": float(
                block["baseline_interaction_pp"]
            ),

            "most_influential_block": int(
                block["time_block"]
            ),

            "mean_atr": float(
                block["mean_atr"]
            ),

            "loo_interaction_change_pp": float(
                block["interaction_change_pp"]
            ),

            "absolute_loo_influence_pp": float(
                block["absolute_interaction_change_pp"]
            ),

            "comparison_observations": int(
                block["comparison_observations"]
            ),

            "median_other_block_observations": (
                median_population
            ),

            "population_vs_median_ratio": (
                population_ratio
            ),

            "bin2_observation_share_pct": float(
                block["bin2_observation_share_pct"]
            ),

            "bin3_observation_share_pct": float(
                block["bin3_observation_share_pct"]
            ),

            "median_other_bin3_share_pct": (
                median_bin3_share
            ),

            "bin3_share_difference_vs_median_pp": (

                float(block["bin3_observation_share_pct"])
                - median_bin3_share

            ),

            "bin2_difference_pp": float(
                block["bin2_difference_pp"]
            ),

            "bin3_difference_pp": float(
                block["bin3_difference_pp"]
            ),

            "absolute_bin3_difference_pp": float(
                block["absolute_bin3_difference_pp"]
            ),

            "median_other_abs_bin3_difference_pp": (
                median_abs_bin3_difference
            ),

            "interaction_contribution_pp": float(
                block["interaction_contribution_pp"]
            ),

            "absolute_interaction_contribution_pp": float(
                block["absolute_interaction_contribution_pp"]
            ),

            "median_other_abs_contribution_pp": (
                median_abs_contribution
            ),

            "observation_population_rank": int(
                block["observation_population_rank"]
            ),

            "bin3_share_rank": int(
                block["bin3_share_rank"]
            ),

            "bin3_difference_extremeness_rank": int(
                block["bin3_difference_extremeness_rank"]
            ),

            "contribution_magnitude_rank": int(
                block["contribution_magnitude_rank"]
            ),

            "loo_influence_rank": int(
                block["loo_influence_rank"]
            ),

        })

    summary = pd.DataFrame(rows)

    return summary


# ============================================================
# FINAL VALIDATION
# ============================================================

def validate_results(blocks, loo, result, summary):

    print("\nVALIDATING V20.7 RESULTS")
    print("=" * 75)

    # --------------------------------------------------------
    # ROW COUNTS
    # --------------------------------------------------------

    if len(result) != EXPECTED_BLOCKS:

        raise ValueError(
            "Unexpected block influence row count."
        )

    if len(summary) != len(EXPECTED_REGIMES):

        raise ValueError(
            "Unexpected regime summary row count."
        )

    # --------------------------------------------------------
    # BLOCK IDENTIFIERS
    # --------------------------------------------------------

    if result.duplicated(
        subset=["atr_regime", "time_block"]
    ).any():

        raise ValueError(
            "Duplicate block influence records."
        )

    # --------------------------------------------------------
    # RANK VALIDATION
    # --------------------------------------------------------

    for regime in EXPECTED_REGIMES:

        subset = result[
            result["atr_regime"] == regime
        ]

        if set(subset["loo_influence_rank"]) != set(
            range(1, EXPECTED_REGIME_BLOCKS + 1)
        ):

            raise ValueError(
                f"Incorrect influence ranks in {regime}."
            )

        if subset["most_influential_block"].sum() != 1:

            raise ValueError(
                f"Incorrect influential block count in {regime}."
            )

    # --------------------------------------------------------
    # LOO RECONCILIATION
    # --------------------------------------------------------

    merged = result.merge(

        loo.rename(
            columns={
                "excluded_block": "time_block",
            }
        )[
            [
                "atr_regime",
                "time_block",
                "absolute_interaction_change_pp",
            ]
        ],

        on=["atr_regime", "time_block"],

        suffixes=("_result", "_loo"),

        validate="one_to_one",

    )

    if not np.allclose(
        merged["absolute_interaction_change_pp_result"],
        merged["absolute_interaction_change_pp_loo"],
        atol=TOLERANCE,
        rtol=0,
    ):

        raise ValueError(
            "V20.6 influence reconciliation failed."
        )

    # --------------------------------------------------------
    # SUMMARY BLOCK RECONCILIATION
    # --------------------------------------------------------

    for _, row in summary.iterrows():

        regime = row["atr_regime"]

        expected_block = result.loc[

            (result["atr_regime"] == regime)
            & result["most_influential_block"],

            "time_block",

        ].iloc[0]

        if int(row["most_influential_block"]) != int(
            expected_block
        ):

            raise ValueError(
                f"Influential block mismatch in {regime}."
            )

    print("Output row counts: PASSED")
    print("Block identifiers: PASSED")
    print("Within-regime ranks: PASSED")
    print("V20.6 influence reconciliation: PASSED")
    print("Regime summary reconciliation: PASSED")


# ============================================================
# SAVE MANIFEST
# ============================================================

def save_manifest(result, summary):

    manifest = {

        "project": "ATLAS",

        "version": "V20.7",

        "analysis": (
            "Block influence and observation concentration analysis"
        ),

        "input_files": {

            "v20_5_blocks": str(BLOCKS_FILE),

            "v20_6_leave_one_out": str(LOO_FILE),

        },

        "output_files": {

            "block_influence": str(OUTPUT_BLOCKS),

            "regime_summary": str(OUTPUT_SUMMARY),

            "manifest": str(OUTPUT_MANIFEST),

        },

        "block_count": len(result),

        "regime_count": len(summary),

        "method": {

            "description": (

                "Examines the relationship between leave-one-block-out "
                "influence, observation population, bin observation "
                "shares, actual-minus-random differences and block "
                "interaction contributions."

            ),

            "influence_measure": (

                "Absolute change in the observation-weighted regime "
                "interaction after excluding a block."

            ),

            "population_measure": (

                "Combined bin 2 and bin 3 entry observations."

            ),

            "bin_share_measure": (

                "Each bin's observations divided by the combined "
                "bin 2 and bin 3 observations."

            ),

            "difference_extremeness": (

                "Absolute actual-minus-random entry difference "
                "within each volatility bin."

            ),

            "ranking": (

                "Descending within-regime rankings, with rank 1 "
                "representing the largest value."

            ),

        },

        "most_influential_blocks": (

            summary[

                [
                    "atr_regime",
                    "most_influential_block",
                    "absolute_loo_influence_pp",
                ]

            ].to_dict(orient="records")

        ),

        "limitations": [

            "This is a descriptive diagnostic analysis.",

            "Only seven blocks are available in each regime.",

            "Within-regime rankings are descriptive.",

            "Population concentration does not establish causation.",

            "Large actual-minus-random differences do not establish profitability.",

            "Leave-one-block-out influence depends on observation weights.",

            "The leave-one-out analyses overlap.",

            "The four ATR regimes were assigned using validation-period block means.",

            "No inferential significance tests are performed.",

            "No trading strategy or predictive relationship is established.",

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
        "ATLAS V20.7 - BLOCK INFLUENCE AND OBSERVATION CONCENTRATION"
    )

    print("=" * 85)

    blocks, loo = load_data()

    blocks = validate_blocks(
        blocks
    )

    loo = validate_loo(
        loo,
        blocks,
    )

    result = build_block_influence(
        blocks,
        loo,
    )

    summary = build_regime_summary(
        result
    )

    validate_results(
        blocks,
        loo,
        result,
        summary,
    )

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    result.to_csv(
        OUTPUT_BLOCKS,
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

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print("\nMOST INFLUENTIAL BLOCKS")
    print("=" * 85)

    display_columns = [

        "atr_regime",
        "most_influential_block",

        "absolute_loo_influence_pp",

        "comparison_observations",
        "population_vs_median_ratio",

        "bin2_observation_share_pct",
        "bin3_observation_share_pct",

        "bin3_difference_extremeness_rank",

        "contribution_magnitude_rank",

    ]

    print(
        summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nOUTPUT FILES")
    print("=" * 75)

    print(OUTPUT_BLOCKS)
    print(OUTPUT_SUMMARY)
    print(OUTPUT_MANIFEST)

    print("\nV20.7 COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()