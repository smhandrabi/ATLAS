from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data/processed/v19")

INPUT_FILE = BASE_DIR / "v20_4_chronological_blocks.csv"

OUTPUT_BLOCKS = BASE_DIR / "v20_5_regime_blocks.csv"
OUTPUT_REGIMES = BASE_DIR / "v20_5_regime_summary.csv"
OUTPUT_CORRELATIONS = BASE_DIR / "v20_5_regime_correlations.csv"
OUTPUT_MANIFEST = BASE_DIR / "v20_5_regime_manifest.json"

EXPECTED_BLOCKS = 28

PRIMARY_HORIZON = 12
PRIMARY_APPROACH = "From Above"

VOLATILITY_BINS = [2, 3]

NUMBER_OF_REGIMES = 4

TOLERANCE = 1e-7


# ============================================================
# LOAD V20.4 DATA
# ============================================================

def load_data():

    print("\nLOADING V20.4 CHRONOLOGICAL BLOCK DATA")
    print("=" * 75)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"V20.4 input file not found: {INPUT_FILE}"
        )

    data = pd.read_csv(INPUT_FILE)

    print("Input rows:", len(data))

    required_columns = [

        "time_block",

        "start_time_utc",
        "end_time_utc",

        "market_candles",

        "mean_atr",
        "median_atr",
        "q75_atr",
        "q90_atr",
        "maximum_atr",

        "total_observations",

        "bin2_observations",
        "bin3_observations",

        "bin2_share_pct",
        "bin3_share_pct",

        "bin2_weight",
        "bin3_weight",

        "bin2_difference_pp",
        "bin3_difference_pp",

        "bin2_weighted_contribution_pp",
        "bin3_weighted_contribution_pp",

        "bin2_entry_observations",
        "bin3_entry_observations",

        "bin2_actual_entry_pct",
        "bin3_actual_entry_pct",

        "bin2_random_entry_pct",
        "bin3_random_entry_pct",

        "bin2_random_sd_pct",
        "bin3_random_sd_pct",

        "interaction_contribution_pp",

    ]

    for column in required_columns:

        if column not in data.columns:

            raise ValueError(
                f"Missing V20.4 column: {column}"
            )

    print("Required columns: PASSED")

    return data


# ============================================================
# VALIDATE INPUT
# ============================================================

def validate_data(data):

    print("\nVALIDATING V20.4 DATA")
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

    observed_blocks = set(data["time_block"])

    if observed_blocks != expected_blocks:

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

        "market_candles",

        "mean_atr",
        "median_atr",
        "q75_atr",
        "q90_atr",
        "maximum_atr",

        "total_observations",

        "bin2_observations",
        "bin3_observations",

        "bin2_share_pct",
        "bin3_share_pct",

        "bin2_weight",
        "bin3_weight",

        "bin2_difference_pp",
        "bin3_difference_pp",

        "bin2_weighted_contribution_pp",
        "bin3_weighted_contribution_pp",

        "bin2_entry_observations",
        "bin3_entry_observations",

        "bin2_actual_entry_pct",
        "bin3_actual_entry_pct",

        "bin2_random_entry_pct",
        "bin3_random_entry_pct",

        "bin2_random_sd_pct",
        "bin3_random_sd_pct",

        "interaction_contribution_pp",

    ]

    for column in numeric_columns:

        data[column] = pd.to_numeric(
            data[column],
            errors="raise",
        )

        if not np.isfinite(
            data[column].to_numpy(dtype=float)
        ).all():

            raise ValueError(
                f"Non-finite values in {column}."
            )

    # --------------------------------------------------------
    # POPULATION VALIDATION
    # --------------------------------------------------------

    if (data["total_observations"] <= 0).any():

        raise ValueError(
            "Non-positive block observation population."
        )

    if (data["bin2_observations"] < 0).any():

        raise ValueError(
            "Negative bin 2 observations."
        )

    if (data["bin3_observations"] < 0).any():

        raise ValueError(
            "Negative bin 3 observations."
        )

    if (data["mean_atr"] <= 0).any():

        raise ValueError(
            "Non-positive mean ATR."
        )

    if not np.allclose(
        data["bin2_observations"]
        + data["bin3_observations"],
        data["bin2_entry_observations"]
        + data["bin3_entry_observations"],
        atol=0,
        rtol=0,
    ):

        raise ValueError(
            "Unexpected comparison-bin population mismatch."
        )

    # --------------------------------------------------------
    # VOLATILITY SHARE VALIDATION
    # --------------------------------------------------------

    for bin_id in VOLATILITY_BINS:

        share_column = f"bin{bin_id}_share_pct"

        if (
            (data[share_column] < 0)
            | (data[share_column] > 100)
        ).any():

            raise ValueError(
                f"Invalid volatility share in {share_column}."
            )

    # --------------------------------------------------------
    # CONTRIBUTION RECONCILIATION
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
            "Block contribution formula does not reconcile."
        )

    # --------------------------------------------------------
    # BIN DIFFERENCE RECONCILIATION
    # --------------------------------------------------------

    expected_bin2_difference = (

        data["bin2_actual_entry_pct"]

        - data["bin2_random_entry_pct"]

    )

    expected_bin3_difference = (

        data["bin3_actual_entry_pct"]

        - data["bin3_random_entry_pct"]

    )

    if not np.allclose(
        expected_bin2_difference,
        data["bin2_difference_pp"],
        atol=TOLERANCE,
        rtol=0,
    ):

        raise ValueError(
            "Bin 2 entry difference does not reconcile."
        )

    if not np.allclose(
        expected_bin3_difference,
        data["bin3_difference_pp"],
        atol=TOLERANCE,
        rtol=0,
    ):

        raise ValueError(
            "Bin 3 entry difference does not reconcile."
        )

    print("Block identifiers: PASSED")
    print("Numeric validation: PASSED")
    print("Population validation: PASSED")
    print("Volatility share validation: PASSED")
    print("Contribution reconciliation: PASSED")
    print("Entry difference reconciliation: PASSED")

    data = data.sort_values(
        "time_block"
    ).reset_index(drop=True)

    print("\nV20.4 input validation: PASSED")

    return data


# ============================================================
# CALCULATE BLOCK INTERACTION
# ============================================================

def calculate_block_interaction(data):

    data = data.copy()

    data["block_interaction_pp"] = (

        data["bin3_difference_pp"]

        - data["bin2_difference_pp"]

    )

    data["bin2_component_pp"] = (

        -data["bin2_weighted_contribution_pp"]

    )

    data["bin3_component_pp"] = (

        data["bin3_weighted_contribution_pp"]

    )

    reconstructed = (

        data["bin2_component_pp"]

        + data["bin3_component_pp"]

    )

    if not np.allclose(
        reconstructed,
        data["interaction_contribution_pp"],
        atol=TOLERANCE,
        rtol=0,
    ):

        raise ValueError(
            "Interaction contribution components do not reconcile."
        )

    return data


# ============================================================
# ASSIGN ATR REGIMES
# ============================================================

def assign_regimes(data):

    print("\nASSIGNING CHRONOLOGICAL VOLATILITY REGIMES")
    print("=" * 75)

    data = data.copy()

    # Rank first to guarantee equal-sized groups
    # even if some blocks have identical mean ATR.

    ranks = data["mean_atr"].rank(
        method="first"
    )

    data["atr_regime"] = pd.qcut(
        ranks,
        q=NUMBER_OF_REGIMES,
        labels=[
            "Q1_Low",
            "Q2_Lower_Middle",
            "Q3_Upper_Middle",
            "Q4_High",
        ],
    )

    data["atr_regime"] = (
        data["atr_regime"].astype(str)
    )

    counts = (
        data.groupby(
            "atr_regime",
            observed=False,
        )
        .size()
    )

    print("\nBlocks per ATR regime:")

    print(counts.to_string())

    if counts.sum() != EXPECTED_BLOCKS:

        raise ValueError(
            "ATR regime assignment lost chronological blocks."
        )

    if (counts == 0).any():

        raise ValueError(
            "An ATR regime contains no blocks."
        )

    print("\nATR regime assignment: PASSED")

    return data


# ============================================================
# BUILD REGIME SUMMARY
# ============================================================

def calculate_regime_summary(data):

    print("\nCALCULATING REGIME SUMMARY")
    print("=" * 75)

    rows = []

    for regime in data["atr_regime"].unique():

        subset = data[
            data["atr_regime"] == regime
        ].copy()

        total_observations = int(
            subset["total_observations"].sum()
        )

        bin2_observations = int(
            subset["bin2_observations"].sum()
        )

        bin3_observations = int(
            subset["bin3_observations"].sum()
        )

        # ----------------------------------------------------
        # OBSERVATION-WEIGHTED VOLATILITY SHARES
        # ----------------------------------------------------

        bin2_share = (
            bin2_observations
            / total_observations
            * 100
        )

        bin3_share = (
            bin3_observations
            / total_observations
            * 100
        )

        # ----------------------------------------------------
        # OBSERVATION-WEIGHTED ENTRY DIFFERENCES
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # CONTRIBUTION DECOMPOSITION
        # ----------------------------------------------------

        bin2_component = float(
            subset["bin2_component_pp"].sum()
        )

        bin3_component = float(
            subset["bin3_component_pp"].sum()
        )

        contribution = float(
            subset["interaction_contribution_pp"].sum()
        )

        if not np.isclose(
            bin2_component + bin3_component,
            contribution,
            atol=TOLERANCE,
            rtol=0,
        ):

            raise ValueError(
                f"Contribution mismatch in regime {regime}."
            )

        rows.append({

            "atr_regime": regime,

            "blocks": len(subset),

            "first_block": int(
                subset["time_block"].min()
            ),

            "last_block": int(
                subset["time_block"].max()
            ),

            "mean_atr": float(
                subset["mean_atr"].mean()
            ),

            "median_atr": float(
                subset["mean_atr"].median()
            ),

            "minimum_atr": float(
                subset["mean_atr"].min()
            ),

            "maximum_atr": float(
                subset["mean_atr"].max()
            ),

            "total_observations": total_observations,

            "bin2_observations": bin2_observations,

            "bin3_observations": bin3_observations,

            "bin2_share_pct": bin2_share,

            "bin3_share_pct": bin3_share,

            "bin2_difference_pp": bin2_difference,

            "bin3_difference_pp": bin3_difference,

            "regime_interaction_pp": interaction,

            "bin2_contribution_component_pp": bin2_component,

            "bin3_contribution_component_pp": bin3_component,

            "total_interaction_contribution_pp": contribution,

            "mean_block_contribution_pp": float(
                subset["interaction_contribution_pp"].mean()
            ),

            "negative_contribution_blocks": int(
                (
                    subset["interaction_contribution_pp"] < 0
                ).sum()
            ),

            "positive_contribution_blocks": int(
                (
                    subset["interaction_contribution_pp"] > 0
                ).sum()
            ),

        })

    summary = pd.DataFrame(rows)

    # --------------------------------------------------------
    # RECONCILE REGIME CONTRIBUTIONS TO POOLED INTERACTION
    # --------------------------------------------------------

    regime_contribution_sum = float(
        summary[
            "total_interaction_contribution_pp"
        ].sum()
    )

    original_contribution_sum = float(
        data["interaction_contribution_pp"].sum()
    )

    if not np.isclose(
        regime_contribution_sum,
        original_contribution_sum,
        atol=TOLERANCE,
        rtol=0,
    ):

        raise ValueError(
            "Regime contributions do not reconcile to V20.4."
        )

    print(
        "Total regime contribution:",
        round(regime_contribution_sum, 6),
        "pp",
    )

    print(
        "Original V20.4 contribution:",
        round(original_contribution_sum, 6),
        "pp",
    )

    print("Regime contribution reconciliation: PASSED")

    print("\nREGIME SUMMARY")

    print(
        summary.round(4).to_string(index=False)
    )

    return summary


# ============================================================
# SPEARMAN CORRELATIONS
# ============================================================

def calculate_correlations(data):

    print("\nCALCULATING ATR-INTERACTION CORRELATIONS")
    print("=" * 75)

    variables = [

        (
            "bin2_share_pct",
            "Bin 2 observation share",
        ),

        (
            "bin3_share_pct",
            "Bin 3 observation share",
        ),

        (
            "bin2_difference_pp",
            "Bin 2 actual-random difference",
        ),

        (
            "bin3_difference_pp",
            "Bin 3 actual-random difference",
        ),

        (
            "block_interaction_pp",
            "Block interaction",
        ),

        (
            "interaction_contribution_pp",
            "Interaction contribution",
        ),

    ]

    rows = []

    for column, description in variables:

        correlation = data["mean_atr"].corr(
            data[column],
            method="spearman",
        )

        rows.append({

            "comparison": description,

            "variable": column,

            "spearman_correlation": float(
                correlation
            ),

            "blocks": len(data),

        })

    correlations = pd.DataFrame(rows)

    print(
        correlations.round(4).to_string(index=False)
    )

    print(
        "\nThese correlations are descriptive, not inferential tests."
    )

    return correlations


# ============================================================
# CHRONOLOGICAL BLOCK RANKING
# ============================================================

def print_block_ranking(data):

    print("\nCHRONOLOGICAL BLOCK RANKING")
    print("=" * 75)

    columns = [

        "time_block",

        "atr_regime",

        "mean_atr",

        "bin2_share_pct",
        "bin3_share_pct",

        "bin2_difference_pp",
        "bin3_difference_pp",

        "block_interaction_pp",

        "interaction_contribution_pp",

    ]

    ranking = data[columns].sort_values(
        "interaction_contribution_pp",
        ascending=True,
    )

    print(
        ranking.round(4).to_string(index=False)
    )


# ============================================================
# SAVE MANIFEST
# ============================================================

def save_manifest(
    data,
    regime_summary,
    correlations,
):

    total_contribution = float(
        data["interaction_contribution_pp"].sum()
    )

    manifest = {

        "project": "ATLAS",

        "version": "V20.5",

        "analysis": (
            "Chronological volatility regime dependence "
            "and interaction contribution analysis"
        ),

        "input_file": str(INPUT_FILE),

        "primary_comparison": {

            "horizon": PRIMARY_HORIZON,

            "approach": PRIMARY_APPROACH,

            "volatility_bins": VOLATILITY_BINS,

        },

        "regime_configuration": {

            "method": (
                "Equal-sized quartiles of chronological block mean ATR"
            ),

            "number_of_regimes": NUMBER_OF_REGIMES,

            "blocks": EXPECTED_BLOCKS,

        },

        "pooled_interaction_contribution_pp": (
            total_contribution
        ),

        "regime_contribution_sum_pp": float(
            regime_summary[
                "total_interaction_contribution_pp"
            ].sum()
        ),

        "correlation_method": "Spearman rank correlation",

        "correlation_count": len(correlations),

        "interpretation_limitations": [

            "The analysis is descriptive.",

            "ATR regimes are assigned using the 28 validation block means.",

            "Equal-sized ATR groups do not represent equal calendar durations.",

            "Blocks may not be statistically independent.",

            "Regime-level differences are not independent replications.",

            "Spearman correlations are descriptive and are not significance tests.",

            "Regime contribution depends on the original V20.4 observation weights.",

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
        "ATLAS V20.5 - CHRONOLOGICAL REGIME DEPENDENCE ANALYSIS"
    )

    print("=" * 85)

    data = load_data()

    data = validate_data(data)

    data = calculate_block_interaction(data)

    data = assign_regimes(data)

    regime_summary = calculate_regime_summary(
        data
    )

    correlations = calculate_correlations(
        data
    )

    print_block_ranking(
        data
    )

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    data.to_csv(
        OUTPUT_BLOCKS,
        index=False,
    )

    regime_summary.to_csv(
        OUTPUT_REGIMES,
        index=False,
    )

    correlations.to_csv(
        OUTPUT_CORRELATIONS,
        index=False,
    )

    save_manifest(
        data,
        regime_summary,
        correlations,
    )

    print("\nOUTPUT FILES")
    print("=" * 75)

    print(OUTPUT_BLOCKS)
    print(OUTPUT_REGIMES)
    print(OUTPUT_CORRELATIONS)
    print(OUTPUT_MANIFEST)

    print("\nV20.5 COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()