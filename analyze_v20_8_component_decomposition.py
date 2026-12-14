from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data/processed/v19")

BLOCKS_FILE = BASE_DIR / "v20_5_regime_blocks.csv"
INFLUENCE_FILE = BASE_DIR / "v20_7_block_influence.csv"

OUTPUT_BLOCKS = BASE_DIR / "v20_8_component_decomposition.csv"
OUTPUT_SUMMARY = BASE_DIR / "v20_8_influential_block_summary.csv"
OUTPUT_MANIFEST = BASE_DIR / "v20_8_component_decomposition_manifest.json"

EXPECTED_BLOCKS = 28
EXPECTED_REGIME_BLOCKS = 7

EXPECTED_REGIMES = [
    "Q1_Low",
    "Q2_Lower_Middle",
    "Q3_Upper_Middle",
    "Q4_High",
]

EXPECTED_INFLUENTIAL_BLOCKS = {
    "Q1_Low": 9,
    "Q2_Lower_Middle": 11,
    "Q3_Upper_Middle": 16,
    "Q4_High": 26,
}

TOLERANCE = 1e-7


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLOADING V20.5 AND V20.7 DATA")
    print("=" * 75)

    for file_path in [BLOCKS_FILE, INFLUENCE_FILE]:

        if not file_path.exists():

            raise FileNotFoundError(
                f"Required input file not found: {file_path}"
            )

    blocks = pd.read_csv(BLOCKS_FILE)
    influence = pd.read_csv(INFLUENCE_FILE)

    print("V20.5 rows:", len(blocks))
    print("V20.7 rows:", len(influence))

    required_columns = [

        "time_block",
        "atr_regime",
        "mean_atr",

        "total_observations",

        "bin2_entry_observations",
        "bin3_entry_observations",

        "bin2_difference_pp",
        "bin3_difference_pp",

        "bin2_weighted_contribution_pp",
        "bin3_weighted_contribution_pp",

        "interaction_contribution_pp",

    ]

    for column in required_columns:

        if column not in blocks.columns:

            raise ValueError(
                f"Missing V20.5 column: {column}"
            )

    influence_columns = [

        "time_block",
        "atr_regime",
        "most_influential_block",

        "absolute_interaction_change_pp",

        "baseline_interaction_pp",

    ]

    for column in influence_columns:

        if column not in influence.columns:

            raise ValueError(
                f"Missing V20.7 column: {column}"
            )

    print("Required V20.5 columns: PASSED")
    print("Required V20.7 columns: PASSED")

    return blocks, influence


# ============================================================
# VALIDATE INPUT DATA
# ============================================================

def validate_data(blocks, influence):

    print("\nVALIDATING INPUT DATA")
    print("=" * 75)

    blocks = blocks.copy()
    influence = influence.copy()

    # --------------------------------------------------------
    # BLOCK IDENTIFIERS
    # --------------------------------------------------------

    for data, column in [
        (blocks, "time_block"),
        (influence, "time_block"),
    ]:

        values = pd.to_numeric(
            data[column],
            errors="raise",
        ).to_numpy(dtype=float)

        if not np.isfinite(values).all():

            raise ValueError(
                f"Non-finite values in {column}."
            )

        if not np.all(values == np.floor(values)):

            raise ValueError(
                f"Non-integer values in {column}."
            )

        data[column] = values.astype(int)

    if set(blocks["time_block"]) != set(
        range(EXPECTED_BLOCKS)
    ):

        raise ValueError(
            "Unexpected V20.5 block population."
        )

    if blocks["time_block"].duplicated().any():

        raise ValueError(
            "Duplicate V20.5 block identifiers."
        )

    if len(influence) != EXPECTED_BLOCKS:

        raise ValueError(
            "Unexpected V20.7 block population."
        )

    if influence["time_block"].duplicated().any():

        raise ValueError(
            "Duplicate V20.7 block identifiers."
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

        "bin2_weighted_contribution_pp",
        "bin3_weighted_contribution_pp",

        "interaction_contribution_pp",

    ]

    for column in numeric_columns:

        blocks[column] = pd.to_numeric(
            blocks[column],
            errors="raise",
        )

        values = blocks[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():

            raise ValueError(
                f"Non-finite values in {column}."
            )

    influence_numeric_columns = [

        "absolute_interaction_change_pp",
        "baseline_interaction_pp",

    ]

    for column in influence_numeric_columns:

        influence[column] = pd.to_numeric(
            influence[column],
            errors="raise",
        )

        values = influence[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():

            raise ValueError(
                f"Non-finite V20.7 values in {column}."
            )

    if (blocks["total_observations"] <= 0).any():

        raise ValueError(
            "Non-positive observation population."
        )

    for column in [

        "bin2_entry_observations",
        "bin3_entry_observations",

    ]:

        if (blocks[column] <= 0).any():

            raise ValueError(
                f"Non-positive population in {column}."
            )

    # --------------------------------------------------------
    # REGIME VALIDATION
    # --------------------------------------------------------

    if set(blocks["atr_regime"]) != set(
        EXPECTED_REGIMES
    ):

        raise ValueError(
            "Unexpected ATR regimes."
        )

    if set(influence["atr_regime"]) != set(
        EXPECTED_REGIMES
    ):

        raise ValueError(
            "Unexpected V20.7 ATR regimes."
        )

    for regime in EXPECTED_REGIMES:

        subset = blocks[
            blocks["atr_regime"] == regime
        ]

        if len(subset) != EXPECTED_REGIME_BLOCKS:

            raise ValueError(
                f"Incorrect block count in {regime}."
            )

    # --------------------------------------------------------
    # V20.5 CONTRIBUTION RECONCILIATION
    # --------------------------------------------------------

    expected_interaction = (

        blocks["bin3_weighted_contribution_pp"]
        - blocks["bin2_weighted_contribution_pp"]

    )

    if not np.allclose(
        expected_interaction,
        blocks["interaction_contribution_pp"],
        atol=TOLERANCE,
        rtol=0,
    ):

        raise ValueError(
            "V20.5 interaction contribution mismatch."
        )

    # --------------------------------------------------------
    # V20.7 MATCHING
    # --------------------------------------------------------

    merged = blocks.merge(

        influence[
            [
                "time_block",
                "atr_regime",
                "most_influential_block",
                "absolute_interaction_change_pp",
                "baseline_interaction_pp",
            ]
        ],

        on=["time_block", "atr_regime"],

        how="left",

        validate="one_to_one",

    )

    if merged["most_influential_block"].isna().any():

        raise ValueError(
            "V20.7 block matching failed."
        )

    if merged["baseline_interaction_pp"].isna().any():

        raise ValueError(
            "V20.7 baseline interaction matching failed."
        )

    # --------------------------------------------------------
    # BASELINE CONSISTENCY
    # --------------------------------------------------------

    for regime in EXPECTED_REGIMES:

        subset = merged[
            merged["atr_regime"] == regime
        ]

        baseline_values = subset[
            "baseline_interaction_pp"
        ].to_numpy(dtype=float)

        if not np.allclose(
            baseline_values,
            baseline_values[0],
            atol=TOLERANCE,
            rtol=0,
        ):

            raise ValueError(
                f"Inconsistent baseline interaction in {regime}."
            )

    # --------------------------------------------------------
    # INFLUENTIAL BLOCK IDENTIFICATION
    # --------------------------------------------------------

    for regime, expected_block in (
        EXPECTED_INFLUENTIAL_BLOCKS.items()
    ):

        subset = merged[
            merged["atr_regime"] == regime
        ]

        identified = subset.loc[
            subset["most_influential_block"],
            "time_block",
        ].tolist()

        if identified != [expected_block]:

            raise ValueError(
                f"Unexpected influential block in {regime}: "
                f"{identified}"
            )

    print("Block identifiers: PASSED")
    print("Numeric validation: PASSED")
    print("Population validation: PASSED")
    print("Regime validation: PASSED")
    print("V20.5 contribution reconciliation: PASSED")
    print("V20.7 baseline consistency: PASSED")
    print("V20.7 influential block matching: PASSED")

    return merged


# ============================================================
# COMPONENT DECOMPOSITION
# ============================================================

def calculate_decomposition(data):

    print("\nCALCULATING REGIME-SPECIFIC COMPONENT DECOMPOSITION")
    print("=" * 75)

    result = data.copy()

    # --------------------------------------------------------
    # COMBINED COMPARISON POPULATION
    # --------------------------------------------------------

    result["comparison_observations"] = (

        result["bin2_entry_observations"]
        + result["bin3_entry_observations"]

    )

    # --------------------------------------------------------
    # OBSERVATION SHARES
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # WITHIN-REGIME POPULATION TOTALS
    # --------------------------------------------------------

    result["regime_bin2_observations"] = (

        result.groupby("atr_regime")[
            "bin2_entry_observations"
        ].transform("sum")

    )

    result["regime_bin3_observations"] = (

        result.groupby("atr_regime")[
            "bin3_entry_observations"
        ].transform("sum")

    )

    result["regime_total_observations"] = (

        result["regime_bin2_observations"]
        + result["regime_bin3_observations"]

    )

    if (
        (result["regime_bin2_observations"] <= 0).any()
        or (result["regime_bin3_observations"] <= 0).any()
    ):

        raise ValueError(
            "Non-positive regime-level bin population."
        )

    # --------------------------------------------------------
    # WITHIN-REGIME OBSERVATION SHARES
    # --------------------------------------------------------

    result["bin2_regime_population_share_pct"] = (

        result["bin2_entry_observations"]
        / result["regime_bin2_observations"]
        * 100

    )

    result["bin3_regime_population_share_pct"] = (

        result["bin3_entry_observations"]
        / result["regime_bin3_observations"]
        * 100

    )

    result["combined_regime_population_share_pct"] = (

        result["comparison_observations"]
        / result["regime_total_observations"]
        * 100

    )

    # --------------------------------------------------------
    # COMPONENT DIFFERENCE
    # --------------------------------------------------------

    result["bin_difference_gap_pp"] = (

        result["bin3_difference_pp"]
        - result["bin2_difference_pp"]

    )

    # --------------------------------------------------------
    # REGIME-SPECIFIC WEIGHTED COMPONENTS
    # --------------------------------------------------------
    #
    # Important:
    #
    # V20.5 weighted contributions use the original pooled
    # population denominators.
    #
    # V20.6 regime baselines use regime-specific denominators.
    #
    # Therefore, V20.8 must recalculate each block's components
    # using the corresponding regime-specific bin population.
    #
    # This makes the sum of the seven block components equal
    # the V20.6 regime baseline.
    #
    # Original V20.5 contribution columns are retained unchanged.
    # --------------------------------------------------------

    result["bin2_component_pp"] = (

        result["bin2_entry_observations"]
        / result["regime_bin2_observations"]
        * result["bin2_difference_pp"]

    )

    result["bin3_component_pp"] = (

        result["bin3_entry_observations"]
        / result["regime_bin3_observations"]
        * result["bin3_difference_pp"]

    )

    result["net_component_pp"] = (

        result["bin3_component_pp"]
        - result["bin2_component_pp"]

    )

    # --------------------------------------------------------
    # REGIME BASELINE RECONCILIATION
    # --------------------------------------------------------

    print("\nREGIME BASELINE RECONCILIATION")

    for regime in EXPECTED_REGIMES:

        subset = result[
            result["atr_regime"] == regime
        ]

        reconstructed = float(
            subset["net_component_pp"].sum()
        )

        baseline = float(
            subset["baseline_interaction_pp"].iloc[0]
        )

        difference = reconstructed - baseline

        print(
            f"{regime}: "
            f"reconstructed={reconstructed:.8f} pp | "
            f"V20.7 baseline={baseline:.8f} pp | "
            f"difference={difference:.10f} pp"
        )

        if not np.isclose(
            reconstructed,
            baseline,
            atol=TOLERANCE,
            rtol=0,
        ):

            raise ValueError(
                f"Regime-specific component reconciliation failed: "
                f"{regime}"
            )

    print("\nRegime-specific component reconciliation: PASSED")

    # --------------------------------------------------------
    # CONTRIBUTION MAGNITUDES
    # --------------------------------------------------------

    result["absolute_bin2_component_pp"] = np.abs(
        result["bin2_component_pp"]
    )

    result["absolute_bin3_component_pp"] = np.abs(
        result["bin3_component_pp"]
    )

    result["absolute_net_component_pp"] = np.abs(
        result["net_component_pp"]
    )

    # --------------------------------------------------------
    # DIFFERENCE MAGNITUDES
    # --------------------------------------------------------

    result["absolute_bin2_difference_pp"] = np.abs(
        result["bin2_difference_pp"]
    )

    result["absolute_bin3_difference_pp"] = np.abs(
        result["bin3_difference_pp"]
    )

    # --------------------------------------------------------
    # WITHIN-REGIME COMPONENT RANKINGS
    # --------------------------------------------------------

    ranking_columns = {

        "absolute_bin2_component_pp": (
            "bin2_component_rank"
        ),

        "absolute_bin3_component_pp": (
            "bin3_component_rank"
        ),

        "absolute_net_component_pp": (
            "net_component_rank"
        ),

        "comparison_observations": (
            "population_rank"
        ),

        "absolute_bin2_difference_pp": (
            "bin2_difference_rank"
        ),

        "absolute_bin3_difference_pp": (
            "bin3_difference_rank"
        ),

    }

    for source, destination in ranking_columns.items():

        result[destination] = result.groupby(
            "atr_regime"
        )[source].rank(
            method="min",
            ascending=False,
        ).astype(int)

    print("Observation share calculations: PASSED")
    print("Regime-specific component calculations: PASSED")
    print("Contribution reconciliation: PASSED")
    print("Component rankings: PASSED")

    return result


# ============================================================
# COMPARE INFLUENTIAL BLOCKS WITH REGIME PEERS
# ============================================================

def build_influential_summary(data):

    print("\nCOMPARING INFLUENTIAL BLOCKS WITH REGIME PEERS")
    print("=" * 75)

    rows = []

    for regime in EXPECTED_REGIMES:

        subset = data[
            data["atr_regime"] == regime
        ].copy()

        influential = subset[
            subset["most_influential_block"]
        ]

        peers = subset[
            ~subset["most_influential_block"]
        ]

        if len(influential) != 1 or len(peers) != 6:

            raise ValueError(
                f"Unexpected block population in {regime}."
            )

        block = influential.iloc[0]

        # ----------------------------------------------------
        # PEER MEDIANS
        # ----------------------------------------------------

        peer_medians = {

            "bin2_difference_pp": float(
                peers["bin2_difference_pp"].median()
            ),

            "bin3_difference_pp": float(
                peers["bin3_difference_pp"].median()
            ),

            "bin2_component_pp": float(
                peers["bin2_component_pp"].median()
            ),

            "bin3_component_pp": float(
                peers["bin3_component_pp"].median()
            ),

            "net_component_pp": float(
                peers["net_component_pp"].median()
            ),

            "bin2_observation_share_pct": float(
                peers["bin2_observation_share_pct"].median()
            ),

            "bin3_observation_share_pct": float(
                peers["bin3_observation_share_pct"].median()
            ),

            "comparison_observations": float(
                peers["comparison_observations"].median()
            ),

        }

        # ----------------------------------------------------
        # COMPONENT CONTRIBUTION RATIOS
        # ----------------------------------------------------

        component_sum = (

            abs(block["bin2_component_pp"])
            + abs(block["bin3_component_pp"])

        )

        if component_sum > TOLERANCE:

            bin2_absolute_component_share = (

                abs(block["bin2_component_pp"])
                / component_sum
                * 100

            )

            bin3_absolute_component_share = (

                abs(block["bin3_component_pp"])
                / component_sum
                * 100

            )

        else:

            bin2_absolute_component_share = np.nan
            bin3_absolute_component_share = np.nan

        # ----------------------------------------------------
        # SUMMARY ROW
        # ----------------------------------------------------

        rows.append({

            "atr_regime": regime,

            "influential_block": int(
                block["time_block"]
            ),

            "mean_atr": float(
                block["mean_atr"]
            ),

            "baseline_interaction_pp": float(
                block["baseline_interaction_pp"]
            ),

            "loo_influence_pp": float(
                block["absolute_interaction_change_pp"]
            ),

            "bin2_observations": int(
                block["bin2_entry_observations"]
            ),

            "bin3_observations": int(
                block["bin3_entry_observations"]
            ),

            "comparison_observations": int(
                block["comparison_observations"]
            ),

            "bin2_regime_population_share_pct": (

                float(block["bin2_regime_population_share_pct"])

            ),

            "bin3_regime_population_share_pct": (

                float(block["bin3_regime_population_share_pct"])

            ),

            "combined_regime_population_share_pct": (

                float(block["combined_regime_population_share_pct"])

            ),

            "bin2_difference_pp": float(
                block["bin2_difference_pp"]
            ),

            "bin3_difference_pp": float(
                block["bin3_difference_pp"]
            ),

            "bin_difference_gap_pp": float(
                block["bin_difference_gap_pp"]
            ),

            "bin2_component_pp": float(
                block["bin2_component_pp"]
            ),

            "bin3_component_pp": float(
                block["bin3_component_pp"]
            ),

            "net_component_pp": float(
                block["net_component_pp"]
            ),

            "bin2_absolute_component_share_pct": (
                bin2_absolute_component_share
            ),

            "bin3_absolute_component_share_pct": (
                bin3_absolute_component_share
            ),

            "peer_median_bin2_difference_pp": (
                peer_medians["bin2_difference_pp"]
            ),

            "peer_median_bin3_difference_pp": (
                peer_medians["bin3_difference_pp"]
            ),

            "peer_median_bin2_component_pp": (
                peer_medians["bin2_component_pp"]
            ),

            "peer_median_bin3_component_pp": (
                peer_medians["bin3_component_pp"]
            ),

            "peer_median_net_component_pp": (
                peer_medians["net_component_pp"]
            ),

            "peer_median_bin2_share_pct": (
                peer_medians["bin2_observation_share_pct"]
            ),

            "peer_median_bin3_share_pct": (
                peer_medians["bin3_observation_share_pct"]
            ),

            "peer_median_population": (
                peer_medians["comparison_observations"]
            ),

            "population_vs_peer_median_ratio": (

                float(block["comparison_observations"])
                / peer_medians["comparison_observations"]

            ),

            "bin2_component_rank": int(
                block["bin2_component_rank"]
            ),

            "bin3_component_rank": int(
                block["bin3_component_rank"]
            ),

            "net_component_rank": int(
                block["net_component_rank"]
            ),

            "population_rank": int(
                block["population_rank"]
            ),

        })

    return pd.DataFrame(rows)


# ============================================================
# FINAL VALIDATION
# ============================================================

def validate_results(data, summary):

    print("\nVALIDATING V20.8 RESULTS")
    print("=" * 75)

    if len(data) != EXPECTED_BLOCKS:

        raise ValueError(
            "Incorrect block output population."
        )

    if len(summary) != len(EXPECTED_REGIMES):

        raise ValueError(
            "Incorrect influential summary population."
        )

    # --------------------------------------------------------
    # COMPONENT RECONCILIATION
    # --------------------------------------------------------

    reconstructed = (

        data["bin3_component_pp"]
        - data["bin2_component_pp"]

    )

    if not np.allclose(
        reconstructed,
        data["net_component_pp"],
        atol=TOLERANCE,
        rtol=0,
    ):

        raise ValueError(
            "Component reconciliation failed."
        )

    # --------------------------------------------------------
    # REGIME CONTRIBUTION RECONCILIATION
    # --------------------------------------------------------

    for regime in EXPECTED_REGIMES:

        subset = data[
            data["atr_regime"] == regime
        ]

        reconstructed = subset[
            "net_component_pp"
        ].sum()

        baseline = subset[
            "baseline_interaction_pp"
        ].iloc[0]

        if not np.isclose(
            reconstructed,
            baseline,
            atol=TOLERANCE,
            rtol=0,
        ):

            raise ValueError(
                f"Regime contribution does not reconcile: {regime}"
            )

    # --------------------------------------------------------
    # OBSERVATION SHARE RECONCILIATION
    # --------------------------------------------------------

    for regime in EXPECTED_REGIMES:

        subset = data[
            data["atr_regime"] == regime
        ]

        bin2_share = subset[
            "bin2_regime_population_share_pct"
        ].sum()

        bin3_share = subset[
            "bin3_regime_population_share_pct"
        ].sum()

        if not np.isclose(
            bin2_share,
            100.0,
            atol=TOLERANCE,
            rtol=0,
        ):

            raise ValueError(
                f"Bin 2 population share mismatch: {regime}"
            )

        if not np.isclose(
            bin3_share,
            100.0,
            atol=TOLERANCE,
            rtol=0,
        ):

            raise ValueError(
                f"Bin 3 population share mismatch: {regime}"
            )

    # --------------------------------------------------------
    # INFLUENTIAL BLOCK RECONCILIATION
    # --------------------------------------------------------

    for _, row in summary.iterrows():

        expected = EXPECTED_INFLUENTIAL_BLOCKS[
            row["atr_regime"]
        ]

        if int(row["influential_block"]) != expected:

            raise ValueError(
                "Influential block reconciliation failed."
            )

    print("Block row counts: PASSED")
    print("Component reconciliation: PASSED")
    print("Regime contribution reconciliation: PASSED")
    print("Observation share reconciliation: PASSED")
    print("Influential block reconciliation: PASSED")


# ============================================================
# SAVE MANIFEST
# ============================================================

def save_manifest(data, summary):

    manifest = {

        "project": "ATLAS",

        "version": "V20.8",

        "analysis": (
            "Influential block component decomposition"
        ),

        "input_files": {

            "v20_5_blocks": str(BLOCKS_FILE),

            "v20_7_influence": str(INFLUENCE_FILE),

        },

        "output_files": {

            "block_decomposition": str(OUTPUT_BLOCKS),

            "influential_summary": str(OUTPUT_SUMMARY),

            "manifest": str(OUTPUT_MANIFEST),

        },

        "block_count": len(data),

        "regime_count": len(summary),

        "influential_blocks": EXPECTED_INFLUENTIAL_BLOCKS,

        "method": {

            "bin2_component": (
                "Bin 2 block difference multiplied by its "
                "observation share within its ATR regime."
            ),

            "bin3_component": (
                "Bin 3 block difference multiplied by its "
                "observation share within its ATR regime."
            ),

            "net_component": (
                "bin3_component_pp - bin2_component_pp"
            ),

            "regime_weighting": (
                "Each bin is weighted using its own total "
                "observation population within the ATR regime."
            ),

            "original_v20_5_contributions": (
                "Preserved in the output for reference. "
                "They use the original pooled V20.4 weights "
                "and are not used for regime-specific decomposition."
            ),

            "comparison_population": (
                "bin2_entry_observations + bin3_entry_observations"
            ),

            "peer_comparison": (
                "Each influential block is compared with the "
                "median of the other six blocks in its regime."
            ),

        },

        "limitations": [

            "This is a descriptive decomposition.",

            "Regime-specific components are recalculated from "
            "the V20.5 bin differences and observation counts.",

            "Original V20.5 contribution columns are retained "
            "but use pooled rather than regime-specific weights.",

            "The seven blocks in each regime are not independent replications.",

            "Peer medians are descriptive comparisons.",

            "Component decomposition does not establish causality.",

            "The analysis does not establish profitability.",

            "The analysis does not establish a predictive trading relationship.",

        ],

        "influential_summary": summary.to_dict(
            orient="records"
        ),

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
        "ATLAS V20.8 - INFLUENTIAL BLOCK COMPONENT DECOMPOSITION"
    )

    print("=" * 85)

    blocks, influence = load_data()

    data = validate_data(
        blocks,
        influence,
    )

    data = calculate_decomposition(
        data
    )

    summary = build_influential_summary(
        data
    )

    validate_results(
        data,
        summary,
    )

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    data.to_csv(
        OUTPUT_BLOCKS,
        index=False,
    )

    summary.to_csv(
        OUTPUT_SUMMARY,
        index=False,
    )

    save_manifest(
        data,
        summary,
    )

    # --------------------------------------------------------
    # DISPLAY SUMMARY
    # --------------------------------------------------------

    display_columns = [

        "atr_regime",
        "influential_block",

        "bin2_difference_pp",
        "bin3_difference_pp",

        "bin2_component_pp",
        "bin3_component_pp",
        "net_component_pp",

        "bin2_regime_population_share_pct",
        "bin3_regime_population_share_pct",

        "population_vs_peer_median_ratio",

    ]

    print("\nINFLUENTIAL BLOCK DECOMPOSITION")
    print("=" * 110)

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

    print("\nV20.8 COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()