from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data/processed/v19")

INPUT_FILE = BASE_DIR / "v20_8_component_decomposition.csv"

OUTPUT_REGIME = BASE_DIR / "v20_9_regime_attribution.csv"
OUTPUT_BLOCKS = BASE_DIR / "v20_9_block_attribution.csv"
OUTPUT_MANIFEST = BASE_DIR / "v20_9_regime_attribution_manifest.json"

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

    print("\nLOADING V20.8 COMPONENT DECOMPOSITION")
    print("=" * 75)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Required input file not found: {INPUT_FILE}"
        )

    data = pd.read_csv(INPUT_FILE)

    print("V20.8 rows:", len(data))

    required_columns = [
        "time_block",
        "atr_regime",
        "mean_atr",
        "most_influential_block",
        "absolute_interaction_change_pp",
        "baseline_interaction_pp",
        "bin2_entry_observations",
        "bin3_entry_observations",
        "bin2_difference_pp",
        "bin3_difference_pp",
        "bin2_component_pp",
        "bin3_component_pp",
        "net_component_pp",
    ]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(
                f"Missing V20.8 column: {column}"
            )

    print("Required columns: PASSED")

    return data


# ============================================================
# VALIDATE INPUT DATA
# ============================================================

def validate_data(data):

    print("\nVALIDATING V20.8 INPUT DATA")
    print("=" * 75)

    data = data.copy()

    # BLOCK IDENTIFIERS

    values = pd.to_numeric(
        data["time_block"],
        errors="raise",
    ).to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Non-finite block identifiers.")

    if not np.all(values == np.floor(values)):
        raise ValueError("Non-integer block identifiers.")

    data["time_block"] = values.astype(int)

    if len(data) != EXPECTED_BLOCKS:
        raise ValueError("Unexpected total block population.")

    if data["time_block"].duplicated().any():
        raise ValueError("Duplicate block identifiers.")

    if set(data["time_block"]) != set(range(EXPECTED_BLOCKS)):
        raise ValueError("Unexpected chronological block identifiers.")

    # REGIME VALIDATION

    if set(data["atr_regime"]) != set(EXPECTED_REGIMES):
        raise ValueError("Unexpected ATR regime population.")

    for regime in EXPECTED_REGIMES:

        subset = data[data["atr_regime"] == regime]

        if len(subset) != EXPECTED_REGIME_BLOCKS:
            raise ValueError(
                f"Incorrect block count in {regime}."
            )

    # NUMERIC VALIDATION

    numeric_columns = [
        "mean_atr",
        "absolute_interaction_change_pp",
        "baseline_interaction_pp",
        "bin2_entry_observations",
        "bin3_entry_observations",
        "bin2_difference_pp",
        "bin3_difference_pp",
        "bin2_component_pp",
        "bin3_component_pp",
        "net_component_pp",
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

    if (data["bin2_entry_observations"] <= 0).any():
        raise ValueError("Non-positive Bin 2 population.")

    if (data["bin3_entry_observations"] <= 0).any():
        raise ValueError("Non-positive Bin 3 population.")

    if (data["absolute_interaction_change_pp"] < 0).any():
        raise ValueError("Negative absolute LOO influence.")

    # BOOLEAN VALIDATION

    if data["most_influential_block"].dtype != bool:

        converted = (
            data["most_influential_block"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({
                "true": True,
                "false": False,
            })
        )

        if converted.isna().any():
            raise ValueError(
                "Invalid influential block markers."
            )

        data["most_influential_block"] = converted

    # COMPONENT RECONCILIATION

    expected_net = (
        data["bin3_component_pp"]
        - data["bin2_component_pp"]
    )

    if not np.allclose(
        expected_net,
        data["net_component_pp"],
        atol=TOLERANCE,
        rtol=0,
    ):
        raise ValueError(
            "Bin component reconciliation failed."
        )

    # BASELINE CONSISTENCY

    for regime in EXPECTED_REGIMES:

        subset = data[data["atr_regime"] == regime]

        baseline = subset[
            "baseline_interaction_pp"
        ].to_numpy(dtype=float)

        if not np.allclose(
            baseline,
            baseline[0],
            atol=TOLERANCE,
            rtol=0,
        ):
            raise ValueError(
                f"Inconsistent regime baseline: {regime}"
            )

        reconstructed = subset["net_component_pp"].sum()

        if not np.isclose(
            reconstructed,
            baseline[0],
            atol=TOLERANCE,
            rtol=0,
        ):
            raise ValueError(
                f"Regime baseline reconciliation failed: {regime}"
            )

    # INFLUENTIAL BLOCK VALIDATION

    for regime, expected_block in EXPECTED_INFLUENTIAL_BLOCKS.items():

        subset = data[data["atr_regime"] == regime]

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
    print("Regime populations: PASSED")
    print("Numeric validation: PASSED")
    print("Component reconciliation: PASSED")
    print("Regime baseline reconciliation: PASSED")
    print("Influential block identification: PASSED")

    return data


# ============================================================
# CONCENTRATION METRICS
# ============================================================

def calculate_concentration(values):

    values = np.abs(
        np.asarray(values, dtype=float)
    )

    gross = float(values.sum())

    if gross <= TOLERANCE:

        return {
            "gross_absolute": 0.0,
            "largest_share_pct": np.nan,
            "top_two_share_pct": np.nan,
            "hhi": np.nan,
            "effective_blocks": np.nan,
        }

    shares = values / gross

    hhi = float(np.sum(shares ** 2))

    return {
        "gross_absolute": gross,
        "largest_share_pct": float(shares.max() * 100),
        "top_two_share_pct": float(
            np.sort(shares)[-2:].sum() * 100
        ),
        "hhi": hhi,
        "effective_blocks": (
            1.0 / hhi if hhi > 0 else np.nan
        ),
    }


# ============================================================
# BLOCK-LEVEL ATTRIBUTION
# ============================================================

def calculate_block_attribution(data):

    print("\nCALCULATING BLOCK-LEVEL ATTRIBUTION")
    print("=" * 75)

    result = data.copy()

    # ABSOLUTE COMPONENTS

    result["absolute_bin2_component_pp"] = np.abs(
        result["bin2_component_pp"]
    )

    result["absolute_bin3_component_pp"] = np.abs(
        result["bin3_component_pp"]
    )

    result["absolute_net_component_pp"] = np.abs(
        result["net_component_pp"]
    )

    # GROSS COMPONENT MAGNITUDES

    for column in [
        "bin2_component_pp",
        "bin3_component_pp",
        "net_component_pp",
    ]:

        result[f"absolute_{column}_share_pct"] = np.nan

        for regime in EXPECTED_REGIMES:

            mask = result["atr_regime"] == regime

            gross = np.abs(
                result.loc[mask, column]
            ).sum()

            if gross > TOLERANCE:

                result.loc[
                    mask,
                    f"absolute_{column}_share_pct",
                ] = (
                    np.abs(result.loc[mask, column])
                    / gross
                    * 100
                )

    # WITHIN-REGIME RANKINGS

    ranking_columns = {
        "absolute_bin2_component_pp":
            "bin2_component_magnitude_rank",

        "absolute_bin3_component_pp":
            "bin3_component_magnitude_rank",

        "absolute_net_component_pp":
            "net_component_magnitude_rank",

        "absolute_interaction_change_pp":
            "loo_influence_rank",
    }

    for source, destination in ranking_columns.items():

        result[destination] = result.groupby(
            "atr_regime"
        )[source].rank(
            method="min",
            ascending=False,
        ).astype(int)

    # RANKING FLAGS

    result["largest_net_component_block"] = (
        result["net_component_magnitude_rank"] == 1
    )

    result["top_two_net_component_blocks"] = (
        result["net_component_magnitude_rank"] <= 2
    )

    result["largest_bin2_component_block"] = (
        result["bin2_component_magnitude_rank"] == 1
    )

    result["largest_bin3_component_block"] = (
        result["bin3_component_magnitude_rank"] == 1
    )

    result["largest_loo_influence_block"] = (
        result["loo_influence_rank"] == 1
    )

    result["influential_is_largest_net_component"] = (
        result["most_influential_block"]
        & result["largest_net_component_block"]
    )

    result = result.sort_values(
        ["atr_regime", "time_block"]
    ).reset_index(drop=True)

    print("Absolute component calculations: PASSED")
    print("Contribution share calculations: PASSED")
    print("Within-regime rankings: PASSED")
    print("Ranking flags: PASSED")

    return result


# ============================================================
# REGIME-LEVEL ATTRIBUTION
# ============================================================

def build_regime_attribution(data):

    print("\nBUILDING REGIME-LEVEL ATTRIBUTION")
    print("=" * 75)

    rows = []

    for regime in EXPECTED_REGIMES:

        subset = data[
            data["atr_regime"] == regime
        ].copy()

        bin2 = subset[
            "bin2_component_pp"
        ].to_numpy(dtype=float)

        bin3 = subset[
            "bin3_component_pp"
        ].to_numpy(dtype=float)

        net = subset[
            "net_component_pp"
        ].to_numpy(dtype=float)

        # NET CONTRIBUTION DISTRIBUTION

        positive_contribution = float(
            net[net > 0].sum()
        )

        negative_contribution = float(
            net[net < 0].sum()
        )

        net_interaction = float(net.sum())

        gross_absolute = float(np.abs(net).sum())

        reconstructed = (
            positive_contribution
            + negative_contribution
        )

        if not np.isclose(
            reconstructed,
            net_interaction,
            atol=TOLERANCE,
            rtol=0,
        ):
            raise ValueError(
                f"Positive/negative reconciliation failed: {regime}"
            )

        # CONCENTRATION

        net_concentration = calculate_concentration(net)

        bin2_concentration = calculate_concentration(bin2)

        bin3_concentration = calculate_concentration(bin3)

        # INFLUENTIAL BLOCK

        influential = subset[
            subset["most_influential_block"]
        ]

        if len(influential) != 1:
            raise ValueError(
                f"Expected one influential block in {regime}."
            )

        influential_block = int(
            influential["time_block"].iloc[0]
        )

        # LARGEST NET COMPONENT

        largest_net = subset.loc[
            subset["absolute_net_component_pp"].idxmax()
        ]

        largest_net_block = int(
            largest_net["time_block"]
        )

        # TOP TWO NET COMPONENTS

        top_two = subset.nlargest(
            2,
            "absolute_net_component_pp",
        )

        top_two_blocks = [
            int(value)
            for value in top_two["time_block"].tolist()
        ]

        # BIN-SPECIFIC LARGEST BLOCKS

        largest_bin2 = int(
            subset.loc[
                subset["absolute_bin2_component_pp"].idxmax(),
                "time_block",
            ]
        )

        largest_bin3 = int(
            subset.loc[
                subset["absolute_bin3_component_pp"].idxmax(),
                "time_block",
            ]
        )

        # LOO INFLUENCE

        largest_loo = int(
            subset.loc[
                subset["absolute_interaction_change_pp"].idxmax(),
                "time_block",
            ]
        )

        # REGIME BASELINE

        baseline = float(
            subset["baseline_interaction_pp"].iloc[0]
        )

        if not np.isclose(
            net_interaction,
            baseline,
            atol=TOLERANCE,
            rtol=0,
        ):
            raise ValueError(
                f"Net interaction differs from baseline: {regime}"
            )

        # POSITIVE / NEGATIVE CONTRIBUTION SHARES

        if gross_absolute > TOLERANCE:

            positive_gross_share = (
                positive_contribution / gross_absolute * 100
            )

            negative_gross_share = (
                abs(negative_contribution) / gross_absolute * 100
            )

            net_to_gross_ratio = (
                net_interaction / gross_absolute
            )

        else:

            positive_gross_share = np.nan
            negative_gross_share = np.nan
            net_to_gross_ratio = np.nan

        # SUMMARY ROW

        rows.append({

            "atr_regime": regime,

            "block_count": len(subset),

            "baseline_interaction_pp": baseline,

            "net_interaction_pp": net_interaction,

            "positive_contribution_pp": positive_contribution,

            "negative_contribution_pp": negative_contribution,

            "gross_absolute_contribution_pp": gross_absolute,

            "positive_gross_share_pct": positive_gross_share,

            "negative_gross_share_pct": negative_gross_share,

            "net_to_gross_ratio": net_to_gross_ratio,

            "largest_net_component_block": largest_net_block,

            "largest_net_component_pp": float(
                largest_net["net_component_pp"]
            ),

            "largest_net_component_share_pct": (
                net_concentration["largest_share_pct"]
            ),

            "top_two_net_component_blocks": top_two_blocks,

            "top_two_net_component_share_pct": (
                net_concentration["top_two_share_pct"]
            ),

            "net_component_hhi": net_concentration["hhi"],

            "effective_net_contributing_blocks": (
                net_concentration["effective_blocks"]
            ),

            "bin2_gross_absolute_component_pp": (
                bin2_concentration["gross_absolute"]
            ),

            "bin2_largest_component_share_pct": (
                bin2_concentration["largest_share_pct"]
            ),

            "bin2_top_two_component_share_pct": (
                bin2_concentration["top_two_share_pct"]
            ),

            "bin2_component_hhi": bin2_concentration["hhi"],

            "bin2_effective_contributing_blocks": (
                bin2_concentration["effective_blocks"]
            ),

            "largest_bin2_component_block": largest_bin2,

            "bin3_gross_absolute_component_pp": (
                bin3_concentration["gross_absolute"]
            ),

            "bin3_largest_component_share_pct": (
                bin3_concentration["largest_share_pct"]
            ),

            "bin3_top_two_component_share_pct": (
                bin3_concentration["top_two_share_pct"]
            ),

            "bin3_component_hhi": bin3_concentration["hhi"],

            "bin3_effective_contributing_blocks": (
                bin3_concentration["effective_blocks"]
            ),

            "largest_bin3_component_block": largest_bin3,

            "v20_7_influential_block": influential_block,

            "largest_loo_influence_block": largest_loo,

            "influential_is_largest_net_component": (
                influential_block == largest_net_block
            ),

            "influential_is_in_top_two_net_components": (
                influential_block in top_two_blocks
            ),

            "influential_loo_change_pp": float(
                influential[
                    "absolute_interaction_change_pp"
                ].iloc[0]
            ),

        })

    return pd.DataFrame(rows)


# ============================================================
# FINAL VALIDATION
# ============================================================

def validate_results(blocks, regimes):

    print("\nVALIDATING V20.9 RESULTS")
    print("=" * 75)

    if len(blocks) != EXPECTED_BLOCKS:
        raise ValueError("Incorrect block output population.")

    if len(regimes) != len(EXPECTED_REGIMES):
        raise ValueError("Incorrect regime output population.")

    for regime in EXPECTED_REGIMES:

        subset = blocks[
            blocks["atr_regime"] == regime
        ]

        summary = regimes[
            regimes["atr_regime"] == regime
        ]

        if len(summary) != 1:
            raise ValueError(
                f"Missing or duplicate regime summary: {regime}"
            )

        row = summary.iloc[0]

        # NET COMPONENT

        net = float(
            subset["net_component_pp"].sum()
        )

        if not np.isclose(
            net,
            row["net_interaction_pp"],
            atol=TOLERANCE,
            rtol=0,
        ):
            raise ValueError(
                f"Net attribution mismatch: {regime}"
            )

        # BIN 2 AND BIN 3 COMPONENTS

        bin2 = float(
            subset["bin2_component_pp"].sum()
        )

        bin3 = float(
            subset["bin3_component_pp"].sum()
        )

        # Net = Bin 3 - Bin 2
        # Bin 2 = Bin 3 - Net

        expected_bin2 = bin3 - net

        if not np.isclose(
            bin2,
            expected_bin2,
            atol=TOLERANCE,
            rtol=0,
        ):
            raise ValueError(
                f"Bin 2 attribution mismatch: {regime}"
            )

        if not np.isfinite(bin3):
            raise ValueError(
                f"Invalid Bin 3 attribution: {regime}"
            )

        # BASELINE RECONCILIATION

        baseline = float(
            row["baseline_interaction_pp"]
        )

        if not np.isclose(
            bin3 - bin2,
            baseline,
            atol=TOLERANCE,
            rtol=0,
        ):
            raise ValueError(
                f"Bin component baseline reconciliation failed: "
                f"{regime}"
            )

        # POSITIVE AND NEGATIVE RECONCILIATION

        positive = float(
            subset.loc[
                subset["net_component_pp"] > 0,
                "net_component_pp",
            ].sum()
        )

        negative = float(
            subset.loc[
                subset["net_component_pp"] < 0,
                "net_component_pp",
            ].sum()
        )

        if not np.isclose(
            positive + negative,
            net,
            atol=TOLERANCE,
            rtol=0,
        ):
            raise ValueError(
                f"Positive/negative reconciliation failed: {regime}"
            )

        # CONCENTRATION SHARE RECONCILIATION

        shares = float(
            subset[
                "absolute_net_component_pp_share_pct"
            ].sum()
        )

        if not np.isclose(
            shares,
            100.0,
            atol=TOLERANCE,
            rtol=0,
        ):
            raise ValueError(
                f"Net component shares do not sum to 100: {regime}"
            )

        # HHI VALIDATION

        hhi = float(row["net_component_hhi"])

        if not 0 < hhi <= 1:
            raise ValueError(
                f"Invalid net HHI: {regime}"
            )

        # EFFECTIVE BLOCK VALIDATION

        effective = float(
            row["effective_net_contributing_blocks"]
        )

        if not (
            1 - TOLERANCE
            <= effective
            <= EXPECTED_REGIME_BLOCKS + TOLERANCE
        ):
            raise ValueError(
                f"Invalid effective block count: {regime}"
            )

        # INFLUENTIAL BLOCK PRESERVATION

        expected_block = EXPECTED_INFLUENTIAL_BLOCKS[regime]

        if (
            int(row["v20_7_influential_block"])
            != expected_block
        ):
            raise ValueError(
                f"V20.7 influential block changed: {regime}"
            )

    print("Block output population: PASSED")
    print("Regime output population: PASSED")
    print("Net contribution reconciliation: PASSED")
    print("Bin 2 attribution reconciliation: PASSED")
    print("Bin 3 attribution validation: PASSED")
    print("Bin component baseline reconciliation: PASSED")
    print("Positive/negative reconciliation: PASSED")
    print("Contribution share reconciliation: PASSED")
    print("HHI validation: PASSED")
    print("Effective block validation: PASSED")
    print("V20.7 influential block preservation: PASSED")


# ============================================================
# SAVE MANIFEST
# ============================================================

def save_manifest(blocks, regimes):

    manifest = {

        "project": "ATLAS",

        "version": "V20.9",

        "analysis": (
            "Regime-level influence and contribution attribution"
        ),

        "input_file": str(INPUT_FILE),

        "output_files": {

            "regime_attribution": str(OUTPUT_REGIME),

            "block_attribution": str(OUTPUT_BLOCKS),

            "manifest": str(OUTPUT_MANIFEST),

        },

        "block_count": len(blocks),

        "regime_count": len(regimes),

        "expected_regime_blocks": EXPECTED_REGIME_BLOCKS,

        "influential_blocks_from_v20_7": (
            EXPECTED_INFLUENTIAL_BLOCKS
        ),

        "method": {

            "positive_contribution": (
                "Sum of positive net block components."
            ),

            "negative_contribution": (
                "Sum of negative net block components, "
                "retaining their negative signs."
            ),

            "gross_absolute_contribution": (
                "Sum of absolute net block components."
            ),

            "largest_component_share": (
                "Largest absolute block component divided by "
                "gross absolute contribution."
            ),

            "top_two_component_share": (
                "Combined absolute contribution of the two "
                "largest blocks divided by gross absolute contribution."
            ),

            "hhi": (
                "Sum of squared shares of absolute block components."
            ),

            "effective_blocks": (
                "Reciprocal of HHI. Describes the equivalent "
                "number of equally sized contributors."
            ),

            "bin_specific_concentration": (
                "Concentration calculated separately for Bin 2 "
                "and Bin 3 components."
            ),

            "component_reconciliation": (
                "Net interaction = Bin 3 component - Bin 2 component."
            ),

            "influence_comparison": (
                "Compares the V20.7 leave-one-out influential block "
                "with the largest net component and top two net "
                "component blocks."
            ),

        },

        "interpretation_limits": [

            "All attribution measures are descriptive.",

            "Gross absolute contribution measures the total "
            "magnitude before positive and negative contributions offset.",

            "HHI measures concentration of absolute contribution, "
            "not statistical significance.",

            "Effective contributing blocks are a descriptive "
            "concentration equivalent, not independent sample size.",

            "Chronological blocks may be dependent.",

            "Leave-one-out influence and component magnitude "
            "measure different properties.",

            "The analysis does not establish causality.",

            "The analysis does not establish predictive power.",

            "The analysis does not establish trading profitability.",

        ],

        "regime_summary": regimes.to_dict(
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
            allow_nan=False,
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 85)

    print(
        "ATLAS V20.9 - REGIME-LEVEL INFLUENCE ATTRIBUTION"
    )

    print("=" * 85)

    data = load_data()

    data = validate_data(data)

    blocks = calculate_block_attribution(data)

    regimes = build_regime_attribution(blocks)

    validate_results(blocks, regimes)

    # SAVE OUTPUTS

    blocks.to_csv(
        OUTPUT_BLOCKS,
        index=False,
    )

    regimes.to_csv(
        OUTPUT_REGIME,
        index=False,
    )

    save_manifest(
        blocks,
        regimes,
    )

    # DISPLAY REGIME SUMMARY

    display_columns = [

        "atr_regime",

        "baseline_interaction_pp",

        "positive_contribution_pp",
        "negative_contribution_pp",

        "gross_absolute_contribution_pp",

        "largest_net_component_block",
        "largest_net_component_share_pct",

        "top_two_net_component_share_pct",

        "net_component_hhi",
        "effective_net_contributing_blocks",

        "v20_7_influential_block",

        "influential_is_largest_net_component",

    ]

    print("\nREGIME-LEVEL ATTRIBUTION")
    print("=" * 125)

    print(
        regimes[display_columns]
        .round(4)
        .to_string(index=False)
    )

    # DISPLAY BLOCK ATTRIBUTION

    block_columns = [

        "atr_regime",
        "time_block",

        "bin2_component_pp",
        "bin3_component_pp",
        "net_component_pp",

        # CORRECTED COLUMN NAME

        "absolute_net_component_pp_share_pct",

        "net_component_magnitude_rank",

        "absolute_interaction_change_pp",
        "loo_influence_rank",

        "most_influential_block",

    ]

    print("\nBLOCK-LEVEL ATTRIBUTION")
    print("=" * 125)

    print(
        blocks[block_columns]
        .round(4)
        .to_string(index=False)
    )

    # OUTPUT FILES

    print("\nOUTPUT FILES")
    print("=" * 75)

    print(OUTPUT_REGIME)
    print(OUTPUT_BLOCKS)
    print(OUTPUT_MANIFEST)

    print("\nV20.9 COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()