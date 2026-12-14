from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data/processed/v19")

V20_2_FILE = BASE_DIR / "v20_2_leave_one_block_out_all.csv"
V20_1_FILE = BASE_DIR / "v20_1_partial_block_overall.csv"

OUTPUT_PRIMARY = BASE_DIR / "v20_3_primary_influence_ranking.csv"
OUTPUT_SUMMARY = BASE_DIR / "v20_3_comparison_summary.csv"
OUTPUT_MANIFEST = BASE_DIR / "v20_3_influence_manifest.json"

PRIMARY_HORIZON = 12
PRIMARY_APPROACH = "From Above"

SIGNIFICANCE_THRESHOLD = 0.05
TOP_N = 4


# ============================================================
# LOAD AND VALIDATE
# ============================================================

def load_data():

    print("=" * 75)
    print("ATLAS V20.3 - INFLUENCE RANKING")
    print("=" * 75)

    print("\nLoading V20.2 results...")
    results = pd.read_csv(V20_2_FILE)

    print("Loading V20.1 baseline...")
    baseline = pd.read_csv(V20_1_FILE)

    required_results = [
        "horizon",
        "approach",
        "excluded_block",
        "interaction_difference_pp",
        "randomization_two_sided_p",
        "holm_two_sided_p",
    ]

    required_baseline = [
        "horizon",
        "approach",
        "interaction_difference_pp",
    ]

    for column in required_results:
        if column not in results.columns:
            raise ValueError(
                f"Missing V20.2 column: {column}"
            )

    for column in required_baseline:
        if column not in baseline.columns:
            raise ValueError(
                f"Missing V20.1 column: {column}"
            )

    if len(results) != 168:
        raise ValueError(
            f"Expected 168 V20.2 rows, got {len(results)}."
        )

    if results[required_results].isna().any().any():
        raise ValueError(
            "Missing values detected in required V20.2 columns."
        )

    if baseline[required_baseline].isna().any().any():
        raise ValueError(
            "Missing values detected in V20.1 baseline."
        )

    if results.duplicated(
        ["horizon", "approach", "excluded_block"]
    ).any():
        raise ValueError(
            "Duplicate V20.2 analysis rows."
        )

    expected_blocks = set(range(28))

    for (horizon, approach), group in results.groupby(
        ["horizon", "approach"]
    ):

        if set(group["excluded_block"]) != expected_blocks:
            raise ValueError(
                f"Incomplete block exclusions: "
                f"{horizon}, {approach}"
            )

    if baseline.duplicated(
        ["horizon", "approach"]
    ).any():
        raise ValueError(
            "Duplicate V20.1 baseline comparisons."
        )

    expected_comparisons = {
        (3, "From Above"),
        (3, "From Below"),
        (6, "From Above"),
        (6, "From Below"),
        (12, "From Above"),
        (12, "From Below"),
    }

    actual_comparisons = set(
        zip(results["horizon"], results["approach"])
    )

    if actual_comparisons != expected_comparisons:
        raise ValueError(
            "Unexpected comparison combinations."
        )

    if set(
        zip(baseline["horizon"], baseline["approach"])
    ) != expected_comparisons:
        raise ValueError(
            "V20.1 baseline comparison combinations do not match."
        )

    print("V20.2 row validation: PASSED")
    print("Block coverage validation: PASSED")
    print("Baseline validation: PASSED")
    print("Six-comparison validation: PASSED")

    return results, baseline


# ============================================================
# PRIMARY COMPARISON
# ============================================================

def primary_influence_ranking(results, baseline):

    print("\nPRIMARY COMPARISON")
    print("-" * 75)

    primary = results[
        (results["horizon"] == PRIMARY_HORIZON)
        & (results["approach"] == PRIMARY_APPROACH)
    ].copy()

    baseline_primary = baseline[
        (baseline["horizon"] == PRIMARY_HORIZON)
        & (baseline["approach"] == PRIMARY_APPROACH)
    ]

    if len(primary) != 28:
        raise ValueError(
            "Expected 28 primary comparison rows."
        )

    if len(baseline_primary) != 1:
        raise ValueError(
            "Could not identify unique primary baseline."
        )

    baseline_effect = float(
        baseline_primary.iloc[0]["interaction_difference_pp"]
    )

    primary["baseline_interaction_pp"] = baseline_effect

    primary["effect_change_pp"] = (
        primary["interaction_difference_pp"]
        - baseline_effect
    )

    primary["absolute_influence_pp"] = (
        primary["effect_change_pp"].abs()
    )

    primary["holm_significant"] = (
        primary["holm_two_sided_p"]
        < SIGNIFICANCE_THRESHOLD
    )

    primary["significance_lost"] = (
        ~primary["holm_significant"]
    )

    primary = primary.sort_values(
        "absolute_influence_pp",
        ascending=False,
    ).reset_index(drop=True)

    ranking = primary[
        [
            "excluded_block",
            "interaction_difference_pp",
            "effect_change_pp",
            "absolute_influence_pp",
            "randomization_two_sided_p",
            "holm_two_sided_p",
            "holm_significant",
        ]
    ].copy()

    print(
        "V20.1 baseline interaction:",
        round(baseline_effect, 4),
        "pp",
    )

    print("\nTOP FOUR MOST INFLUENTIAL BLOCKS")

    print(
        ranking.head(TOP_N).round(4).to_string(index=False)
    )

    strongest = primary.loc[
        primary["interaction_difference_pp"].idxmin()
    ]

    weakest = primary.loc[
        primary["interaction_difference_pp"].idxmax()
    ]

    print("\nSTRONGEST NEGATIVE INTERACTION")

    print(
        "Excluded block:",
        int(strongest["excluded_block"])
    )

    print(
        "Interaction:",
        round(strongest["interaction_difference_pp"], 4),
        "pp",
    )

    print(
        "Holm p-value:",
        round(strongest["holm_two_sided_p"], 4),
    )

    print("\nWEAKEST NEGATIVE INTERACTION")

    print(
        "Excluded block:",
        int(weakest["excluded_block"])
    )

    print(
        "Interaction:",
        round(weakest["interaction_difference_pp"], 4),
        "pp",
    )

    print(
        "Holm p-value:",
        round(weakest["holm_two_sided_p"], 4),
    )

    losses = primary[
        primary["significance_lost"]
    ].sort_values(
        "holm_two_sided_p",
        ascending=False,
    )

    print("\nEXCLUSIONS THAT LOST HOLM SIGNIFICANCE")

    if losses.empty:
        print("None.")
    else:
        print(
            losses[
                [
                    "excluded_block",
                    "interaction_difference_pp",
                    "holm_two_sided_p",
                ]
            ].round(4).to_string(index=False)
        )

    return ranking, primary, losses


# ============================================================
# SIX-COMPARISON SUMMARY
# ============================================================

def create_comparison_summary(results, baseline):

    print("\nSIX-COMPARISON SUMMARY")
    print("=" * 75)

    baseline_subset = baseline[
        [
            "horizon",
            "approach",
            "interaction_difference_pp",
        ]
    ].rename(
        columns={
            "interaction_difference_pp":
                "v20_1_baseline_interaction_pp"
        }
    )

    merged = results.merge(
        baseline_subset,
        on=["horizon", "approach"],
        validate="many_to_one",
    )

    rows = []

    for (horizon, approach), group in merged.groupby(
        ["horizon", "approach"]
    ):

        effects = group[
            "interaction_difference_pp"
        ].to_numpy()

        baseline_effect = float(
            group["v20_1_baseline_interaction_pp"].iloc[0]
        )

        changes = effects - baseline_effect

        adjusted_p = group[
            "holm_two_sided_p"
        ].to_numpy()

        raw_p = group[
            "randomization_two_sided_p"
        ].to_numpy()

        significant = adjusted_p < SIGNIFICANCE_THRESHOLD

        rows.append({

            "horizon": int(horizon),

            "approach": approach,

            "analyses": len(group),

            "mean_interaction_pp": float(
                np.mean(effects)
            ),

            "median_interaction_pp": float(
                np.median(effects)
            ),

            "minimum_interaction_pp": float(
                np.min(effects)
            ),

            "maximum_interaction_pp": float(
                np.max(effects)
            ),

            "negative_analyses": int(
                np.sum(effects < 0)
            ),

            "positive_analyses": int(
                np.sum(effects > 0)
            ),

            "maximum_absolute_effect_change_pp": float(
                np.max(np.abs(changes))
            ),

            "minimum_raw_p": float(
                np.min(raw_p)
            ),

            "maximum_raw_p": float(
                np.max(raw_p)
            ),

            "holm_significant_analyses": int(
                np.sum(significant)
            ),

        })

    summary = pd.DataFrame(rows)

    print(summary.round(4).to_string(index=False))

    return summary


# ============================================================
# SAVE MANIFEST
# ============================================================

def save_manifest(ranking, primary, losses, summary):

    manifest = {

        "project": "ATLAS",

        "version": "V20.3",

        "analysis": "Leave-one-block-out influence ranking",

        "source_files": {
            "v20_2": str(V20_2_FILE),
            "v20_1_baseline": str(V20_1_FILE),
        },

        "primary_comparison": {

            "horizon": PRIMARY_HORIZON,

            "approach": PRIMARY_APPROACH,

            "analyses": len(primary),

            "negative_interactions": int(
                (primary["interaction_difference_pp"] < 0).sum()
            ),

            "positive_interactions": int(
                (primary["interaction_difference_pp"] > 0).sum()
            ),

            "mean_interaction_pp": float(
                primary["interaction_difference_pp"].mean()
            ),

            "median_interaction_pp": float(
                primary["interaction_difference_pp"].median()
            ),

            "most_influential_blocks": [
                int(value)
                for value in ranking.head(TOP_N)["excluded_block"]
            ],

            "significance_lost_blocks": [
                int(value)
                for value in losses["excluded_block"]
            ],

            "holm_significant_analyses": int(
                (primary["holm_two_sided_p"] < 0.05).sum()
            ),

        },

        "interpretation_limitations": [

            "Leave-one-block-out analyses overlap heavily.",

            "Influence ranking is descriptive.",

            "The ranking does not establish independent replication.",

            "Randomization significance does not establish profitability.",

            "Chronological bootstrap uncertainty remains unresolved.",

        ],

        "comparison_count": len(summary),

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

    results, baseline = load_data()

    ranking, primary, losses = primary_influence_ranking(
        results,
        baseline,
    )

    summary = create_comparison_summary(
        results,
        baseline,
    )

    ranking.to_csv(
        OUTPUT_PRIMARY,
        index=False,
    )

    summary.to_csv(
        OUTPUT_SUMMARY,
        index=False,
    )

    save_manifest(
        ranking,
        primary,
        losses,
        summary,
    )

    print("\nOUTPUT FILES")
    print("=" * 75)

    print(OUTPUT_PRIMARY)
    print(OUTPUT_SUMMARY)
    print(OUTPUT_MANIFEST)

    print("\nV20.3 COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()