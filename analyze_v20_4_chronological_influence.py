from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data/processed/v19")

MARKET_FILE = BASE_DIR / "validation_market_v19.csv"

ACTUAL_FILE = BASE_DIR / "validation_actual_interactions_v19.csv"

CONTROL_FILE = BASE_DIR / "validation_random_interactions_v19.csv"

BASELINE_FILE = BASE_DIR / "v20_1_partial_block_overall.csv"

OUTPUT_BLOCKS = BASE_DIR / "v20_4_chronological_blocks.csv"

OUTPUT_SUMMARY = BASE_DIR / "v20_4_chronological_summary.csv"

OUTPUT_MANIFEST = BASE_DIR / "v20_4_chronological_manifest.json"


VALIDATION_START_INDEX = 94932

BLOCK_SIZE = 1440

COMPLETE_BLOCKS = list(range(28))

EXCLUDED_PARTIAL_BLOCK = 28

EXPECTED_REPEATS = 999

PRIMARY_HORIZON = 12

PRIMARY_APPROACH = "From Above"

VOLATILITY_BINS = [0, 1, 2, 3]

COMPARISON_BINS = [2, 3]

SIGNIFICANT_BLOCKS_OF_INTEREST = [16, 26]

TOLERANCE = 1e-9


# ============================================================
# LOAD MARKET DATA
# ============================================================

def load_market():

    print("\nLOADING VALIDATION MARKET DATA")
    print("=" * 75)

    market = pd.read_csv(MARKET_FILE)

    required = [
        "time",
        "open",
        "high",
        "low",
        "close",
        "atr_14",
    ]

    for column in required:

        if column not in market.columns:
            raise ValueError(
                f"Missing market column: {column}"
            )

    market["time"] = pd.to_datetime(
        market["time"],
        utc=True,
    )

    market = market.reset_index(drop=True)

    market["original_index"] = (
        np.arange(len(market))
        + VALIDATION_START_INDEX
    )

    market["time_block"] = (
        (
            market["original_index"]
            - VALIDATION_START_INDEX
        ) // BLOCK_SIZE
    ).astype(int)

    if market["original_index"].duplicated().any():
        raise ValueError(
            "Duplicate original market indices."
        )

    if market["time"].isna().any():
        raise ValueError(
            "Invalid market timestamps."
        )

    if not market["time"].is_monotonic_increasing:
        raise ValueError(
            "Market timestamps are not chronological."
        )

    if (market["atr_14"] <= 0).any():
        raise ValueError(
            "Non-positive ATR detected."
        )

    if len(market) != 40686:
        raise ValueError(
            f"Expected 40686 validation candles, got {len(market)}."
        )

    print("Validation candles:", len(market))

    print(
        "First timestamp:",
        market["time"].iloc[0],
    )

    print(
        "Last timestamp:",
        market["time"].iloc[-1],
    )

    return market


# ============================================================
# LOAD ACTUAL AND RANDOMIZED DATA
# ============================================================

def load_interactions():

    print("\nLOADING INTERACTION DATA")
    print("=" * 75)

    actual = pd.read_csv(ACTUAL_FILE)

    controls = pd.read_csv(CONTROL_FILE)

    baseline = pd.read_csv(BASELINE_FILE)

    print("Actual aggregation rows:", len(actual))

    print("Randomized aggregation rows:", len(controls))

    print("Baseline rows:", len(baseline))

    required_actual = [
        "horizon",
        "approach",
        "time_block",
        "volatility_bin",
        "observations",
        "entered_count",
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

    required_baseline = [
        "horizon",
        "approach",
        "interaction_difference_pp",
    ]

    for column in required_baseline:

        if column not in baseline.columns:
            raise ValueError(
                f"Missing baseline column: {column}"
            )

    return actual, controls, baseline


# ============================================================
# VALIDATE INPUT DATA
# ============================================================

def validate_inputs(actual, controls, market):

    print("\nVALIDATING INPUT DATA")
    print("=" * 75)

    actual = actual.copy()

    controls = controls.copy()

    integer_columns = [
        "horizon",
        "time_block",
        "volatility_bin",
        "observations",
        "entered_count",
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

            if not np.all(
                values == np.floor(values)
            ):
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
    # VALIDATE CHRONOLOGICAL BLOCK IDENTIFIERS
    # --------------------------------------------------------

    print("\nChecking chronological block identifiers...")

    allowed_blocks = (
        set(COMPLETE_BLOCKS)
        | {EXCLUDED_PARTIAL_BLOCK}
    )

    actual_blocks = set(
        actual["time_block"].unique()
    )

    control_blocks = set(
        controls["time_block"].unique()
    )

    if not actual_blocks.issubset(allowed_blocks):
        raise ValueError(
            f"Unexpected actual block identifiers: "
            f"{sorted(actual_blocks - allowed_blocks)}"
        )

    if not control_blocks.issubset(allowed_blocks):
        raise ValueError(
            f"Unexpected randomized block identifiers: "
            f"{sorted(control_blocks - allowed_blocks)}"
        )

    # --------------------------------------------------------
    # EXCLUDE PARTIAL BLOCK 28
    # --------------------------------------------------------

    actual_partial_rows = int(
        (
            actual["time_block"]
            == EXCLUDED_PARTIAL_BLOCK
        ).sum()
    )

    control_partial_rows = int(
        (
            controls["time_block"]
            == EXCLUDED_PARTIAL_BLOCK
        ).sum()
    )

    actual_partial_observations = int(
        actual.loc[
            actual["time_block"] == EXCLUDED_PARTIAL_BLOCK,
            "observations",
        ].sum()
    )

    control_partial_observations = int(
        controls.loc[
            controls["time_block"] == EXCLUDED_PARTIAL_BLOCK,
            "observations",
        ].sum()
    )

    print(
        "Actual partial-block aggregation rows:",
        actual_partial_rows,
    )

    print(
        "Randomized partial-block aggregation rows:",
        f"{control_partial_rows:,}",
    )

    print(
        "Actual partial-block observations:",
        actual_partial_observations,
    )

    print(
        "Randomized partial-block observations:",
        f"{control_partial_observations:,}",
    )

    actual = actual[
        actual["time_block"].isin(COMPLETE_BLOCKS)
    ].copy()

    controls = controls[
        controls["time_block"].isin(COMPLETE_BLOCKS)
    ].copy()

    print("\nPartial block exclusion: PASSED")

    # --------------------------------------------------------
    # PRIMARY COMPARISON SELECTION
    # --------------------------------------------------------

    actual_primary = actual[
        (actual["horizon"] == PRIMARY_HORIZON)
        & (actual["approach"] == PRIMARY_APPROACH)
    ].copy()

    controls_primary = controls[
        (controls["horizon"] == PRIMARY_HORIZON)
        & (controls["approach"] == PRIMARY_APPROACH)
    ].copy()

    if actual_primary.empty or controls_primary.empty:
        raise ValueError(
            "Primary comparison is missing."
        )

    # --------------------------------------------------------
    # BLOCK VALIDATION
    # --------------------------------------------------------

    if set(actual_primary["time_block"].unique()) != set(
        COMPLETE_BLOCKS
    ):
        raise ValueError(
            "Unexpected actual complete block population."
        )

    if set(controls_primary["time_block"].unique()) != set(
        COMPLETE_BLOCKS
    ):
        raise ValueError(
            "Unexpected randomized complete block population."
        )

    if EXCLUDED_PARTIAL_BLOCK in set(
        actual_primary["time_block"].unique()
    ):
        raise ValueError(
            "Partial block 28 must not be present in actual data."
        )

    if EXCLUDED_PARTIAL_BLOCK in set(
        controls_primary["time_block"].unique()
    ):
        raise ValueError(
            "Partial block 28 must not be present in randomized data."
        )

    # --------------------------------------------------------
    # CATEGORY VALIDATION
    # --------------------------------------------------------

    if not set(
        actual_primary["volatility_bin"].unique()
    ).issubset(VOLATILITY_BINS):

        raise ValueError(
            "Unexpected actual volatility category."
        )

    if not set(
        controls_primary["volatility_bin"].unique()
    ).issubset(VOLATILITY_BINS):

        raise ValueError(
            "Unexpected control volatility category."
        )

    # --------------------------------------------------------
    # COUNT INTEGRITY
    # --------------------------------------------------------

    for name, frame in [
        ("actual", actual_primary),
        ("controls", controls_primary),
    ]:

        if (frame["observations"] <= 0).any():
            raise ValueError(
                f"Non-positive observations in {name}."
            )

        if (frame["entered_count"] < 0).any():
            raise ValueError(
                f"Negative entry counts in {name}."
            )

        if (
            frame["entered_count"]
            > frame["observations"]
        ).any():

            raise ValueError(
                f"Entry count exceeds observations in {name}."
            )

    # --------------------------------------------------------
    # UNIQUENESS
    # --------------------------------------------------------

    actual_keys = [
        "time_block",
        "volatility_bin",
    ]

    control_keys = [
        "repeat",
        "time_block",
        "volatility_bin",
    ]

    if actual_primary.duplicated(actual_keys).any():
        raise ValueError(
            "Duplicate actual primary block/bin groups."
        )

    if controls_primary.duplicated(control_keys).any():
        raise ValueError(
            "Duplicate randomized primary block/bin groups."
        )

    # --------------------------------------------------------
    # REPEAT VALIDATION
    # --------------------------------------------------------

    expected_repeats = set(
        range(1, EXPECTED_REPEATS + 1)
    )

    observed_repeats = set(
        controls_primary["repeat"].unique()
    )

    if observed_repeats != expected_repeats:
        raise ValueError(
            "Expected exactly 999 randomized repeats."
        )

    # --------------------------------------------------------
    # EXACT POPULATION MATCHING
    # --------------------------------------------------------

    print("\nChecking exact population matching...")

    actual_population = (
        actual_primary[
            [
                "time_block",
                "volatility_bin",
                "observations",
            ]
        ]
        .sort_values(
            ["time_block", "volatility_bin"]
        )
        .reset_index(drop=True)
    )

    for repeat in range(
        1,
        EXPECTED_REPEATS + 1,
    ):

        current = (
            controls_primary[
                controls_primary["repeat"] == repeat
            ][
                [
                    "time_block",
                    "volatility_bin",
                    "observations",
                ]
            ]
            .sort_values(
                ["time_block", "volatility_bin"]
            )
            .reset_index(drop=True)
        )

        if not current.equals(actual_population):
            raise ValueError(
                f"Population mismatch in repeat {repeat}."
            )

    print("Primary comparison validation: PASSED")
    print("Block validation: PASSED")
    print("Volatility validation: PASSED")
    print("Repeat validation: PASSED")
    print("Population matching: PASSED")

    return actual_primary, controls_primary


# ============================================================
# BUILD CHRONOLOGICAL BLOCK METADATA
# ============================================================

def build_block_metadata(market):

    print("\nBUILDING CHRONOLOGICAL BLOCK METADATA")
    print("=" * 75)

    rows = []

    for block in COMPLETE_BLOCKS:

        current = market[
            market["time_block"] == block
        ]

        expected_candles = BLOCK_SIZE

        if len(current) != expected_candles:
            raise ValueError(
                f"Block {block} has {len(current)} candles."
            )

        rows.append({

            "time_block": block,

            "market_candles": len(current),

            "start_time_utc": (
                current["time"].min().isoformat()
            ),

            "end_time_utc": (
                current["time"].max().isoformat()
            ),

            "mean_atr": float(
                current["atr_14"].mean()
            ),

            "median_atr": float(
                current["atr_14"].median()
            ),

            "q75_atr": float(
                current["atr_14"].quantile(0.75)
            ),

            "q90_atr": float(
                current["atr_14"].quantile(0.90)
            ),

            "maximum_atr": float(
                current["atr_14"].max()
            ),

        })

    metadata = pd.DataFrame(rows)

    if len(metadata) != 28:
        raise ValueError(
            "Expected exactly 28 complete blocks."
        )

    print("Complete blocks:", len(metadata))

    print("Candles per complete block:", BLOCK_SIZE)

    return metadata


# ============================================================
# ACTUAL VOLATILITY DISTRIBUTION
# ============================================================

def calculate_volatility_distribution(actual):

    counts = (
        actual.groupby(
            ["time_block", "volatility_bin"]
        )["observations"]
        .sum()
        .unstack(fill_value=0)
    )

    counts = counts.reindex(
        index=COMPLETE_BLOCKS,
        columns=VOLATILITY_BINS,
        fill_value=0,
    )

    counts.columns = [
        f"bin{column}_observations"
        for column in counts.columns
    ]

    counts["total_observations"] = (
        counts.sum(axis=1)
    )

    for bin_id in VOLATILITY_BINS:

        counts[f"bin{bin_id}_share_pct"] = (
            counts[f"bin{bin_id}_observations"]
            / counts["total_observations"]
            * 100
        )

    return counts.reset_index()


# ============================================================
# BLOCK-LEVEL ACTUAL AND RANDOMIZED ENTRY RATES
# ============================================================

def calculate_block_rates(actual, controls):

    print("\nCALCULATING BLOCK-LEVEL ENTRY RATES")
    print("=" * 75)

    # --------------------------------------------------------
    # ACTUAL RATES
    # --------------------------------------------------------

    actual_rates = actual.copy()

    actual_rates["actual_entry_rate_pct"] = (
        actual_rates["entered_count"]
        / actual_rates["observations"]
        * 100
    )

    actual_rates = actual_rates[
        [
            "time_block",
            "volatility_bin",
            "observations",
            "entered_count",
            "actual_entry_rate_pct",
        ]
    ]

    # --------------------------------------------------------
    # RANDOMIZED RATES
    # --------------------------------------------------------

    controls = controls.copy()

    controls["random_entry_rate_pct"] = (
        controls["entered_count"]
        / controls["observations"]
        * 100
    )

    random_rates = (
        controls.groupby(
            ["time_block", "volatility_bin"]
        )
        .agg(
            random_mean_rate_pct=(
                "random_entry_rate_pct",
                "mean",
            ),
            random_sd_rate_pct=(
                "random_entry_rate_pct",
                "std",
            ),
            random_min_rate_pct=(
                "random_entry_rate_pct",
                "min",
            ),
            random_max_rate_pct=(
                "random_entry_rate_pct",
                "max",
            ),
        )
        .reset_index()
    )

    # --------------------------------------------------------
    # COMBINE
    # --------------------------------------------------------

    combined = actual_rates.merge(
        random_rates,
        on=[
            "time_block",
            "volatility_bin",
        ],
        how="left",
        validate="one_to_one",
    )

    if combined["random_mean_rate_pct"].isna().any():
        raise ValueError(
            "Missing randomized block/bin rates."
        )

    combined["entry_difference_pp"] = (
        combined["actual_entry_rate_pct"]
        - combined["random_mean_rate_pct"]
    )

    return combined


# ============================================================
# POOLED INTERACTION AND BLOCK CONTRIBUTIONS
# ============================================================

def calculate_contributions(block_rates, controls):

    print("\nCALCULATING POOLED INTERACTION CONTRIBUTIONS")
    print("=" * 75)

    comparison = block_rates[
        block_rates["volatility_bin"].isin(
            COMPARISON_BINS
        )
    ].copy()

    rows = []

    # --------------------------------------------------------
    # TOTAL POPULATIONS BY VOLATILITY BIN
    # --------------------------------------------------------

    bin_totals = {}

    for bin_id in COMPARISON_BINS:

        subset = comparison[
            comparison["volatility_bin"] == bin_id
        ]

        total_observations = int(
            subset["observations"].sum()
        )

        if total_observations <= 0:
            raise ValueError(
                f"No observations in bin {bin_id}."
            )

        bin_totals[bin_id] = total_observations

    # --------------------------------------------------------
    # CONTRIBUTION DECOMPOSITION
    # --------------------------------------------------------

    for block in COMPLETE_BLOCKS:

        row = {
            "time_block": block,
        }

        contribution = 0.0

        for bin_id in COMPARISON_BINS:

            subset = comparison[
                (comparison["time_block"] == block)
                & (
                    comparison["volatility_bin"]
                    == bin_id
                )
            ]

            if len(subset) != 1:
                raise ValueError(
                    f"Missing block/bin combination: "
                    f"{block}, {bin_id}"
                )

            item = subset.iloc[0]

            observations = int(
                item["observations"]
            )

            weight = (
                observations
                / bin_totals[bin_id]
            )

            difference = float(
                item["entry_difference_pp"]
            )

            weighted_contribution = (
                weight * difference
            )

            if bin_id == 2:

                contribution -= weighted_contribution

            else:

                contribution += weighted_contribution

            row[f"bin{bin_id}_weight"] = weight

            row[f"bin{bin_id}_difference_pp"] = difference

            row[f"bin{bin_id}_weighted_contribution_pp"] = (
                weighted_contribution
            )

        row["interaction_contribution_pp"] = contribution

        rows.append(row)

    contributions = pd.DataFrame(rows)

    # --------------------------------------------------------
    # POOLED INTERACTION
    # --------------------------------------------------------

    pooled_actual_rates = {}

    pooled_random_rates = {}

    for bin_id in COMPARISON_BINS:

        subset = comparison[
            comparison["volatility_bin"] == bin_id
        ]

        actual_successes = int(
            subset["entered_count"].sum()
        )

        observations = int(
            subset["observations"].sum()
        )

        pooled_actual_rates[bin_id] = (
            actual_successes / observations * 100
        )

        control_bin = controls[
            controls["volatility_bin"] == bin_id
        ]

        repeat_rates = (
            control_bin.groupby("repeat")
            .agg(
                successes=("entered_count", "sum"),
                observations=("observations", "sum"),
            )
        )

        if len(repeat_rates) != EXPECTED_REPEATS:
            raise ValueError(
                f"Incorrect repeat count for bin {bin_id}."
            )

        pooled_random_rates[bin_id] = (
            repeat_rates["successes"]
            / repeat_rates["observations"]
            * 100
        )

    bin2_difference = (
        pooled_actual_rates[2]
        - pooled_random_rates[2].mean()
    )

    bin3_difference = (
        pooled_actual_rates[3]
        - pooled_random_rates[3].mean()
    )

    pooled_interaction = (
        bin3_difference - bin2_difference
    )

    contribution_sum = float(
        contributions[
            "interaction_contribution_pp"
        ].sum()
    )

    print("Pooled bin 2 difference:", round(bin2_difference, 6), "pp")

    print("Pooled bin 3 difference:", round(bin3_difference, 6), "pp")

    print("Pooled interaction:", round(pooled_interaction, 6), "pp")

    print("Sum of block contributions:", round(contribution_sum, 6), "pp")

    if not np.isclose(
        pooled_interaction,
        contribution_sum,
        atol=1e-7,
        rtol=0,
    ):

        raise ValueError(
            "Block contribution decomposition does not reproduce "
            "the pooled interaction."
        )

    print("Contribution reconciliation: PASSED")

    return (
        contributions,
        pooled_interaction,
        bin2_difference,
        bin3_difference,
    )


# ============================================================
# CREATE FINAL BLOCK TABLE
# ============================================================

def build_final_block_table(
    metadata,
    volatility,
    block_rates,
    contributions,
):

    final = metadata.merge(
        volatility,
        on="time_block",
        validate="one_to_one",
    )

    final = final.merge(
        contributions,
        on="time_block",
        validate="one_to_one",
    )

    for bin_id in COMPARISON_BINS:

        subset = block_rates[
            block_rates["volatility_bin"] == bin_id
        ][
            [
                "time_block",
                "observations",
                "actual_entry_rate_pct",
                "random_mean_rate_pct",
                "random_sd_rate_pct",
                "entry_difference_pp",
            ]
        ].rename(
            columns={
                "observations":
                    f"bin{bin_id}_entry_observations",

                "actual_entry_rate_pct":
                    f"bin{bin_id}_actual_entry_pct",

                "random_mean_rate_pct":
                    f"bin{bin_id}_random_entry_pct",

                "random_sd_rate_pct":
                    f"bin{bin_id}_random_sd_pct",

                "entry_difference_pp":
                    f"bin{bin_id}_difference_pp",
            }
        )

        final = final.merge(
            subset,
            on="time_block",
            validate="one_to_one",
        )

    final["special_interest"] = final[
        "time_block"
    ].isin(
        SIGNIFICANT_BLOCKS_OF_INTEREST
    )

    final = final.sort_values(
        "time_block"
    ).reset_index(drop=True)

    return final


# ============================================================
# SUMMARY
# ============================================================

def create_summary(final, pooled_interaction):

    print("\nCHRONOLOGICAL INFLUENCE SUMMARY")
    print("=" * 75)

    contribution = final[
        "interaction_contribution_pp"
    ]

    rows = [

        {
            "metric": "Pooled interaction",
            "value": pooled_interaction,
        },

        {
            "metric": "Sum of block contributions",
            "value": contribution.sum(),
        },

        {
            "metric": "Mean block contribution",
            "value": contribution.mean(),
        },

        {
            "metric": "Median block contribution",
            "value": contribution.median(),
        },

        {
            "metric": "Negative contribution blocks",
            "value": int((contribution < 0).sum()),
        },

        {
            "metric": "Positive contribution blocks",
            "value": int((contribution > 0).sum()),
        },

        {
            "metric": "Zero contribution blocks",
            "value": int((contribution == 0).sum()),
        },

        {
            "metric": "Largest positive contribution",
            "value": contribution.max(),
        },

        {
            "metric": "Largest negative contribution",
            "value": contribution.min(),
        },

    ]

    summary = pd.DataFrame(rows)

    print(summary.to_string(index=False))

    print("\nBLOCK CONTRIBUTION RANKING")

    ranking = final[
        [
            "time_block",
            "start_time_utc",
            "end_time_utc",
            "mean_atr",
            "bin2_difference_pp",
            "bin3_difference_pp",
            "interaction_contribution_pp",
        ]
    ].sort_values(
        "interaction_contribution_pp",
        ascending=True,
    )

    print(
        ranking.round(4).to_string(index=False)
    )

    print("\nBLOCKS 16 AND 26")

    special = final[
        final["time_block"].isin(
            SIGNIFICANT_BLOCKS_OF_INTEREST
        )
    ][
        [
            "time_block",
            "start_time_utc",
            "end_time_utc",
            "market_candles",
            "total_observations",
            "bin2_share_pct",
            "bin3_share_pct",
            "mean_atr",
            "median_atr",
            "q90_atr",
            "bin2_difference_pp",
            "bin3_difference_pp",
            "interaction_contribution_pp",
        ]
    ]

    print(
        special.round(4).to_string(index=False)
    )

    return summary, ranking, special


# ============================================================
# BASELINE RECONCILIATION
# ============================================================

def compare_baseline(
    baseline,
    pooled_interaction,
):

    print("\nV20.1 BASELINE RECONCILIATION")
    print("=" * 75)

    primary = baseline[
        (baseline["horizon"] == PRIMARY_HORIZON)
        & (baseline["approach"] == PRIMARY_APPROACH)
    ]

    if len(primary) != 1:
        raise ValueError(
            "Could not identify V20.1 primary baseline."
        )

    baseline_value = float(
        primary.iloc[0]["interaction_difference_pp"]
    )

    difference = (
        pooled_interaction - baseline_value
    )

    print(
        "V20.1 primary interaction:",
        round(baseline_value, 6),
        "pp",
    )

    print(
        "V20.4 recomputed interaction:",
        round(pooled_interaction, 6),
        "pp",
    )

    print(
        "Difference:",
        round(difference, 9),
        "pp",
    )

    if abs(difference) > 1e-6:

        raise ValueError(
            "V20.4 pooled interaction does not match V20.1."
        )

    print("V20.1 baseline reconciliation: PASSED")

    return baseline_value, difference


# ============================================================
# SAVE MANIFEST
# ============================================================

def save_manifest(
    final,
    pooled_interaction,
    baseline_value,
    baseline_difference,
):

    manifest = {

        "project": "ATLAS",

        "version": "V20.4",

        "analysis": "Chronological block influence and contribution analysis",

        "primary_comparison": {

            "horizon": PRIMARY_HORIZON,

            "approach": PRIMARY_APPROACH,

            "volatility_bins": COMPARISON_BINS,

        },

        "block_configuration": {

            "validation_start_index": VALIDATION_START_INDEX,

            "block_size_candles": BLOCK_SIZE,

            "complete_blocks": len(COMPLETE_BLOCKS),

            "excluded_partial_block": EXCLUDED_PARTIAL_BLOCK,

        },

        "randomization_repeats": EXPECTED_REPEATS,

        "pooled_interaction_pp": float(
            pooled_interaction
        ),

        "v20_1_baseline_interaction_pp": float(
            baseline_value
        ),

        "baseline_difference_pp": float(
            baseline_difference
        ),

        "block_contribution_sum_pp": float(
            final["interaction_contribution_pp"].sum()
        ),

        "special_blocks_examined": SIGNIFICANT_BLOCKS_OF_INTEREST,

        "interpretation_limitations": [

            "Block contributions are descriptive decompositions.",

            "Chronological blocks are not necessarily independent.",

            "Block-level differences are not independent replications.",

            "Contribution magnitude depends on volatility-bin population weights.",

            "This analysis does not establish causality.",

            "This analysis does not establish profitability.",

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
        "ATLAS V20.4 - CHRONOLOGICAL BLOCK INFLUENCE ANALYSIS"
    )

    print("=" * 85)

    market = load_market()

    actual, controls, baseline = load_interactions()

    actual, controls = validate_inputs(
        actual,
        controls,
        market,
    )

    metadata = build_block_metadata(
        market
    )

    volatility = calculate_volatility_distribution(
        actual
    )

    block_rates = calculate_block_rates(
        actual,
        controls,
    )

    (
        contributions,
        pooled_interaction,
        bin2_difference,
        bin3_difference,
    ) = calculate_contributions(
        block_rates,
        controls,
    )

    final = build_final_block_table(
        metadata,
        volatility,
        block_rates,
        contributions,
    )

    summary, ranking, special = create_summary(
        final,
        pooled_interaction,
    )

    baseline_value, baseline_difference = compare_baseline(
        baseline,
        pooled_interaction,
    )

    final.to_csv(
        OUTPUT_BLOCKS,
        index=False,
    )

    summary.to_csv(
        OUTPUT_SUMMARY,
        index=False,
    )

    save_manifest(
        final,
        pooled_interaction,
        baseline_value,
        baseline_difference,
    )

    print("\nOUTPUT FILES")
    print("=" * 75)

    print(OUTPUT_BLOCKS)

    print(OUTPUT_SUMMARY)

    print(OUTPUT_MANIFEST)

    print("\nV20.4 COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()