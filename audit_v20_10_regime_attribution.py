from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data/processed/v19")

INPUT_V20_5 = BASE_DIR / "v20_5_regime_blocks.csv"
INPUT_V20_6 = BASE_DIR / "v20_6_regime_leave_one_out.csv"
INPUT_V20_7 = BASE_DIR / "v20_7_block_influence.csv"
INPUT_V20_8 = BASE_DIR / "v20_8_component_decomposition.csv"
INPUT_V20_9_BLOCKS = BASE_DIR / "v20_9_block_attribution.csv"
INPUT_V20_9_REGIMES = BASE_DIR / "v20_9_regime_attribution.csv"

OUTPUT_COMPONENT_AUDIT = BASE_DIR / "v20_10_component_audit.csv"
OUTPUT_REGIME_AUDIT = BASE_DIR / "v20_10_regime_audit.csv"
OUTPUT_LOO_SENSITIVITY = BASE_DIR / "v20_10_loo_sensitivity.csv"
OUTPUT_MANIFEST = BASE_DIR / "v20_10_audit_manifest.json"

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
# GENERAL HELPERS
# ============================================================

def check_close(actual, expected, label):

    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)

    if actual.shape != expected.shape:
        raise ValueError(
            f"{label}: shape mismatch "
            f"{actual.shape} != {expected.shape}"
        )

    if not np.isfinite(actual).all():
        raise ValueError(
            f"{label}: non-finite actual values."
        )

    if not np.isfinite(expected).all():
        raise ValueError(
            f"{label}: non-finite expected values."
        )

    if not np.allclose(
        actual,
        expected,
        atol=TOLERANCE,
        rtol=0,
    ):
        difference = np.abs(actual - expected)

        raise ValueError(
            f"{label}: numerical mismatch. "
            f"Maximum absolute difference: {difference.max()}"
        )


def require_columns(data, columns, label):

    missing = [
        column
        for column in columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"{label}: missing columns: {missing}"
        )


def require_unique_keys(data, keys, label):

    require_columns(data, keys, label)

    if data.duplicated(keys).any():
        raise ValueError(
            f"{label}: duplicate key combinations: {keys}"
        )


def validate_block_keys(data, label):

    require_columns(
        data,
        ["atr_regime", "time_block"],
        label,
    )

    result = data.copy()

    result["time_block"] = pd.to_numeric(
        result["time_block"],
        errors="raise",
    )

    values = result["time_block"].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            f"{label}: non-finite block identifiers."
        )

    if not np.equal(values, np.floor(values)).all():
        raise ValueError(
            f"{label}: non-integer block identifiers."
        )

    result["time_block"] = result["time_block"].astype(int)

    require_unique_keys(
        result,
        ["atr_regime", "time_block"],
        label,
    )

    return result


def safe_float(value):

    if pd.isna(value):
        return None

    value = float(value)

    if not np.isfinite(value):
        return None

    return value


def sanitize_json(value):

    if isinstance(value, dict):
        return {
            str(key): sanitize_json(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            sanitize_json(item)
            for item in value
        ]

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        return safe_float(value)

    if isinstance(value, (np.bool_, bool)):
        return bool(value)

    if pd.isna(value):
        return None

    return value


# ============================================================
# LOAD INPUT FILES
# ============================================================

def load_inputs():

    print("\nLOADING V20.5 - V20.9 FILES")
    print("=" * 85)

    files = {
        "v20_5": INPUT_V20_5,
        "v20_6": INPUT_V20_6,
        "v20_7": INPUT_V20_7,
        "v20_8": INPUT_V20_8,
        "v20_9_blocks": INPUT_V20_9_BLOCKS,
        "v20_9_regimes": INPUT_V20_9_REGIMES,
    }

    data = {}

    for name, path in files.items():

        if not path.exists():
            raise FileNotFoundError(
                f"Required input file not found: {path}"
            )

        data[name] = pd.read_csv(path)

        print(f"{name}: {len(data[name])} rows")

    return data


# ============================================================
# VALIDATE V20.5 BASE DATA
# ============================================================

def validate_base_data(data):

    print("\nVALIDATING V20.5 BASE DATA")
    print("=" * 85)

    required = [
        "time_block",
        "atr_regime",
        "mean_atr",
        "bin2_entry_observations",
        "bin3_entry_observations",
        "bin2_difference_pp",
        "bin3_difference_pp",
    ]

    require_columns(data, required, "V20.5")

    result = data.copy()

    result["time_block"] = pd.to_numeric(
        result["time_block"],
        errors="raise",
    )

    values = result["time_block"].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Non-finite block identifiers.")

    if not np.equal(values, np.floor(values)).all():
        raise ValueError("Non-integer block identifiers.")

    result["time_block"] = result["time_block"].astype(int)

    if len(result) != EXPECTED_BLOCKS:
        raise ValueError("Unexpected V20.5 block population.")

    if result["time_block"].duplicated().any():
        raise ValueError("Duplicate V20.5 block identifiers.")

    if set(result["time_block"]) != set(range(EXPECTED_BLOCKS)):
        raise ValueError("Unexpected chronological block identifiers.")

    if set(result["atr_regime"]) != set(EXPECTED_REGIMES):
        raise ValueError("Unexpected ATR regime population.")

    numeric_columns = [
        "mean_atr",
        "bin2_entry_observations",
        "bin3_entry_observations",
        "bin2_difference_pp",
        "bin3_difference_pp",
    ]

    for column in numeric_columns:

        result[column] = pd.to_numeric(
            result[column],
            errors="raise",
        )

        values = result[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values in {column}."
            )

    if (result["mean_atr"] <= 0).any():
        raise ValueError("Non-positive mean ATR.")

    for column in [
        "bin2_entry_observations",
        "bin3_entry_observations",
    ]:

        if (result[column] <= 0).any():
            raise ValueError(
                f"Non-positive population in {column}."
            )

        if not np.equal(
            result[column],
            np.floor(result[column]),
        ).all():
            raise ValueError(
                f"Non-integer observations in {column}."
            )

    for regime in EXPECTED_REGIMES:

        subset = result[
            result["atr_regime"] == regime
        ]

        if len(subset) != EXPECTED_REGIME_BLOCKS:
            raise ValueError(
                f"Incorrect block population: {regime}"
            )

    result = result.sort_values(
        ["atr_regime", "time_block"]
    ).reset_index(drop=True)

    print("Block identifiers: PASSED")
    print("Regime populations: PASSED")
    print("Numeric validation: PASSED")
    print("Observation populations: PASSED")

    return result


# ============================================================
# INDEPENDENT COMPONENT RECONSTRUCTION
# ============================================================

def reconstruct_components(base):

    print("\nRECONSTRUCTING V20.8 COMPONENTS")
    print("=" * 85)

    result = base.copy()

    result["audit_bin2_component_pp"] = np.nan
    result["audit_bin3_component_pp"] = np.nan
    result["audit_net_component_pp"] = np.nan
    result["audit_baseline_interaction_pp"] = np.nan

    for regime in EXPECTED_REGIMES:

        mask = result["atr_regime"] == regime
        subset = result.loc[mask].copy()

        bin2_total = float(
            subset["bin2_entry_observations"].sum()
        )

        bin3_total = float(
            subset["bin3_entry_observations"].sum()
        )

        bin2_difference = float(
            np.average(
                subset["bin2_difference_pp"],
                weights=subset["bin2_entry_observations"],
            )
        )

        bin3_difference = float(
            np.average(
                subset["bin3_difference_pp"],
                weights=subset["bin3_entry_observations"],
            )
        )

        baseline = bin3_difference - bin2_difference

        bin2_components = (
            subset["bin2_entry_observations"].to_numpy(dtype=float)
            / bin2_total
            * subset["bin2_difference_pp"].to_numpy(dtype=float)
        )

        bin3_components = (
            subset["bin3_entry_observations"].to_numpy(dtype=float)
            / bin3_total
            * subset["bin3_difference_pp"].to_numpy(dtype=float)
        )

        net_components = bin3_components - bin2_components

        result.loc[mask, "audit_bin2_component_pp"] = bin2_components
        result.loc[mask, "audit_bin3_component_pp"] = bin3_components
        result.loc[mask, "audit_net_component_pp"] = net_components
        result.loc[mask, "audit_baseline_interaction_pp"] = baseline

        check_close(
            [bin2_components.sum()],
            [bin2_difference],
            f"{regime} Bin 2 component reconstruction",
        )

        check_close(
            [bin3_components.sum()],
            [bin3_difference],
            f"{regime} Bin 3 component reconstruction",
        )

        check_close(
            [net_components.sum()],
            [baseline],
            f"{regime} net component reconstruction",
        )

    print("Bin 2 reconstruction: PASSED")
    print("Bin 3 reconstruction: PASSED")
    print("Net interaction reconstruction: PASSED")

    return result


# ============================================================
# CONCENTRATION CALCULATIONS
# ============================================================

def calculate_concentration(values):

    values = np.abs(np.asarray(values, dtype=float))
    gross = float(values.sum())

    if gross <= TOLERANCE:
        return {
            "gross_absolute": gross,
            "largest_share_pct": np.nan,
            "top_two_share_pct": np.nan,
            "hhi": np.nan,
            "effective_blocks": np.nan,
        }

    shares = values / gross
    hhi = float(np.sum(shares ** 2))
    sorted_shares = np.sort(shares)[::-1]

    return {
        "gross_absolute": gross,
        "largest_share_pct": float(sorted_shares[0] * 100),
        "top_two_share_pct": float(sorted_shares[:2].sum() * 100),
        "hhi": hhi,
        "effective_blocks": 1.0 / hhi if hhi > 0 else np.nan,
    }


def calculate_regime_metrics(subset):

    net = subset["audit_net_component_pp"].to_numpy(dtype=float)
    bin2 = subset["audit_bin2_component_pp"].to_numpy(dtype=float)
    bin3 = subset["audit_bin3_component_pp"].to_numpy(dtype=float)

    positive = float(net[net > 0].sum())
    negative = float(net[net < 0].sum())
    net_total = float(net.sum())
    gross = float(np.abs(net).sum())

    net_metrics = calculate_concentration(net)
    bin2_metrics = calculate_concentration(bin2)
    bin3_metrics = calculate_concentration(bin3)

    return {
        "net_interaction_pp": net_total,
        "positive_contribution_pp": positive,
        "negative_contribution_pp": negative,
        "gross_absolute_contribution_pp": gross,

        "positive_gross_share_pct": (
            positive / gross * 100 if gross > TOLERANCE else np.nan
        ),

        "negative_gross_share_pct": (
            abs(negative) / gross * 100 if gross > TOLERANCE else np.nan
        ),

        "net_to_gross_ratio": (
            net_total / gross if gross > TOLERANCE else np.nan
        ),

        "largest_net_component_share_pct":
            net_metrics["largest_share_pct"],

        "top_two_net_component_share_pct":
            net_metrics["top_two_share_pct"],

        "net_component_hhi":
            net_metrics["hhi"],

        "effective_net_contributing_blocks":
            net_metrics["effective_blocks"],

        "bin2_gross_absolute_component_pp":
            bin2_metrics["gross_absolute"],

        "bin2_largest_component_share_pct":
            bin2_metrics["largest_share_pct"],

        "bin2_top_two_component_share_pct":
            bin2_metrics["top_two_share_pct"],

        "bin2_component_hhi":
            bin2_metrics["hhi"],

        "bin2_effective_contributing_blocks":
            bin2_metrics["effective_blocks"],

        "bin3_gross_absolute_component_pp":
            bin3_metrics["gross_absolute"],

        "bin3_largest_component_share_pct":
            bin3_metrics["largest_share_pct"],

        "bin3_top_two_component_share_pct":
            bin3_metrics["top_two_share_pct"],

        "bin3_component_hhi":
            bin3_metrics["hhi"],

        "bin3_effective_contributing_blocks":
            bin3_metrics["effective_blocks"],
    }


# ============================================================
# RANKING RECONSTRUCTION
# ============================================================

def reconstruct_rankings(data):

    result = data.copy()

    result["audit_absolute_bin2"] = (
        result["audit_bin2_component_pp"].abs()
    )

    result["audit_absolute_bin3"] = (
        result["audit_bin3_component_pp"].abs()
    )

    result["audit_absolute_net"] = (
        result["audit_net_component_pp"].abs()
    )

    ranking_definitions = {
        "audit_absolute_bin2": "bin2_component_magnitude_rank",
        "audit_absolute_bin3": "bin3_component_magnitude_rank",
        "audit_absolute_net": "net_component_magnitude_rank",
        "audit_absolute_interaction_change_pp": "loo_influence_rank",
    }

    tie_rows = []

    for source, destination in ranking_definitions.items():

        result[f"audit_{destination}"] = (
            result.groupby("atr_regime")[source]
            .rank(method="min", ascending=False)
            .astype(int)
        )

        for regime in EXPECTED_REGIMES:

            subset = result[result["atr_regime"] == regime]
            counts = subset[source].value_counts()
            tied_values = counts[counts > 1]

            tie_rows.append({
                "atr_regime": regime,
                "ranking_metric": destination,
                "tie_groups": len(tied_values),
                "blocks_in_ties": int(tied_values.sum()),
                "has_ties": bool(len(tied_values) > 0),
            })

    net_rank = result.groupby("atr_regime")[
        "audit_absolute_net"
    ].rank(method="min", ascending=False)

    result["audit_largest_net_component_block"] = net_rank == 1
    result["audit_top_two_net_component_blocks"] = net_rank <= 2

    result["audit_largest_bin2_component_block"] = (
        result.groupby("atr_regime")["audit_absolute_bin2"]
        .transform("max")
        == result["audit_absolute_bin2"]
    )

    result["audit_largest_bin3_component_block"] = (
        result.groupby("atr_regime")["audit_absolute_bin3"]
        .transform("max")
        == result["audit_absolute_bin3"]
    )

    result["audit_largest_loo_influence_block"] = (
        result["audit_loo_influence_rank"] == 1
    )

    return result, pd.DataFrame(tie_rows)


# ============================================================
# AUDIT V20.6 LEAVE-ONE-OUT RESULTS
# ============================================================

def audit_v20_6(base, loo):

    print("\nAUDITING V20.6 LEAVE-ONE-OUT RESULTS")
    print("=" * 85)

    required = [
        "atr_regime",
        "excluded_block",
        "baseline_interaction_pp",
        "loo_bin2_difference_pp",
        "loo_bin3_difference_pp",
        "loo_interaction_pp",
        "interaction_change_pp",
        "absolute_interaction_change_pp",
        "remaining_blocks",
        "remaining_bin2_observations",
        "remaining_bin3_observations",
    ]

    require_columns(loo, required, "V20.6")

    require_unique_keys(
        loo,
        ["atr_regime", "excluded_block"],
        "V20.6",
    )

    if len(loo) != EXPECTED_BLOCKS:
        raise ValueError("Incorrect V20.6 LOO population.")

    rows = []

    for regime in EXPECTED_REGIMES:

        subset = base[base["atr_regime"] == regime].copy()
        loo_subset = loo[loo["atr_regime"] == regime].copy()

        if len(loo_subset) != EXPECTED_REGIME_BLOCKS:
            raise ValueError(
                f"Incorrect LOO population: {regime}"
            )

        for _, saved in loo_subset.iterrows():

            excluded = int(saved["excluded_block"])

            remaining = subset[
                subset["time_block"] != excluded
            ]

            if len(remaining) != EXPECTED_REGIME_BLOCKS - 1:
                raise ValueError(
                    f"Incorrect remaining population: {regime}, {excluded}"
                )

            bin2_difference = float(
                np.average(
                    remaining["bin2_difference_pp"],
                    weights=remaining["bin2_entry_observations"],
                )
            )

            bin3_difference = float(
                np.average(
                    remaining["bin3_difference_pp"],
                    weights=remaining["bin3_entry_observations"],
                )
            )

            full_bin2 = float(
                np.average(
                    subset["bin2_difference_pp"],
                    weights=subset["bin2_entry_observations"],
                )
            )

            full_bin3 = float(
                np.average(
                    subset["bin3_difference_pp"],
                    weights=subset["bin3_entry_observations"],
                )
            )

            baseline = full_bin3 - full_bin2
            interaction = bin3_difference - bin2_difference
            change = interaction - baseline

            bin2_observations = int(
                remaining["bin2_entry_observations"].sum()
            )

            bin3_observations = int(
                remaining["bin3_entry_observations"].sum()
            )

            checks = [
                ("baseline_interaction_pp", baseline, "baseline"),
                ("loo_bin2_difference_pp", bin2_difference, "Bin 2 LOO"),
                ("loo_bin3_difference_pp", bin3_difference, "Bin 3 LOO"),
                ("loo_interaction_pp", interaction, "interaction LOO"),
                ("interaction_change_pp", change, "interaction change"),
                ("absolute_interaction_change_pp", abs(change), "absolute influence"),
            ]

            for column, expected, label in checks:
                check_close(
                    [saved[column]],
                    [expected],
                    f"V20.6 {label}: {regime}/{excluded}",
                )

            if int(saved["remaining_blocks"]) != len(remaining):
                raise ValueError("V20.6 remaining block count mismatch.")

            if int(saved["remaining_bin2_observations"]) != bin2_observations:
                raise ValueError("V20.6 Bin 2 population mismatch.")

            if int(saved["remaining_bin3_observations"]) != bin3_observations:
                raise ValueError("V20.6 Bin 3 population mismatch.")

            rows.append({
                "atr_regime": regime,
                "excluded_block": excluded,
                "audit_baseline_interaction_pp": baseline,
                "audit_loo_bin2_difference_pp": bin2_difference,
                "audit_loo_bin3_difference_pp": bin3_difference,
                "audit_loo_interaction_pp": interaction,
                "audit_interaction_change_pp": change,
                "audit_absolute_interaction_change_pp": abs(change),
                "remaining_blocks": len(remaining),
                "remaining_bin2_observations": bin2_observations,
                "remaining_bin3_observations": bin3_observations,
            })

    print("V20.6 LOO population: PASSED")
    print("V20.6 weighted Bin 2 calculations: PASSED")
    print("V20.6 weighted Bin 3 calculations: PASSED")
    print("V20.6 interaction calculations: PASSED")
    print("V20.6 influence calculations: PASSED")

    return pd.DataFrame(rows)


# ============================================================
# AUDIT V20.7 INFLUENCE AND RANKINGS
# ============================================================

def audit_v20_7(rankings, v20_7):

    print("\nAUDITING V20.7 BLOCK INFLUENCE")
    print("=" * 85)

    required = [
        "atr_regime",
        "time_block",
        "absolute_interaction_change_pp",
        "loo_influence_rank",
        "most_influential_block",
    ]

    require_columns(v20_7, required, "V20.7")

    rankings = validate_block_keys(
        rankings,
        "V20.10 reconstructed rankings",
    )

    v20_7 = validate_block_keys(v20_7, "V20.7")

    merged = rankings.merge(
        v20_7[
            [
                "atr_regime",
                "time_block",
                "absolute_interaction_change_pp",
                "loo_influence_rank",
                "most_influential_block",
            ]
        ],
        on=["atr_regime", "time_block"],
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != EXPECTED_BLOCKS:
        raise ValueError("V20.7 saved population mismatch.")

    check_close(
        merged["absolute_interaction_change_pp"],
        merged["audit_absolute_interaction_change_pp"],
        "V20.7 influence values",
    )

    if not np.array_equal(
        merged["audit_loo_influence_rank"].to_numpy(dtype=int),
        merged["loo_influence_rank"].to_numpy(dtype=int),
    ):
        raise ValueError("V20.7 LOO influence rankings do not match.")

    expected_flags = merged["audit_loo_influence_rank"] == 1
    saved_flags = merged["most_influential_block"].astype(bool)

    if not np.array_equal(
        expected_flags.to_numpy(),
        saved_flags.to_numpy(),
    ):
        raise ValueError("V20.7 influential block flags do not match.")

    for regime, expected_block in EXPECTED_INFLUENTIAL_BLOCKS.items():

        subset = merged[merged["atr_regime"] == regime]

        identified = subset.loc[
            subset["most_influential_block"].astype(bool),
            "time_block",
        ].astype(int).tolist()

        if expected_block not in identified:
            raise ValueError(
                f"Expected historical influential block missing: "
                f"{regime}: {identified}"
            )

    print("V20.7 influence values: PASSED")
    print("V20.7 influence rankings: PASSED")
    print("V20.7 influential block flags: PASSED")
    print("V20.7 historical influential blocks: PASSED")


# ============================================================
# AUDIT V20.8 COMPONENT OUTPUT
# ============================================================

def audit_v20_8(reconstructed, v20_8):

    print("\nAUDITING V20.8 COMPONENT DECOMPOSITION")
    print("=" * 85)

    saved_columns = [
        "time_block",
        "atr_regime",
        "bin2_component_pp",
        "bin3_component_pp",
        "net_component_pp",
        "baseline_interaction_pp",
    ]

    require_columns(v20_8, saved_columns, "V20.8")

    reconstructed = validate_block_keys(
        reconstructed,
        "V20.10 reconstructed components",
    )

    v20_8 = validate_block_keys(v20_8, "V20.8")

    # Explicitly rename saved columns BEFORE merging.
    # This prevents automatic pandas suffix handling.

    saved = v20_8[saved_columns].rename(
        columns={
            "bin2_component_pp": "v20_8_saved_bin2_component_pp",
            "bin3_component_pp": "v20_8_saved_bin3_component_pp",
            "net_component_pp": "v20_8_saved_net_component_pp",
            "baseline_interaction_pp": "v20_8_saved_baseline_interaction_pp",
        }
    )

    merged = reconstructed.merge(
        saved,
        on=["atr_regime", "time_block"],
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != EXPECTED_BLOCKS:
        raise ValueError("V20.8 component population mismatch.")

    comparisons = [
        (
            "audit_bin2_component_pp",
            "v20_8_saved_bin2_component_pp",
            "V20.8 Bin 2 components",
        ),
        (
            "audit_bin3_component_pp",
            "v20_8_saved_bin3_component_pp",
            "V20.8 Bin 3 components",
        ),
        (
            "audit_net_component_pp",
            "v20_8_saved_net_component_pp",
            "V20.8 net components",
        ),
        (
            "audit_baseline_interaction_pp",
            "v20_8_saved_baseline_interaction_pp",
            "V20.8 baselines",
        ),
    ]

    for audit_column, saved_column, label in comparisons:
        check_close(
            merged[audit_column],
            merged[saved_column],
            label,
        )

    print("V20.8 block population: PASSED")
    print("V20.8 Bin 2 components: PASSED")
    print("V20.8 Bin 3 components: PASSED")
    print("V20.8 net components: PASSED")
    print("V20.8 regime baselines: PASSED")


# ============================================================
# AUDIT V20.9 BLOCK ATTRIBUTION
# ============================================================

def audit_v20_9_blocks(rankings, v20_9):

    print("\nAUDITING V20.9 BLOCK ATTRIBUTION")
    print("=" * 85)

    saved_columns = [
        "time_block",
        "atr_regime",
        "bin2_component_pp",
        "bin3_component_pp",
        "net_component_pp",
        "absolute_bin2_component_pp",
        "absolute_bin3_component_pp",
        "absolute_net_component_pp",
        "absolute_bin2_component_pp_share_pct",
        "absolute_bin3_component_pp_share_pct",
        "absolute_net_component_pp_share_pct",
        "bin2_component_magnitude_rank",
        "bin3_component_magnitude_rank",
        "net_component_magnitude_rank",
        "loo_influence_rank",
        "largest_net_component_block",
        "top_two_net_component_blocks",
        "largest_bin2_component_block",
        "largest_bin3_component_block",
        "largest_loo_influence_block",
    ]

    require_columns(v20_9, saved_columns, "V20.9 block output")

    rankings = validate_block_keys(
        rankings,
        "V20.10 reconstructed rankings",
    )

    v20_9 = validate_block_keys(
        v20_9,
        "V20.9 block output",
    )

    # Give every saved V20.9 column an explicit name.
    # No comparison relies on automatic merge suffixes.

    rename_map = {
        column: f"v20_9_saved_{column}"
        for column in saved_columns
        if column not in ["time_block", "atr_regime"]
    }

    saved = v20_9[saved_columns].rename(
        columns=rename_map
    )

    merged = rankings.merge(
        saved,
        on=["atr_regime", "time_block"],
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != EXPECTED_BLOCKS:
        raise ValueError("V20.9 block population mismatch.")

    component_pairs = [
        ("audit_bin2_component_pp", "v20_9_saved_bin2_component_pp"),
        ("audit_bin3_component_pp", "v20_9_saved_bin3_component_pp"),
        ("audit_net_component_pp", "v20_9_saved_net_component_pp"),
    ]

    for audit_column, saved_column in component_pairs:
        check_close(
            merged[audit_column],
            merged[saved_column],
            f"V20.9 {saved_column}",
        )

    magnitude_pairs = [
        ("audit_absolute_bin2", "v20_9_saved_absolute_bin2_component_pp"),
        ("audit_absolute_bin3", "v20_9_saved_absolute_bin3_component_pp"),
        ("audit_absolute_net", "v20_9_saved_absolute_net_component_pp"),
    ]

    for audit_column, saved_column in magnitude_pairs:
        check_close(
            merged[audit_column],
            merged[saved_column],
            f"V20.9 {saved_column}",
        )

    rank_pairs = [
        (
            "audit_bin2_component_magnitude_rank",
            "v20_9_saved_bin2_component_magnitude_rank",
        ),
        (
            "audit_bin3_component_magnitude_rank",
            "v20_9_saved_bin3_component_magnitude_rank",
        ),
        (
            "audit_net_component_magnitude_rank",
            "v20_9_saved_net_component_magnitude_rank",
        ),
        (
            "audit_loo_influence_rank",
            "v20_9_saved_loo_influence_rank",
        ),
    ]

    for audit_column, saved_column in rank_pairs:

        if not np.array_equal(
            merged[audit_column].to_numpy(dtype=int),
            merged[saved_column].to_numpy(dtype=int),
        ):
            raise ValueError(
                f"V20.9 ranking mismatch: {saved_column}"
            )

    flag_pairs = [
        (
            "audit_largest_net_component_block",
            "v20_9_saved_largest_net_component_block",
        ),
        (
            "audit_top_two_net_component_blocks",
            "v20_9_saved_top_two_net_component_blocks",
        ),
        (
            "audit_largest_bin2_component_block",
            "v20_9_saved_largest_bin2_component_block",
        ),
        (
            "audit_largest_bin3_component_block",
            "v20_9_saved_largest_bin3_component_block",
        ),
        (
            "audit_largest_loo_influence_block",
            "v20_9_saved_largest_loo_influence_block",
        ),
    ]

    for audit_column, saved_column in flag_pairs:

        audit_flags = merged[audit_column].astype(bool)
        saved_flags = merged[saved_column].astype(bool)

        if not np.array_equal(
            audit_flags.to_numpy(),
            saved_flags.to_numpy(),
        ):
            raise ValueError(
                f"V20.9 flag mismatch: {saved_column}"
            )

    share_definitions = [
        (
            "audit_absolute_bin2",
            "v20_9_saved_absolute_bin2_component_pp_share_pct",
        ),
        (
            "audit_absolute_bin3",
            "v20_9_saved_absolute_bin3_component_pp_share_pct",
        ),
        (
            "audit_absolute_net",
            "v20_9_saved_absolute_net_component_pp_share_pct",
        ),
    ]

    for magnitude_column, share_column in share_definitions:

        for regime in EXPECTED_REGIMES:

            mask = merged["atr_regime"] == regime

            gross = float(
                merged.loc[mask, magnitude_column].sum()
            )

            if gross <= TOLERANCE:
                continue

            expected = (
                merged.loc[mask, magnitude_column]
                / gross
                * 100
            )

            check_close(
                merged.loc[mask, share_column],
                expected,
                f"V20.9 shares: {regime}/{share_column}",
            )

    print("V20.9 block population: PASSED")
    print("V20.9 component magnitudes: PASSED")
    print("V20.9 rankings: PASSED")
    print("V20.9 ranking flags: PASSED")
    print("V20.9 absolute contribution shares: PASSED")


# ============================================================
# AUDIT V20.9 REGIME ATTRIBUTION
# ============================================================

def audit_v20_9_regimes(reconstructed, v20_9_regimes):

    print("\nAUDITING V20.9 REGIME ATTRIBUTION")
    print("=" * 85)

    required = [
        "atr_regime",
        "block_count",
        "v20_7_influential_block",
        "net_interaction_pp",
        "positive_contribution_pp",
        "negative_contribution_pp",
        "gross_absolute_contribution_pp",
        "positive_gross_share_pct",
        "negative_gross_share_pct",
        "net_to_gross_ratio",
        "largest_net_component_share_pct",
        "top_two_net_component_share_pct",
        "net_component_hhi",
        "effective_net_contributing_blocks",
        "bin2_gross_absolute_component_pp",
        "bin2_largest_component_share_pct",
        "bin2_top_two_component_share_pct",
        "bin2_component_hhi",
        "bin2_effective_contributing_blocks",
        "bin3_gross_absolute_component_pp",
        "bin3_largest_component_share_pct",
        "bin3_top_two_component_share_pct",
        "bin3_component_hhi",
        "bin3_effective_contributing_blocks",
    ]

    require_columns(
        v20_9_regimes,
        required,
        "V20.9 regime output",
    )

    if len(v20_9_regimes) != len(EXPECTED_REGIMES):
        raise ValueError("V20.9 regime population mismatch.")

    if v20_9_regimes["atr_regime"].duplicated().any():
        raise ValueError("Duplicate V20.9 regime summaries.")

    if set(v20_9_regimes["atr_regime"]) != set(EXPECTED_REGIMES):
        raise ValueError("Unexpected V20.9 regime identifiers.")

    metric_columns = [
        "net_interaction_pp",
        "positive_contribution_pp",
        "negative_contribution_pp",
        "gross_absolute_contribution_pp",
        "positive_gross_share_pct",
        "negative_gross_share_pct",
        "net_to_gross_ratio",
        "largest_net_component_share_pct",
        "top_two_net_component_share_pct",
        "net_component_hhi",
        "effective_net_contributing_blocks",
        "bin2_gross_absolute_component_pp",
        "bin2_largest_component_share_pct",
        "bin2_top_two_component_share_pct",
        "bin2_component_hhi",
        "bin2_effective_contributing_blocks",
        "bin3_gross_absolute_component_pp",
        "bin3_largest_component_share_pct",
        "bin3_top_two_component_share_pct",
        "bin3_component_hhi",
        "bin3_effective_contributing_blocks",
    ]

    rows = []

    for regime in EXPECTED_REGIMES:

        subset = reconstructed[
            reconstructed["atr_regime"] == regime
        ].copy()

        saved = v20_9_regimes[
            v20_9_regimes["atr_regime"] == regime
        ]

        if len(subset) != EXPECTED_REGIME_BLOCKS:
            raise ValueError(
                f"Incorrect reconstructed population: {regime}"
            )

        if len(saved) != 1:
            raise ValueError(
                f"Missing or duplicate regime: {regime}"
            )

        saved = saved.iloc[0]

        metrics = calculate_regime_metrics(subset)

        baseline = float(
            subset["audit_baseline_interaction_pp"].iloc[0]
        )

        check_close(
            [metrics["net_interaction_pp"]],
            [baseline],
            f"{regime} baseline reconciliation",
        )

        for column in metric_columns:
            check_close(
                [saved[column]],
                [metrics[column]],
                f"V20.9 regime metric {regime}/{column}",
            )

        if int(saved["block_count"]) != EXPECTED_REGIME_BLOCKS:
            raise ValueError(
                f"V20.9 block count mismatch: {regime}"
            )

        expected_influential = EXPECTED_INFLUENTIAL_BLOCKS[regime]

        if int(saved["v20_7_influential_block"]) != expected_influential:
            raise ValueError(
                f"V20.9 influential block mismatch: {regime}"
            )

        rows.append({
            "atr_regime": regime,
            "baseline_interaction_pp": baseline,
            **metrics,
            "v20_9_saved_net_hhi": float(saved["net_component_hhi"]),
            "v20_9_saved_effective_blocks": float(
                saved["effective_net_contributing_blocks"]
            ),
            "v20_7_influential_block": expected_influential,
        })

    print("V20.9 regime population: PASSED")
    print("V20.9 positive/negative totals: PASSED")
    print("V20.9 gross contribution: PASSED")
    print("V20.9 contribution shares: PASSED")
    print("V20.9 HHI calculations: PASSED")
    print("V20.9 effective block calculations: PASSED")
    print("V20.9 Bin 2 concentration: PASSED")
    print("V20.9 Bin 3 concentration: PASSED")
    print("V20.9 influential block preservation: PASSED")

    return pd.DataFrame(rows)


# ============================================================
# LEAVE-ONE-BLOCK-OUT CONCENTRATION SENSITIVITY
# ============================================================

def calculate_loo_sensitivity(base):

    print("\nCALCULATING DESCRIPTIVE LOO CONCENTRATION SENSITIVITY")
    print("=" * 85)

    rows = []

    for regime in EXPECTED_REGIMES:

        full = base[base["atr_regime"] == regime].copy()

        for excluded in full["time_block"]:

            remaining = full[
                full["time_block"] != excluded
            ].copy()

            bin2_total = float(
                remaining["bin2_entry_observations"].sum()
            )

            bin3_total = float(
                remaining["bin3_entry_observations"].sum()
            )

            if bin2_total <= 0 or bin3_total <= 0:
                raise ValueError(
                    f"Invalid remaining population: {regime}/{excluded}"
                )

            bin2_components = (
                remaining["bin2_entry_observations"].to_numpy(dtype=float)
                / bin2_total
                * remaining["bin2_difference_pp"].to_numpy(dtype=float)
            )

            bin3_components = (
                remaining["bin3_entry_observations"].to_numpy(dtype=float)
                / bin3_total
                * remaining["bin3_difference_pp"].to_numpy(dtype=float)
            )

            net_components = bin3_components - bin2_components

            loo_bin2_difference = float(
                np.average(
                    remaining["bin2_difference_pp"],
                    weights=remaining["bin2_entry_observations"],
                )
            )

            loo_bin3_difference = float(
                np.average(
                    remaining["bin3_difference_pp"],
                    weights=remaining["bin3_entry_observations"],
                )
            )

            loo_interaction = (
                loo_bin3_difference - loo_bin2_difference
            )

            check_close(
                [net_components.sum()],
                [loo_interaction],
                f"LOO component reconciliation {regime}/{excluded}",
            )

            metrics = calculate_concentration(net_components)
            bin2_metrics = calculate_concentration(bin2_components)
            bin3_metrics = calculate_concentration(bin3_components)

            positive = float(net_components[net_components > 0].sum())
            negative = float(net_components[net_components < 0].sum())
            gross = float(np.abs(net_components).sum())

            rows.append({
                "atr_regime": regime,
                "excluded_block": int(excluded),
                "remaining_blocks": len(remaining),
                "remaining_bin2_observations": int(bin2_total),
                "remaining_bin3_observations": int(bin3_total),
                "loo_bin2_difference_pp": loo_bin2_difference,
                "loo_bin3_difference_pp": loo_bin3_difference,
                "loo_interaction_pp": loo_interaction,
                "positive_contribution_pp": positive,
                "negative_contribution_pp": negative,
                "gross_absolute_contribution_pp": gross,

                "positive_gross_share_pct": (
                    positive / gross * 100 if gross > TOLERANCE else np.nan
                ),

                "negative_gross_share_pct": (
                    abs(negative) / gross * 100 if gross > TOLERANCE else np.nan
                ),

                "net_to_gross_ratio": (
                    loo_interaction / gross if gross > TOLERANCE else np.nan
                ),

                "net_largest_share_pct": metrics["largest_share_pct"],
                "net_top_two_share_pct": metrics["top_two_share_pct"],
                "net_hhi": metrics["hhi"],
                "net_effective_blocks": metrics["effective_blocks"],
                "bin2_hhi": bin2_metrics["hhi"],
                "bin2_effective_blocks": bin2_metrics["effective_blocks"],
                "bin3_hhi": bin3_metrics["hhi"],
                "bin3_effective_blocks": bin3_metrics["effective_blocks"],
            })

    result = pd.DataFrame(rows)

    if len(result) != EXPECTED_BLOCKS:
        raise ValueError("Incorrect LOO sensitivity population.")

    print("LOO deletion population: PASSED")
    print("Remaining observation weights: PASSED")
    print("LOO interaction reconstruction: PASSED")
    print("Net concentration calculations: PASSED")
    print("Bin-specific concentration calculations: PASSED")

    return result


# ============================================================
# FINAL CROSS-VERSION RECONCILIATION
# ============================================================

def final_reconciliation(loo_audit, loo_sensitivity):

    print("\nFINAL CROSS-VERSION RECONCILIATION")
    print("=" * 85)

    merged = loo_audit.merge(
        loo_sensitivity,
        on=["atr_regime", "excluded_block"],
        how="inner",
        validate="one_to_one",
        suffixes=("_v20_6", "_v20_10"),
    )

    if len(merged) != EXPECTED_BLOCKS:
        raise ValueError(
            "V20.6 and V20.10 LOO populations do not match."
        )

    check_close(
        merged["audit_loo_interaction_pp"],
        merged["loo_interaction_pp"],
        "V20.6 vs V20.10 LOO interaction",
    )

    check_close(
        merged["audit_loo_bin2_difference_pp"],
        merged["loo_bin2_difference_pp"],
        "V20.6 vs V20.10 Bin 2 LOO",
    )

    check_close(
        merged["audit_loo_bin3_difference_pp"],
        merged["loo_bin3_difference_pp"],
        "V20.6 vs V20.10 Bin 3 LOO",
    )

    print("V20.6 vs V20.10 LOO interaction: PASSED")
    print("V20.6 vs V20.10 Bin 2: PASSED")
    print("V20.6 vs V20.10 Bin 3: PASSED")


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_outputs(
    component_audit,
    regime_audit,
    loo_sensitivity,
    tie_audit,
):

    component_audit.to_csv(
        OUTPUT_COMPONENT_AUDIT,
        index=False,
    )

    regime_audit.to_csv(
        OUTPUT_REGIME_AUDIT,
        index=False,
    )

    loo_sensitivity.to_csv(
        OUTPUT_LOO_SENSITIVITY,
        index=False,
    )

    manifest = {
        "project": "ATLAS",
        "version": "V20.10",

        "analysis": (
            "Independent audit of V20.5-V20.9 regime "
            "component reconstruction, influence calculations, "
            "contribution attribution, and deletion sensitivity."
        ),

        "input_files": {
            "v20_5": str(INPUT_V20_5),
            "v20_6": str(INPUT_V20_6),
            "v20_7": str(INPUT_V20_7),
            "v20_8": str(INPUT_V20_8),
            "v20_9_blocks": str(INPUT_V20_9_BLOCKS),
            "v20_9_regimes": str(INPUT_V20_9_REGIMES),
        },

        "output_files": {
            "component_audit": str(OUTPUT_COMPONENT_AUDIT),
            "regime_audit": str(OUTPUT_REGIME_AUDIT),
            "loo_sensitivity": str(OUTPUT_LOO_SENSITIVITY),
            "manifest": str(OUTPUT_MANIFEST),
        },

        "population": {
            "total_blocks": EXPECTED_BLOCKS,
            "regimes": EXPECTED_REGIMES,
            "blocks_per_regime": EXPECTED_REGIME_BLOCKS,
        },

        "tolerance": TOLERANCE,

        "independent_reconstruction": {
            "bin2_component": (
                "Block Bin 2 observations divided by total "
                "Bin 2 observations within the regime, "
                "multiplied by the block Bin 2 difference."
            ),
            "bin3_component": (
                "Block Bin 3 observations divided by total "
                "Bin 3 observations within the regime, "
                "multiplied by the block Bin 3 difference."
            ),
            "net_component": (
                "Bin 3 component minus Bin 2 component."
            ),
            "regime_interaction": (
                "Sum of regime-specific net block components."
            ),
        },

        "ranking_method": {
            "method": "pandas rank(method='min', ascending=False)",
            "tie_handling": (
                "Equal values receive the same rank. "
                "Tie groups are reported in the component audit."
            ),
        },

        "merge_handling": {
            "v20_8": (
                "Saved component columns are explicitly renamed "
                "before merging."
            ),
            "v20_9": (
                "Saved attribution columns are explicitly renamed "
                "before merging."
            ),
        },

        "leave_one_out_sensitivity": {
            "method": (
                "Delete one block, recalculate remaining Bin 2 "
                "and Bin 3 observation denominators, reconstruct "
                "all remaining components, and recalculate "
                "interaction and concentration metrics."
            ),
            "interpretation": (
                "Descriptive deletion sensitivity. "
                "Not a causal analysis, predictive test, "
                "or inferential significance test."
            ),
        },

        "methodological_distinctions": [
            (
                "Original pooled V20.4 contributions and "
                "regime-specific V20.8 components are different "
                "estimands and are not expected to match."
            ),
            (
                "V20.7 leave-one-out influence measures the "
                "change in regime interaction after excluding "
                "a block."
            ),
            (
                "V20.9 component magnitude measures the "
                "absolute contribution of a block to the "
                "original regime interaction."
            ),
            (
                "Leave-one-block-out sensitivity recalculates "
                "weights over the remaining blocks."
            ),
        ],

        "tie_audit": tie_audit.to_dict(orient="records"),

        "interpretation_limits": [
            "No inferential significance tests are performed.",
            "Only seven chronological blocks are available per regime.",
            "Chronological blocks are not necessarily independent.",
            (
                "The four ATR regimes are assigned using "
                "validation-period chronological block mean ATR."
            ),
            "Deletion sensitivity is descriptive, not causal.",
            "The analysis does not establish predictive power.",
            "The analysis does not establish trading profitability.",
            "The analysis does not validate a trading strategy.",
            "No machine learning or predictive modelling is performed.",
        ],

        "audit_status": "PASSED",
    }

    with open(
        OUTPUT_MANIFEST,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            sanitize_json(manifest),
            file,
            indent=4,
            allow_nan=False,
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 90)
    print("ATLAS V20.10 - INDEPENDENT REGIME ATTRIBUTION AUDIT")
    print("=" * 90)

    # 1. Load files.

    inputs = load_inputs()

    # 2. Validate V20.5 source data.

    base = validate_base_data(inputs["v20_5"])

    # 3. Reconstruct components independently.

    reconstructed = reconstruct_components(base)

    # 4. Reconstruct V20.6 leave-one-out results.

    loo_audit = audit_v20_6(
        base,
        inputs["v20_6"],
    )

    # 5. Attach LOO audit results exactly once.

    ranking_input = reconstructed.merge(
        loo_audit[
            [
                "atr_regime",
                "excluded_block",
                "audit_loo_interaction_pp",
                "audit_interaction_change_pp",
                "audit_absolute_interaction_change_pp",
            ]
        ],
        left_on=["atr_regime", "time_block"],
        right_on=["atr_regime", "excluded_block"],
        how="inner",
        validate="one_to_one",
    )

    if len(ranking_input) != EXPECTED_BLOCKS:
        raise ValueError("Ranking input population mismatch.")

    # 6. Reconstruct rankings.

    ranked, tie_audit = reconstruct_rankings(
        ranking_input
    )

    # 7. Audit V20.7.

    audit_v20_7(
        ranked,
        inputs["v20_7"],
    )

    # 8. Audit V20.8.

    audit_v20_8(
        ranked,
        inputs["v20_8"],
    )

    # 9. Audit V20.9 block attribution.

    audit_v20_9_blocks(
        ranked,
        inputs["v20_9_blocks"],
    )

    # 10. Audit V20.9 regime attribution.

    regime_audit = audit_v20_9_regimes(
        ranked,
        inputs["v20_9_regimes"],
    )

    # 11. Calculate deletion sensitivity.

    loo_sensitivity = calculate_loo_sensitivity(base)

    # 12. Reconcile LOO results.

    final_reconciliation(
        loo_audit,
        loo_sensitivity,
    )

    # 13. Assemble component audit output.

    component_audit = ranked.copy()

    if "excluded_block" in component_audit.columns:

        check_close(
            component_audit["excluded_block"],
            component_audit["time_block"],
            "Component audit block identifiers",
        )

        component_audit = component_audit.drop(
            columns=["excluded_block"]
        )

    # 14. Save outputs.

    save_outputs(
        component_audit,
        regime_audit,
        loo_sensitivity,
        tie_audit,
    )

    # 15. Display summary.

    display_columns = [
        "atr_regime",
        "baseline_interaction_pp",
        "net_interaction_pp",
        "gross_absolute_contribution_pp",
        "net_component_hhi",
        "effective_net_contributing_blocks",
        "v20_7_influential_block",
    ]

    print("\nINDEPENDENT REGIME AUDIT")
    print("=" * 120)

    print(
        regime_audit[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nRANKING TIE AUDIT")
    print("=" * 85)

    print(tie_audit.to_string(index=False))

    print("\nLOO SENSITIVITY POPULATION")
    print("=" * 85)

    print(
        loo_sensitivity.groupby("atr_regime").agg(
            deletion_cases=("excluded_block", "count"),
            minimum_loo_interaction=("loo_interaction_pp", "min"),
            maximum_loo_interaction=("loo_interaction_pp", "max"),
            minimum_net_hhi=("net_hhi", "min"),
            maximum_net_hhi=("net_hhi", "max"),
        ).round(4).to_string()
    )

    print("\nOUTPUT FILES")
    print("=" * 85)

    print(OUTPUT_COMPONENT_AUDIT)
    print(OUTPUT_REGIME_AUDIT)
    print(OUTPUT_LOO_SENSITIVITY)
    print(OUTPUT_MANIFEST)

    print("\nV20.10 AUDIT COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()