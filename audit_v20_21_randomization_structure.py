from pathlib import Path
from collections import defaultdict
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("data/processed/v19")

REGION_DIR = BASE_DIR / "v20_11" / "regions"
MARKET_FILE = BASE_DIR / "validation_market_v19.csv"

OUTPUT_DIR = (
    BASE_DIR
    / "v20_21"
    / "randomization_structure_audit"
)

VALIDATION_START_INDEX = 94932

THRESHOLDS = {
    "015": 0.15,
    "025": 0.25,
    "035": 0.35,
}

ATR_Q25 = 2.126228
ATR_Q50 = 3.343632
ATR_Q75 = 5.322673

TEMPORAL_LAGS = [1, 2, 3, 6, 12]

REGION_REQUIRED_COLUMNS = {
    "index",
    "time",
    "region_id",
    "zone_count",
    "zone_ids",
    "composition",
    "lower",
    "upper",
    "width",
    "atr",
}

MARKET_REQUIRED_COLUMNS = {
    "close",
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def require_columns(data, required, label):
    missing = sorted(required - set(data.columns))

    if missing:
        raise ValueError(
            f"{label} is missing required columns: {missing}"
        )


def coefficient_of_variation(series):
    values = pd.to_numeric(
        series,
        errors="coerce"
    ).dropna()

    if len(values) < 2:
        return np.nan

    mean_value = values.mean()

    if mean_value == 0:
        return np.nan

    return values.std(ddof=1) / abs(mean_value)


def safe_ratio(numerator, denominator):
    if denominator == 0:
        return np.nan

    return numerator / denominator


def parse_zone_ids(value):
    if pd.isna(value):
        return set()

    text = str(value).strip()

    if not text:
        return set()

    tokens = [
        token.strip()
        for token in text.split(",")
        if token.strip()
    ]

    if not tokens:
        return set()

    return set(tokens)


def jaccard_similarity(set_a, set_b):
    union = set_a | set_b

    if not union:
        return 0.0

    return len(set_a & set_b) / len(union)


def longest_consecutive_run(indices):
    if len(indices) == 0:
        return 0

    ordered = sorted(set(int(x) for x in indices))

    longest = 1
    current = 1

    for previous, current_index in zip(
        ordered[:-1],
        ordered[1:]
    ):
        if current_index == previous + 1:
            current += 1
        else:
            current = 1

        longest = max(longest, current)

    return longest


# ============================================================
# INPUT LOADING AND ALIGNMENT
# ============================================================

def load_market():
    if not MARKET_FILE.exists():
        raise FileNotFoundError(
            f"Market file not found: {MARKET_FILE}"
        )

    market = pd.read_csv(MARKET_FILE)

    require_columns(
        market,
        MARKET_REQUIRED_COLUMNS,
        "Market file"
    )

    if len(market) == 0:
        raise ValueError("Market file is empty.")

    market["close"] = pd.to_numeric(
        market["close"],
        errors="coerce"
    )

    if market["close"].isna().any():
        raise ValueError(
            "Market close contains missing or invalid values."
        )

    return market


def load_regions(threshold_code):
    path = (
        REGION_DIR
        / f"validation_regions_{threshold_code}.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Region file not found: {path}"
        )

    regions = pd.read_csv(path)

    require_columns(
        regions,
        REGION_REQUIRED_COLUMNS,
        f"Region file {threshold_code}"
    )

    numeric_columns = [
        "index",
        "zone_count",
        "lower",
        "upper",
        "width",
        "atr",
    ]

    for column in numeric_columns:
        regions[column] = pd.to_numeric(
            regions[column],
            errors="coerce"
        )

    if regions[numeric_columns].isna().any().any():
        raise ValueError(
            f"Invalid numeric values in region file {threshold_code}."
        )

    regions["index"] = regions["index"].astype(int)

    regions["region_id"] = (
        regions["region_id"].astype(str)
    )

    if regions["region_id"].duplicated().any():
        raise ValueError(
            f"Duplicate region IDs in threshold {threshold_code}."
        )

    if (regions["atr"] <= 0).any():
        raise ValueError(
            f"Non-positive ATR found in threshold {threshold_code}."
        )

    if (regions["upper"] < regions["lower"]).any():
        raise ValueError(
            f"Invalid interval bounds in threshold {threshold_code}."
        )

    regions["parsed_zone_ids"] = (
        regions["zone_ids"].apply(parse_zone_ids)
    )

    if regions["parsed_zone_ids"].apply(len).eq(0).any():
        raise ValueError(
            f"Empty zone membership found in threshold {threshold_code}."
        )

    return regions


def align_regions_to_market(regions, market, threshold_code):
    market = market.reset_index(drop=True)

    positions = (
        regions["index"] - VALIDATION_START_INDEX
    )

    if (
        (positions < 0).any()
        or (positions >= len(market)).any()
    ):
        raise ValueError(
            f"Region index outside market range for {threshold_code}."
        )

    regions = regions.copy()

    regions["market_close"] = (
        market["close"].to_numpy()[positions.to_numpy()]
    )

    # Verify timestamps if available in both files.
    if "time" in market.columns:
        region_times = pd.to_datetime(
            regions["time"],
            errors="coerce",
            utc=True
        )

        market_times = pd.to_datetime(
            market["time"],
            errors="coerce",
            utc=True
        )

        if region_times.isna().any() or market_times.isna().any():
            raise ValueError(
                f"Invalid timestamps for threshold {threshold_code}."
            )

        expected_times = (
            market_times.iloc[positions.to_numpy()]
            .reset_index(drop=True)
        )

        actual_times = region_times.reset_index(drop=True)

        if not actual_times.equals(expected_times):
            raise ValueError(
                f"Region/market timestamp alignment failed "
                f"for threshold {threshold_code}."
            )

    # Verify ATR alignment if market ATR is available.
    if "atr" in market.columns:
        market_atr = pd.to_numeric(
            market["atr"],
            errors="coerce"
        )

        if market_atr.isna().any():
            raise ValueError(
                "Market ATR contains invalid values."
            )

        expected_atr = (
            market_atr.iloc[positions.to_numpy()]
            .to_numpy()
        )

        actual_atr = regions["atr"].to_numpy()

        if not np.allclose(
            actual_atr,
            expected_atr,
            rtol=1e-6,
            atol=1e-8
        ):
            raise ValueError(
                f"Region/market ATR alignment failed "
                f"for threshold {threshold_code}."
            )

    return regions


# ============================================================
# ACTUAL OBSERVATION RECONSTRUCTION
# ============================================================

def reconstruct_actual_observations(regions):
    observations = regions.copy()

    observations["approach"] = np.select(
        [
            observations["market_close"] > observations["upper"],
            observations["market_close"] < observations["lower"],
        ],
        [
            "From Above",
            "From Below",
        ],
        default="Already Inside"
    )

    observations = observations[
        observations["approach"] != "Already Inside"
    ].copy()

    observations["actual_distance"] = np.where(
        observations["approach"] == "From Above",
        observations["market_close"] - observations["upper"],
        observations["lower"] - observations["market_close"]
    )

    observations["time_block"] = (
        (
            observations["index"]
            - VALIDATION_START_INDEX
        ) // 1440
    ).astype(int)

    observations["volatility_bin"] = pd.cut(
        observations["atr"],
        bins=[
            -np.inf,
            ATR_Q25,
            ATR_Q50,
            ATR_Q75,
            np.inf
        ],
        labels=[
            "Q1",
            "Q2",
            "Q3",
            "Q4"
        ],
        include_lowest=True
    )

    observations["normalized_distance"] = (
        observations["actual_distance"]
        / observations["atr"]
    )

    observations["width_atr"] = (
        observations["width"]
        / observations["atr"]
    )

    observations = observations.sort_values(
        ["index", "region_id"]
    ).reset_index(drop=True)

    observations["observation_id"] = np.arange(
        len(observations)
    )

    return observations


# ============================================================
# A. TEMPORAL ZONE PERSISTENCE
# ============================================================

def audit_temporal_persistence(regions, threshold_code):
    snapshots = defaultdict(list)

    for row in regions.itertuples():
        snapshots[int(row.index)].append(
            row.parsed_zone_ids
        )

    indices = sorted(snapshots.keys())

    results = []

    for lag in TEMPORAL_LAGS:
        comparisons = 0
        shared_count = 0
        jaccard_values = []
        shared_zone_counts = []

        for index in indices:
            previous_index = index - lag

            if previous_index not in snapshots:
                continue

            previous_sets = snapshots[previous_index]

            for current_set in snapshots[index]:
                comparisons += 1

                best_jaccard = 0.0
                best_shared = 0

                for previous_set in previous_sets:
                    shared = len(
                        current_set & previous_set
                    )

                    similarity = jaccard_similarity(
                        current_set,
                        previous_set
                    )

                    best_jaccard = max(
                        best_jaccard,
                        similarity
                    )

                    best_shared = max(
                        best_shared,
                        shared
                    )

                if best_shared > 0:
                    shared_count += 1

                jaccard_values.append(best_jaccard)
                shared_zone_counts.append(best_shared)

        results.append({
            "threshold": THRESHOLDS[threshold_code],
            "threshold_code": threshold_code,
            "lag_candles": lag,
            "comparisons": comparisons,
            "regions_sharing_at_least_one_zone": shared_count,
            "shared_region_fraction": safe_ratio(
                shared_count,
                comparisons
            ),
            "mean_best_jaccard": (
                np.mean(jaccard_values)
                if jaccard_values else np.nan
            ),
            "median_best_jaccard": (
                np.median(jaccard_values)
                if jaccard_values else np.nan
            ),
            "mean_max_shared_zone_count": (
                np.mean(shared_zone_counts)
                if shared_zone_counts else np.nan
            ),
            "max_shared_zone_count": (
                max(shared_zone_counts)
                if shared_zone_counts else np.nan
            ),
        })

    return results


def audit_zone_lifetimes(regions):
    zone_rows = []

    for row in regions.itertuples():
        for zone_id in row.parsed_zone_ids:
            zone_rows.append({
                "zone_id": zone_id,
                "index": int(row.index),
                "region_id": row.region_id,
            })

    memberships = pd.DataFrame(zone_rows)

    zone_groups = memberships.groupby("zone_id")["index"]

    lifetimes = zone_groups.agg(
        snapshot_count="count",
        distinct_candles="nunique",
        first_index="min",
        last_index="max",
    ).reset_index()

    lifetimes["longest_consecutive_run"] = (
        memberships.groupby("zone_id")["index"]
        .apply(
            lambda values: longest_consecutive_run(
                values.to_numpy()
            )
        )
        .to_numpy()
    )

    summary = {
        "unique_zone_ids": int(len(lifetimes)),
        "total_zone_memberships": int(len(memberships)),
        "mean_distinct_candles_per_zone": float(
            lifetimes["distinct_candles"].mean()
        ),
        "median_distinct_candles_per_zone": float(
            lifetimes["distinct_candles"].median()
        ),
        "max_distinct_candles_per_zone": int(
            lifetimes["distinct_candles"].max()
        ),
        "mean_longest_consecutive_run": float(
            lifetimes["longest_consecutive_run"].mean()
        ),
        "max_longest_consecutive_run": int(
            lifetimes["longest_consecutive_run"].max()
        ),
        "zones_seen_on_multiple_candles": int(
            (lifetimes["distinct_candles"] > 1).sum()
        ),
    }

    return summary, memberships, lifetimes


# ============================================================
# B. WITHIN-CANDLE SPATIAL OVERLAP
# ============================================================

def audit_within_candle_overlap(regions, threshold_code):
    pair_count = 0
    overlapping_pairs = 0
    candles_with_overlap = 0
    candles_with_multiple_regions = 0

    overlap_counts = []

    for index, group in regions.groupby("index"):
        rows = group[
            ["lower", "upper"]
        ].to_numpy()

        count = len(rows)

        if count < 2:
            continue

        candles_with_multiple_regions += 1

        candle_pairs = 0
        candle_overlaps = 0

        for i in range(count):
            for j in range(i + 1, count):
                candle_pairs += 1

                overlap = (
                    rows[i, 0] <= rows[j, 1]
                    and rows[j, 0] <= rows[i, 1]
                )

                if overlap:
                    candle_overlaps += 1

        pair_count += candle_pairs
        overlapping_pairs += candle_overlaps

        overlap_counts.append(candle_overlaps)

        if candle_overlaps > 0:
            candles_with_overlap += 1

    return {
        "threshold": THRESHOLDS[threshold_code],
        "threshold_code": threshold_code,
        "candles_with_multiple_regions": (
            candles_with_multiple_regions
        ),
        "total_region_pairs": pair_count,
        "overlapping_region_pairs": overlapping_pairs,
        "overlap_pair_fraction": safe_ratio(
            overlapping_pairs,
            pair_count
        ),
        "candles_with_at_least_one_overlap": (
            candles_with_overlap
        ),
        "fraction_multi_region_candles_with_overlap": (
            safe_ratio(
                candles_with_overlap,
                candles_with_multiple_regions
            )
        ),
        "mean_overlapping_pairs_per_multi_region_candle": (
            np.mean(overlap_counts)
            if overlap_counts else np.nan
        ),
        "maximum_overlapping_pairs_on_one_candle": (
            max(overlap_counts)
            if overlap_counts else 0
        ),
    }


# ============================================================
# C. RANDOMIZATION STRATUM HETEROGENEITY
# ============================================================

def audit_strata(observations, threshold_code):
    group_columns = [
        "approach",
        "time_block",
        "volatility_bin",
    ]

    records = []

    grouped = observations.groupby(
        group_columns,
        observed=True,
        dropna=False
    )

    for keys, group in grouped:
        approach, time_block, volatility_bin = keys

        composition_counts = (
            group["composition"]
            .fillna("Missing")
            .astype(str)
            .value_counts()
            .to_dict()
        )

        records.append({
            "threshold": THRESHOLDS[threshold_code],
            "threshold_code": threshold_code,
            "approach": approach,
            "time_block": int(time_block),
            "volatility_bin": str(volatility_bin),
            "observation_count": len(group),

            "atr_min": group["atr"].min(),
            "atr_median": group["atr"].median(),
            "atr_max": group["atr"].max(),
            "atr_cv": coefficient_of_variation(
                group["atr"]
            ),

            "width_min": group["width"].min(),
            "width_median": group["width"].median(),
            "width_max": group["width"].max(),
            "width_cv": coefficient_of_variation(
                group["width"]
            ),

            "width_atr_cv": coefficient_of_variation(
                group["width_atr"]
            ),

            "zone_count_min": group["zone_count"].min(),
            "zone_count_median": group["zone_count"].median(),
            "zone_count_max": group["zone_count"].max(),
            "zone_count_unique": (
                group["zone_count"].nunique()
            ),

            "composition_unique": (
                group["composition"].nunique()
            ),

            "composition_counts": json.dumps(
                composition_counts,
                sort_keys=True
            ),

            "distance_min": group["actual_distance"].min(),
            "distance_median": group["actual_distance"].median(),
            "distance_max": group["actual_distance"].max(),

            "normalized_distance_cv": (
                coefficient_of_variation(
                    group["normalized_distance"]
                )
            ),
        })

    return records


# ============================================================
# D. CLUSTER AND OBSERVATION DEPENDENCE
# ============================================================

def audit_cluster_dependence(
    regions,
    observations,
    memberships,
    zone_lifetimes,
    threshold_code
):
    region_counts = (
        regions.groupby("index")
        .size()
    )

    observation_counts = (
        observations.groupby("index")
        .size()
    )

    membership_counts = (
        memberships.groupby("zone_id")
        .size()
    )

    multi_snapshot_zones = int(
        (membership_counts > 1).sum()
    )

    total_memberships = len(memberships)

    unique_zones = memberships["zone_id"].nunique()

    shared_memberships = int(
        (membership_counts - 1)
        .clip(lower=0)
        .sum()
    )

    observations_with_same_candle_peers = int(
        observation_counts[
            observation_counts > 1
        ].sum()
    )

    observations_with_zone_reuse = 0

    observation_zone_counts = defaultdict(list)

    for row in observations.itertuples():
        for zone_id in row.parsed_zone_ids:
            observation_zone_counts[zone_id].append(
                int(row.observation_id)
            )

    reused_zone_ids = {
        zone_id
        for zone_id, ids in observation_zone_counts.items()
        if len(ids) > 1
    }

    reused_observations = set()

    for zone_id in reused_zone_ids:
        reused_observations.update(
            observation_zone_counts[zone_id]
        )

    observations_with_zone_reuse = len(
        reused_observations
    )

    return {
        "threshold": THRESHOLDS[threshold_code],
        "threshold_code": threshold_code,

        "region_snapshots": len(regions),
        "candles_with_regions": regions["index"].nunique(),

        "mean_regions_per_candle": (
            region_counts.mean()
        ),
        "maximum_regions_per_candle": int(
            region_counts.max()
        ),

        "candles_with_multiple_regions": int(
            (region_counts > 1).sum()
        ),

        "eligible_observations": len(observations),

        "candles_with_multiple_observations": int(
            (observation_counts > 1).sum()
        ),

        "observations_on_multi_observation_candles": (
            observations_with_same_candle_peers
        ),

        "unique_underlying_zone_ids": int(
            unique_zones
        ),

        "total_zone_memberships": int(
            total_memberships
        ),

        "zone_memberships_beyond_first_occurrence": (
            shared_memberships
        ),

        "zones_appearing_in_multiple_region_snapshots": (
            multi_snapshot_zones
        ),

        "observations_sharing_zone_ids_with_other_observations": (
            observations_with_zone_reuse
        ),

        "fraction_observations_sharing_zone_ids": (
            safe_ratio(
                observations_with_zone_reuse,
                len(observations)
            )
        ),

        "mean_zone_lifetime_candles": (
            zone_lifetimes["distinct_candles"].mean()
        ),

        "maximum_zone_lifetime_candles": int(
            zone_lifetimes["distinct_candles"].max()
        ),
    }


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 78)
    print("ATLAS V20.21 - RANDOMIZATION STRUCTURE AND DEPENDENCE AUDIT")
    print("=" * 78)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    market = load_market()

    print(
        f"\nMarket rows loaded: {len(market):,}"
    )

    all_temporal = []
    all_strata = []
    all_overlap = []
    all_summary = []

    for threshold_code in THRESHOLDS:
        threshold = THRESHOLDS[threshold_code]

        print("\n" + "-" * 78)
        print(f"THRESHOLD: {threshold:.2f} ATR")
        print("-" * 78)

        regions = load_regions(threshold_code)

        regions = align_regions_to_market(
            regions,
            market,
            threshold_code
        )

        observations = reconstruct_actual_observations(
            regions
        )

        print(
            f"Region snapshots: {len(regions):,}"
        )

        print(
            f"Eligible observations: {len(observations):,}"
        )

        # A. Temporal persistence.
        temporal = audit_temporal_persistence(
            regions,
            threshold_code
        )

        all_temporal.extend(temporal)

        zone_summary, memberships, zone_lifetimes = (
            audit_zone_lifetimes(regions)
        )

        # B. Within-candle interval overlap.
        overlap = audit_within_candle_overlap(
            regions,
            threshold_code
        )

        all_overlap.append(overlap)

        # C. Stratum heterogeneity.
        strata = audit_strata(
            observations,
            threshold_code
        )

        all_strata.extend(strata)

        # D. Cluster dependence.
        cluster = audit_cluster_dependence(
            regions,
            observations,
            memberships,
            zone_lifetimes,
            threshold_code
        )

        summary = {
            "threshold": threshold,
            "threshold_code": threshold_code,

            "market_rows": len(market),
            "region_snapshots": len(regions),
            "eligible_observations": len(observations),

            "from_above_observations": int(
                (observations["approach"] == "From Above").sum()
            ),

            "from_below_observations": int(
                (observations["approach"] == "From Below").sum()
            ),

            "randomization_strata": len(strata),

            "singleton_strata": sum(
                row["observation_count"] == 1
                for row in strata
            ),

            "small_strata_le_5": sum(
                row["observation_count"] <= 5
                for row in strata
            ),

            "small_strata_le_10": sum(
                row["observation_count"] <= 10
                for row in strata
            ),

            **zone_summary,
            **cluster,
        }

        all_summary.append(summary)

        print(
            f"Unique underlying zones: "
            f"{zone_summary['unique_zone_ids']:,}"
        )

        print(
            f"Mean distinct candles per zone: "
            f"{zone_summary['mean_distinct_candles_per_zone']:.2f}"
        )

        print(
            f"Maximum consecutive zone run: "
            f"{zone_summary['max_longest_consecutive_run']:,} candles"
        )

        print(
            f"Within-candle overlapping pair fraction: "
            f"{overlap['overlap_pair_fraction']:.4f}"
        )

        print(
            f"Randomization strata: {len(strata):,}"
        )

        print(
            f"Singleton strata: "
            f"{summary['singleton_strata']:,}"
        )

        print(
            f"Observations sharing zone IDs: "
            f"{cluster['observations_sharing_zone_ids_with_other_observations']:,}"
        )

    # ========================================================
    # SAVE OUTPUTS
    # ========================================================

    summary_df = pd.DataFrame(all_summary)

    temporal_df = pd.DataFrame(all_temporal)

    overlap_df = pd.DataFrame(all_overlap)

    strata_df = pd.DataFrame(all_strata)

    summary_file = (
        OUTPUT_DIR
        / "v20_21_structure_summary.csv"
    )

    temporal_file = (
        OUTPUT_DIR
        / "v20_21_temporal_persistence.csv"
    )

    overlap_file = (
        OUTPUT_DIR
        / "v20_21_within_candle_overlap.csv"
    )

    strata_file = (
        OUTPUT_DIR
        / "v20_21_stratum_diagnostics.csv"
    )

    summary_df.to_csv(
        summary_file,
        index=False
    )

    temporal_df.to_csv(
        temporal_file,
        index=False
    )

    overlap_df.to_csv(
        overlap_file,
        index=False
    )

    strata_df.to_csv(
        strata_file,
        index=False
    )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n" + "=" * 78)
    print("V20.21 COMPLETED")
    print("=" * 78)

    print("\nSTRUCTURE SUMMARY")

    display_columns = [
        "threshold",
        "region_snapshots",
        "eligible_observations",
        "unique_underlying_zone_ids",
        "mean_distinct_candles_per_zone",
        "max_longest_consecutive_run",
        "randomization_strata",
        "singleton_strata",
    ]

    print(
        summary_df[display_columns].to_string(
            index=False
        )
    )

    print("\nTEMPORAL PERSISTENCE")

    print(
        temporal_df[
            [
                "threshold",
                "lag_candles",
                "comparisons",
                "shared_region_fraction",
                "mean_best_jaccard",
            ]
        ].to_string(index=False)
    )

    print("\nWITHIN-CANDLE OVERLAP")

    print(
        overlap_df[
            [
                "threshold",
                "total_region_pairs",
                "overlapping_region_pairs",
                "overlap_pair_fraction",
                "candles_with_at_least_one_overlap",
            ]
        ].to_string(index=False)
    )

    print("\nOUTPUT FILES")

    print(summary_file)
    print(temporal_file)
    print(overlap_file)
    print(strata_file)

    print("\nNo randomization tests or ML training were performed.")


if __name__ == "__main__":
    main()