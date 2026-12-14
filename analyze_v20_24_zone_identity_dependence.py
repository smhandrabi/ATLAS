from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# ATLAS V20.24
# ZONE IDENTITY AND TEMPORAL DEPENDENCE AUDIT
# ============================================================

BASE_DIR = Path("data/processed/v19")
REGION_DIR = BASE_DIR / "v20_11" / "regions"

MARKET_FILE = BASE_DIR / "validation_market_v19.csv"

OUTPUT_DIR = BASE_DIR / "v20_24_zone_identity_dependence"

VALIDATION_START_INDEX = 94932

THRESHOLDS = ["015", "025", "035"]

MAX_ACF_LAG = 288
MIN_ACF_PAIRS = 100

PERSISTENCE_LAGS = [1, 3, 6, 12, 24, 48, 96, 144, 288]


# ============================================================
# LOADING AND VALIDATION
# ============================================================

def require_columns(df, required, label):
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{label} missing columns: {sorted(missing)}"
        )


def load_market():
    market = pd.read_csv(MARKET_FILE)

    require_columns(
        market,
        {"time"},
        "Validation market",
    )

    market["time"] = pd.to_datetime(
        market["time"],
        errors="raise",
    )

    return market.reset_index(drop=True)


def load_regions(threshold):
    path = REGION_DIR / (
        f"validation_regions_{threshold}.csv"
    )

    regions = pd.read_csv(path)

    required = {
        "index",
        "time",
        "region_id",
        "zone_ids",
        "lower",
        "upper",
        "width",
        "atr",
    }

    require_columns(
        regions,
        required,
        path.name,
    )

    regions["index"] = pd.to_numeric(
        regions["index"],
        errors="raise",
    ).astype(int)

    regions["time"] = pd.to_datetime(
        regions["time"],
        errors="raise",
    )

    if regions["region_id"].duplicated().any():
        raise ValueError(
            f"Duplicate region IDs in {path.name}"
        )

    return regions


def validate_alignment(regions, market):
    positions = (
        regions["index"].to_numpy()
        - VALIDATION_START_INDEX
    )

    if np.any(positions < 0):
        raise ValueError(
            "Region index before validation start."
        )

    if np.any(positions >= len(market)):
        raise ValueError(
            "Region index exceeds market data."
        )

    market_times = (
        market["time"]
        .iloc[positions]
        .reset_index(drop=True)
    )

    region_times = (
        regions["time"]
        .reset_index(drop=True)
    )

    if not np.array_equal(
        market_times.to_numpy(),
        region_times.to_numpy(),
    ):
        raise ValueError(
            "Region timestamps do not align with market."
        )


# ============================================================
# ZONE ID PARSING
# ============================================================

def parse_zone_ids(value):
    if pd.isna(value):
        return set()

    return {
        item.strip()
        for item in str(value).split(",")
        if item.strip()
    }


# ============================================================
# CANDLE-LEVEL IDENTITY SERIES
# ============================================================

def build_candle_series(regions, market):
    grouped = {
        int(index): group
        for index, group in regions.groupby("index")
    }

    records = []

    previous_zone_set = set()

    for position in range(len(market)):
        index = VALIDATION_START_INDEX + position

        group = grouped.get(index)

        current_zone_set = set()

        continuing_zone_set = set()
        new_zone_set = set()

        continuing_regions = 0
        new_only_regions = 0
        mixed_regions = 0

        if group is not None:
            for value in group["zone_ids"]:
                zone_set = parse_zone_ids(value)

                continuing = (
                    zone_set & previous_zone_set
                )

                new = (
                    zone_set - previous_zone_set
                )

                current_zone_set.update(zone_set)

                continuing_zone_set.update(
                    continuing
                )

                new_zone_set.update(new)

                if continuing and new:
                    mixed_regions += 1

                elif continuing:
                    continuing_regions += 1

                elif new:
                    new_only_regions += 1

        records.append({
            "index": index,
            "time": market.iloc[position]["time"],

            "region_observation_count": (
                0 if group is None else len(group)
            ),

            "unique_zone_count": len(
                current_zone_set
            ),

            "continuing_zone_count": len(
                continuing_zone_set
            ),

            "new_zone_count": len(
                new_zone_set
            ),

            "continuing_region_count": (
                continuing_regions
            ),

            "new_only_region_count": (
                new_only_regions
            ),

            "mixed_region_count": mixed_regions,

            "previous_zone_overlap_count": len(
                current_zone_set & previous_zone_set
            ),

            "previous_zone_overlap_fraction": (
                len(
                    current_zone_set & previous_zone_set
                ) / len(current_zone_set)
                if current_zone_set
                else np.nan
            ),
        })

        previous_zone_set = current_zone_set

    return pd.DataFrame(records)


# ============================================================
# LAGGED ZONE PERSISTENCE
# ============================================================

def calculate_zone_persistence(regions):
    grouped = {}

    for index, group in regions.groupby("index"):
        zone_set = set()

        for value in group["zone_ids"]:
            zone_set.update(parse_zone_ids(value))

        grouped[int(index)] = zone_set

    if not grouped:
        return pd.DataFrame()

    first_index = VALIDATION_START_INDEX
    last_index = max(grouped)

    records = []

    for lag in PERSISTENCE_LAGS:
        total_pairs = 0
        pairs_with_overlap = 0

        total_current = 0
        total_shared = 0

        jaccard_values = []

        for index in range(
            first_index + lag,
            last_index + 1,
        ):
            current = grouped.get(index, set())
            previous = grouped.get(index - lag, set())

            if not current:
                continue

            total_pairs += 1

            shared = current & previous
            union = current | previous

            total_current += len(current)
            total_shared += len(shared)

            if shared:
                pairs_with_overlap += 1

            if union:
                jaccard_values.append(
                    len(shared) / len(union)
                )

        records.append({
            "lag_candles": lag,

            "candle_pairs_with_current_zones": (
                total_pairs
            ),

            "pairs_with_any_shared_zone": (
                pairs_with_overlap
            ),

            "fraction_pairs_with_shared_zone": (
                pairs_with_overlap / total_pairs
                if total_pairs else np.nan
            ),

            "current_zone_memberships": total_current,

            "shared_zone_memberships": total_shared,

            "fraction_current_memberships_shared": (
                total_shared / total_current
                if total_current else np.nan
            ),

            "mean_jaccard": (
                np.mean(jaccard_values)
                if jaccard_values else np.nan
            ),
        })

    return pd.DataFrame(records)


# ============================================================
# AUTOCORRELATION
# ============================================================

def calculate_acf(values, lag):
    values = np.asarray(values, dtype=float)

    if lag <= 0 or lag >= len(values):
        return np.nan, 0

    x = values[:-lag]
    y = values[lag:]

    valid = np.isfinite(x) & np.isfinite(y)

    x = x[valid]
    y = y[valid]

    count = len(x)

    if count < MIN_ACF_PAIRS:
        return np.nan, count

    x = x - np.mean(x)
    y = y - np.mean(y)

    denominator = np.sqrt(
        np.sum(x ** 2) * np.sum(y ** 2)
    )

    if denominator == 0:
        return np.nan, count

    return (
        float(np.sum(x * y) / denominator),
        count,
    )


def calculate_series_acf(candle_series, threshold):
    columns = [
        "region_observation_count",
        "unique_zone_count",
        "continuing_zone_count",
        "new_zone_count",
        "continuing_region_count",
        "new_only_region_count",
        "mixed_region_count",
    ]

    records = []

    for column in columns:
        values = candle_series[column].to_numpy(
            dtype=float
        )

        for lag in range(1, MAX_ACF_LAG + 1):
            acf, pairs = calculate_acf(
                values,
                lag,
            )

            records.append({
                "threshold": threshold,
                "series": column,
                "lag_candles": lag,
                "lag_minutes": lag * 5,
                "acf": acf,
                "valid_pairs": pairs,
            })

    return pd.DataFrame(records)


# ============================================================
# DESCRIPTIVE SUMMARY
# ============================================================

def build_summary(candle_series, threshold):
    columns = [
        "region_observation_count",
        "unique_zone_count",
        "continuing_zone_count",
        "new_zone_count",
        "continuing_region_count",
        "new_only_region_count",
        "mixed_region_count",
    ]

    records = []

    for column in columns:
        values = candle_series[column].to_numpy(
            dtype=float
        )

        records.append({
            "threshold": threshold,
            "series": column,
            "mean": np.mean(values),
            "median": np.median(values),
            "std": np.std(values),
            "minimum": np.min(values),
            "maximum": np.max(values),
            "zero_candles": int(
                np.sum(values == 0)
            ),
            "nonzero_candles": int(
                np.sum(values > 0)
            ),
        })

    return pd.DataFrame(records)


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print(
        "ATLAS V20.24 - ZONE IDENTITY AND "
        "TEMPORAL DEPENDENCE AUDIT"
    )
    print("=" * 78)

    market = load_market()

    print(
        f"\nValidation market candles: {len(market):,}"
    )

    all_acf = []
    all_persistence = []
    all_summaries = []

    for threshold in THRESHOLDS:
        print("\n" + "-" * 78)
        print(f"THRESHOLD: {threshold}")
        print("-" * 78)

        regions = load_regions(threshold)

        print(
            f"Region observations: {len(regions):,}"
        )

        validate_alignment(
            regions,
            market,
        )

        candle_series = build_candle_series(
            regions,
            market,
        )

        persistence = calculate_zone_persistence(
            regions,
        )

        acf = calculate_series_acf(
            candle_series,
            threshold,
        )

        summary = build_summary(
            candle_series,
            threshold,
        )

        candle_series.to_csv(
            OUTPUT_DIR
            / f"v20_24_candle_identity_{threshold}.csv",
            index=False,
        )

        persistence.to_csv(
            OUTPUT_DIR
            / f"v20_24_zone_persistence_{threshold}.csv",
            index=False,
        )

        acf.to_csv(
            OUTPUT_DIR
            / f"v20_24_identity_acf_{threshold}.csv",
            index=False,
        )

        summary.to_csv(
            OUTPUT_DIR
            / f"v20_24_identity_summary_{threshold}.csv",
            index=False,
        )

        all_acf.append(acf)

        all_persistence.append(
            persistence.assign(threshold=threshold)
        )

        all_summaries.append(summary)

        print("\nCandle-level totals:")

        columns = [
            "region_observation_count",
            "unique_zone_count",
            "continuing_zone_count",
            "new_zone_count",
            "continuing_region_count",
            "new_only_region_count",
            "mixed_region_count",
        ]

        print(
            candle_series[columns].sum().to_string()
        )

        print("\nZone persistence:")

        print(
            persistence[
                [
                    "lag_candles",
                    "fraction_pairs_with_shared_zone",
                    "fraction_current_memberships_shared",
                    "mean_jaccard",
                ]
            ].to_string(index=False)
        )

    pd.concat(
        all_acf,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "v20_24_combined_acf.csv",
        index=False,
    )

    pd.concat(
        all_persistence,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "v20_24_combined_persistence.csv",
        index=False,
    )

    pd.concat(
        all_summaries,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "v20_24_combined_summary.csv",
        index=False,
    )

    print("\n" + "=" * 78)
    print("V20.24 COMPLETED")
    print("=" * 78)

    print(f"\nOutput directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()