from pathlib import Path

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
    / "v20_22"
    / "temporal_dependence"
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

# Detailed ACF lags for reporting.
REPORT_LAGS = [
    1, 2, 3, 6, 12,
    24, 48, 96, 144,
    288, 576, 1440
]

# Full lag range for dependence-decay diagnostics.
MAX_ACF_LAG = 288

# Number of consecutive lags below the approximate
# noise threshold required for a decay indicator.
DECAY_CONSECUTIVE_LAGS = 3

# Minimum valid pairs for an ACF calculation.
MIN_ACF_PAIRS = 100

REQUIRED_REGION_COLUMNS = {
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

REQUIRED_MARKET_COLUMNS = {
    "close",
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def require_columns(data, required, label):
    missing = sorted(
        required - set(data.columns)
    )

    if missing:
        raise ValueError(
            f"{label} is missing columns: {missing}"
        )


def safe_ratio(a, b):
    if b == 0:
        return np.nan

    return a / b


def parse_zone_ids(value):
    if pd.isna(value):
        return set()

    text = str(value).strip()

    if not text:
        return set()

    return {
        token.strip()
        for token in text.split(",")
        if token.strip()
    }


# ============================================================
# LOAD MARKET
# ============================================================

def load_market():
    if not MARKET_FILE.exists():
        raise FileNotFoundError(
            f"Market file not found: {MARKET_FILE}"
        )

    market = pd.read_csv(MARKET_FILE)

    require_columns(
        market,
        REQUIRED_MARKET_COLUMNS,
        "Market file"
    )

    if len(market) == 0:
        raise ValueError(
            "Market file is empty."
        )

    market["close"] = pd.to_numeric(
        market["close"],
        errors="coerce"
    )

    if market["close"].isna().any():
        raise ValueError(
            "Market close contains invalid values."
        )

    if "atr" in market.columns:
        market["atr"] = pd.to_numeric(
            market["atr"],
            errors="coerce"
        )

        if market["atr"].isna().any():
            raise ValueError(
                "Market ATR contains invalid values."
            )

    return market


# ============================================================
# LOAD AND ALIGN REGIONS
# ============================================================

def load_regions(
    threshold_code,
    market
):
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
        REQUIRED_REGION_COLUMNS,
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
            f"Invalid numeric values in {threshold_code}."
        )

    regions["index"] = (
        regions["index"].astype(int)
    )

    regions["region_id"] = (
        regions["region_id"].astype(str)
    )

    if regions["region_id"].duplicated().any():
        raise ValueError(
            f"Duplicate region IDs in {threshold_code}."
        )

    if (regions["atr"] <= 0).any():
        raise ValueError(
            f"Non-positive ATR in {threshold_code}."
        )

    if (regions["upper"] < regions["lower"]).any():
        raise ValueError(
            f"Invalid interval bounds in {threshold_code}."
        )

    positions = (
        regions["index"]
        - VALIDATION_START_INDEX
    )

    if (
        (positions < 0).any()
        or (positions >= len(market)).any()
    ):
        raise ValueError(
            f"Market alignment failed for {threshold_code}."
        )

    positions = positions.to_numpy()

    regions["market_close"] = (
        market["close"].to_numpy()[positions]
    )

    # Timestamp alignment.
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

        if (
            region_times.isna().any()
            or market_times.isna().any()
        ):
            raise ValueError(
                "Invalid timestamps detected."
            )

        expected_times = (
            market_times.iloc[positions]
            .reset_index(drop=True)
        )

        actual_times = (
            region_times.reset_index(drop=True)
        )

        if not actual_times.equals(expected_times):
            raise ValueError(
                f"Timestamp alignment failed for {threshold_code}."
            )

    # ATR alignment.
    if "atr" in market.columns:
        expected_atr = (
            market["atr"]
            .iloc[positions]
            .to_numpy()
        )

        if not np.allclose(
            regions["atr"].to_numpy(),
            expected_atr,
            rtol=1e-6,
            atol=1e-8
        ):
            raise ValueError(
                f"ATR alignment failed for {threshold_code}."
            )

    return regions


# ============================================================
# RECONSTRUCT ACTUAL OBSERVATIONS
# ============================================================

def reconstruct_observations(regions):
    data = regions.copy()

    data["approach"] = np.select(
        [
            data["market_close"] > data["upper"],
            data["market_close"] < data["lower"],
        ],
        [
            "From Above",
            "From Below",
        ],
        default="Already Inside"
    )

    data = data[
        data["approach"] != "Already Inside"
    ].copy()

    data["actual_distance"] = np.where(
        data["approach"] == "From Above",
        data["market_close"] - data["upper"],
        data["lower"] - data["market_close"]
    )

    data["normalized_distance"] = (
        data["actual_distance"]
        / data["atr"]
    )

    data["width_atr"] = (
        data["width"]
        / data["atr"]
    )

    data["time_block"] = (
        (
            data["index"]
            - VALIDATION_START_INDEX
        ) // 1440
    )

    data["volatility_bin"] = pd.cut(
        data["atr"],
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

    data = data.sort_values(
        ["index", "region_id"]
    ).reset_index(drop=True)

    data["observation_id"] = np.arange(
        len(data)
    )

    return data


# ============================================================
# BUILD COMPLETE CANDLE-LEVEL SERIES
# ============================================================

def build_candle_series(
    observations,
    market_length
):
    start = VALIDATION_START_INDEX

    indices = np.arange(
        start,
        start + market_length
    )

    series = pd.DataFrame({
        "index": indices
    })

    series["time_position"] = np.arange(
        market_length
    )

    # Observation counts.
    total_counts = (
        observations.groupby("index")
        .size()
    )

    above = observations[
        observations["approach"] == "From Above"
    ]

    below = observations[
        observations["approach"] == "From Below"
    ]

    above_counts = (
        above.groupby("index")
        .size()
    )

    below_counts = (
        below.groupby("index")
        .size()
    )

    series["total_observation_count"] = (
        series["index"]
        .map(total_counts)
        .fillna(0)
    )

    series["above_observation_count"] = (
        series["index"]
        .map(above_counts)
        .fillna(0)
    )

    series["below_observation_count"] = (
        series["index"]
        .map(below_counts)
        .fillna(0)
    )

    # Presence indicators.
    series["any_observation"] = (
        series["total_observation_count"] > 0
    ).astype(float)

    series["above_presence"] = (
        series["above_observation_count"] > 0
    ).astype(float)

    series["below_presence"] = (
        series["below_observation_count"] > 0
    ).astype(float)

    # Per-candle average normalized distance.
    mean_distance = (
        observations.groupby("index")[
            "normalized_distance"
        ].mean()
    )

    above_distance = (
        above.groupby("index")[
            "normalized_distance"
        ].mean()
    )

    below_distance = (
        below.groupby("index")[
            "normalized_distance"
        ].mean()
    )

    series["mean_normalized_distance"] = (
        series["index"].map(mean_distance)
    )

    series["above_mean_normalized_distance"] = (
        series["index"].map(above_distance)
    )

    series["below_mean_normalized_distance"] = (
        series["index"].map(below_distance)
    )

    # Per-candle average region width in ATR.
    mean_width = (
        observations.groupby("index")[
            "width_atr"
        ].mean()
    )

    above_width = (
        above.groupby("index")[
            "width_atr"
        ].mean()
    )

    below_width = (
        below.groupby("index")[
            "width_atr"
        ].mean()
    )

    series["mean_width_atr"] = (
        series["index"].map(mean_width)
    )

    series["above_mean_width_atr"] = (
        series["index"].map(above_width)
    )

    series["below_mean_width_atr"] = (
        series["index"].map(below_width)
    )

    return series


# ============================================================
# AUTOCORRELATION
# ============================================================

def calculate_acf(values, lag):
    values = np.asarray(
        values,
        dtype=float
    )

    if lag <= 0 or lag >= len(values):
        return np.nan, 0

    x = values[:-lag]
    y = values[lag:]

    valid = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x = x[valid]
    y = y[valid]

    n_pairs = len(x)

    if n_pairs < MIN_ACF_PAIRS:
        return np.nan, n_pairs

    x_centered = x - x.mean()
    y_centered = y - y.mean()

    denominator = np.sqrt(
        np.sum(x_centered ** 2)
        * np.sum(y_centered ** 2)
    )

    if denominator == 0:
        return np.nan, n_pairs

    acf = (
        np.sum(x_centered * y_centered)
        / denominator
    )

    return float(acf), n_pairs


# ============================================================
# FULL ACF PROFILE
# ============================================================

def calculate_acf_profile(
    values,
    threshold,
    approach,
    series_name
):
    results = []

    for lag in range(
        1,
        MAX_ACF_LAG + 1
    ):
        acf, n_pairs = calculate_acf(
            values,
            lag
        )

        results.append({
            "threshold": threshold,
            "approach": approach,
            "series": series_name,
            "lag_candles": lag,
            "lag_minutes": lag * 5,
            "acf": acf,
            "valid_pairs": n_pairs,
        })

    return results


# ============================================================
# DEPENDENCE DECAY
# ============================================================

def find_decay_lag(
    profile,
    threshold_value,
    consecutive=DECAY_CONSECUTIVE_LAGS
):
    acf_values = [
        row["acf"]
        for row in profile
    ]

    pair_counts = [
        row["valid_pairs"]
        for row in profile
    ]

    for start in range(
        0,
        len(acf_values) - consecutive + 1
    ):
        segment = acf_values[
            start:start + consecutive
        ]

        pairs = pair_counts[
            start:start + consecutive
        ]

        if any(
            not np.isfinite(value)
            for value in segment
        ):
            continue

        if any(
            value < MIN_ACF_PAIRS
            for value in pairs
        ):
            continue

        if all(
            abs(value) < threshold_value
            for value in segment
        ):
            return start + 1

    return np.nan


# ============================================================
# APPROXIMATE EFFECTIVE SAMPLE SIZE
# ============================================================

def estimate_effective_sample_size(
    values,
    profile
):
    values = np.asarray(
        values,
        dtype=float
    )

    valid_count = int(
        np.isfinite(values).sum()
    )

    if valid_count < MIN_ACF_PAIRS:
        return np.nan, np.nan

    autocorrelation_sum = 0.0

    for row in profile:
        acf = row["acf"]

        if not np.isfinite(acf):
            break

        # Initial positive sequence:
        # stop at the first non-positive ACF.
        if acf <= 0:
            break

        autocorrelation_sum += acf

    integrated_time = (
        1 + 2 * autocorrelation_sum
    )

    if integrated_time <= 0:
        return np.nan, np.nan

    effective_n = (
        valid_count / integrated_time
    )

    effective_n = min(
        valid_count,
        max(1.0, effective_n)
    )

    return (
        float(effective_n),
        float(integrated_time)
    )


# ============================================================
# PROCESS ONE SERIES
# ============================================================

def analyse_series(
    values,
    threshold,
    approach,
    series_name
):
    values = np.asarray(
        values,
        dtype=float
    )

    profile = calculate_acf_profile(
        values,
        threshold,
        approach,
        series_name
    )

    report = []

    for lag in REPORT_LAGS:
        acf, n_pairs = calculate_acf(
            values,
            lag
        )

        report.append({
            "threshold": threshold,
            "approach": approach,
            "series": series_name,
            "lag_candles": lag,
            "lag_minutes": lag * 5,
            "acf": acf,
            "valid_pairs": n_pairs,
        })

    finite_values = values[
        np.isfinite(values)
    ]

    n_valid = len(finite_values)

    noise_threshold = (
        1.96 / np.sqrt(n_valid)
        if n_valid > 0
        else np.nan
    )

    decay_lag = find_decay_lag(
        profile,
        noise_threshold
    )

    effective_n, integrated_time = (
        estimate_effective_sample_size(
            values,
            profile
        )
    )

    summary = {
        "threshold": threshold,
        "approach": approach,
        "series": series_name,
        "total_candles": len(values),
        "valid_candles": n_valid,
        "mean": (
            np.mean(finite_values)
            if n_valid else np.nan
        ),
        "std": (
            np.std(finite_values, ddof=1)
            if n_valid > 1 else np.nan
        ),
        "acf_lag_1": profile[0]["acf"],
        "acf_lag_3": profile[2]["acf"],
        "acf_lag_6": profile[5]["acf"],
        "acf_lag_12": profile[11]["acf"],
        "acf_lag_24": profile[23]["acf"],
        "acf_lag_48": profile[47]["acf"],
        "acf_lag_96": profile[95]["acf"],
        "acf_lag_288": profile[287]["acf"],
        "approx_noise_threshold": noise_threshold,
        "estimated_decay_lag": decay_lag,
        "estimated_decay_minutes": (
            decay_lag * 5
            if np.isfinite(decay_lag)
            else np.nan
        ),
        "approx_effective_sample_size": effective_n,
        "approx_integrated_autocorrelation_time": (
            integrated_time
        ),
    }

    return report, profile, summary


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 78)
    print(
        "ATLAS V20.22 - TEMPORAL DEPENDENCE AUDIT"
    )
    print("=" * 78)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    market = load_market()

    print(
        f"\nMarket candles: {len(market):,}"
    )

    all_report = []
    all_full_profiles = []
    all_summaries = []

    series_definitions = [
        (
            "All",
            "any_observation",
            [
                "total_observation_count",
                "any_observation",
                "mean_normalized_distance",
                "mean_width_atr",
            ]
        ),
        (
            "From Above",
            "above_presence",
            [
                "above_observation_count",
                "above_presence",
                "above_mean_normalized_distance",
                "above_mean_width_atr",
            ]
        ),
        (
            "From Below",
            "below_presence",
            [
                "below_observation_count",
                "below_presence",
                "below_mean_normalized_distance",
                "below_mean_width_atr",
            ]
        ),
    ]

    for threshold_code, threshold in THRESHOLDS.items():
        print("\n" + "-" * 78)
        print(
            f"THRESHOLD: {threshold:.2f} ATR"
        )
        print("-" * 78)

        regions = load_regions(
            threshold_code,
            market
        )

        observations = reconstruct_observations(
            regions
        )

        candle_series = build_candle_series(
            observations,
            len(market)
        )

        print(
            f"Region snapshots: {len(regions):,}"
        )

        print(
            f"Eligible observations: {len(observations):,}"
        )

        for approach, _, columns in series_definitions:
            for column in columns:
                series_name = column

                values = candle_series[
                    column
                ].to_numpy(dtype=float)

                report, profile, summary = (
                    analyse_series(
                        values,
                        threshold,
                        approach,
                        series_name
                    )
                )

                all_report.extend(report)

                for row in profile:
                    all_full_profiles.append(row)

                all_summaries.append(summary)

        print(
            "Temporal series analysed:",
            sum(len(item[2]) for item in series_definitions)
        )

    # ========================================================
    # SAVE OUTPUTS
    # ========================================================

    report_df = pd.DataFrame(
        all_report
    )

    profile_df = pd.DataFrame(
        all_full_profiles
    )

    summary_df = pd.DataFrame(
        all_summaries
    )

    report_file = (
        OUTPUT_DIR
        / "v20_22_temporal_acf_report.csv"
    )

    profile_file = (
        OUTPUT_DIR
        / "v20_22_full_acf_profiles.csv"
    )

    summary_file = (
        OUTPUT_DIR
        / "v20_22_dependence_summary.csv"
    )

    report_df.to_csv(
        report_file,
        index=False
    )

    profile_df.to_csv(
        profile_file,
        index=False
    )

    summary_df.to_csv(
        summary_file,
        index=False
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 78)
    print("V20.22 COMPLETED")
    print("=" * 78)

    print("\nDEPENDENCE SUMMARY")

    display_columns = [
        "threshold",
        "approach",
        "series",
        "valid_candles",
        "acf_lag_1",
        "acf_lag_6",
        "acf_lag_12",
        "acf_lag_24",
        "estimated_decay_lag",
        "approx_effective_sample_size",
    ]

    print(
        summary_df[display_columns].to_string(
            index=False
        )
    )

    print("\nOUTPUT FILES")

    print(report_file)
    print(profile_file)
    print(summary_file)

    print(
        "\nIMPORTANT:"
        "\n- ACF measures temporal association, not causation."
        "\n- Decay lag is a diagnostic heuristic, not a proven block length."
        "\n- Effective sample size is approximate."
        "\n- Missing distance observations are handled using valid lagged pairs."
        "\n- No significance tests or randomized controls were generated."
    )


if __name__ == "__main__":
    main()