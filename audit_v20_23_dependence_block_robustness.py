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
    / "v20_23"
    / "dependence_block_robustness"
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

REPORT_LAGS = [
    1, 2, 3, 6, 12,
    24, 48, 96, 144,
    288
]

MAX_ACF_LAG = 288

MIN_ACF_PAIRS = 100

CHRONOLOGICAL_SEGMENTS = 4

ROLLING_TREND_WINDOW = 288

CANDIDATE_BLOCK_LENGTHS = [
    6, 12, 24, 48, 96, 144, 288
]

DECAY_CONSECUTIVE_LAGS = 3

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
    """
    Safely calculate a / b.
    """

    if b == 0:
        return np.nan

    return a / b


def safe_std(values):
    values = np.asarray(
        values,
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) < 2:
        return np.nan

    return float(
        np.std(values, ddof=1)
    )


def safe_mean(values):
    values = np.asarray(
        values,
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return np.nan

    return float(
        np.mean(values)
    )


def calculate_linear_residuals(values):
    """
    Remove a fitted linear time trend.

    Missing values remain missing.
    """

    values = np.asarray(
        values,
        dtype=float
    )

    positions = np.arange(
        len(values)
    )

    valid = np.isfinite(values)

    result = np.full(
        len(values),
        np.nan
    )

    if valid.sum() < 3:
        return result

    x = positions[valid].astype(float)
    y = values[valid]

    slope, intercept = np.polyfit(
        x,
        y,
        1
    )

    fitted = (
        intercept
        + slope * x
    )

    result[valid] = (
        y - fitted
    )

    return result


def calculate_rolling_residuals(
    values,
    window=ROLLING_TREND_WINDOW
):
    """
    Remove a rolling median trend.

    Missing values remain missing.
    """

    series = pd.Series(
        np.asarray(
            values,
            dtype=float
        )
    )

    rolling_trend = (
        series
        .rolling(
            window=window,
            min_periods=max(
                12,
                window // 4
            ),
            center=True
        )
        .median()
    )

    residuals = (
        series - rolling_trend
    )

    return residuals.to_numpy(
        dtype=float
    )


def chronological_segment_bounds(
    length,
    segments
):
    bounds = []

    for segment in range(segments):
        start = int(
            segment * length / segments
        )

        end = int(
            (segment + 1) * length / segments
        )

        bounds.append(
            (segment + 1, start, end)
        )

    return bounds


# ============================================================
# LOAD MARKET
# ============================================================

def load_market():
    if not MARKET_FILE.exists():
        raise FileNotFoundError(
            f"Market file not found: {MARKET_FILE}"
        )

    market = pd.read_csv(
        MARKET_FILE
    )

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

    regions = pd.read_csv(
        path
    )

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
    if (
        "time" in market.columns
        and "time" in regions.columns
    ):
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
# RECONSTRUCT OBSERVATIONS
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
# BUILD CANDLE-LEVEL SERIES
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
        .astype(float)
    )

    series["above_observation_count"] = (
        series["index"]
        .map(above_counts)
        .fillna(0)
        .astype(float)
    )

    series["below_observation_count"] = (
        series["index"]
        .map(below_counts)
        .fillna(0)
        .astype(float)
    )

    series["any_observation"] = (
        series["total_observation_count"] > 0
    ).astype(float)

    series["above_presence"] = (
        series["above_observation_count"] > 0
    ).astype(float)

    series["below_presence"] = (
        series["below_observation_count"] > 0
    ).astype(float)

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
# ACF CALCULATION
# ============================================================

def calculate_acf(
    values,
    lag,
    minimum_pairs=MIN_ACF_PAIRS
):
    """
    Pairwise ACF at the specified candle lag.

    For sparse series, this is a pairwise-observed
    diagnostic, not a standard complete-series ACF.
    """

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

    if n_pairs < minimum_pairs:
        return np.nan, n_pairs

    x_centered = x - x.mean()
    y_centered = y - y.mean()

    denominator = np.sqrt(
        np.sum(x_centered ** 2)
        * np.sum(y_centered ** 2)
    )

    if denominator == 0:
        return np.nan, n_pairs

    result = (
        np.sum(x_centered * y_centered)
        / denominator
    )

    return float(result), n_pairs


def calculate_acf_profile(values):
    results = []

    for lag in range(
        1,
        MAX_ACF_LAG + 1
    ):
        acf, pairs = calculate_acf(
            values,
            lag
        )

        results.append({
            "lag_candles": lag,
            "lag_minutes": lag * 5,
            "acf": acf,
            "valid_pairs": pairs,
        })

    return results


# ============================================================
# DETRENDING DIAGNOSTICS
# ============================================================

def analyse_detrending(
    values,
    threshold,
    approach,
    series_name
):
    values = np.asarray(
        values,
        dtype=float
    )

    linear_residuals = (
        calculate_linear_residuals(values)
    )

    rolling_residuals = (
        calculate_rolling_residuals(values)
    )

    definitions = {
        "Raw": values,
        "Linear_Detrended": linear_residuals,
        "Rolling_Median_Detrended": rolling_residuals,
    }

    results = []

    for method, transformed in definitions.items():
        for lag in REPORT_LAGS:
            acf, pairs = calculate_acf(
                transformed,
                lag
            )

            results.append({
                "threshold": threshold,
                "approach": approach,
                "series": series_name,
                "transformation": method,
                "lag_candles": lag,
                "lag_minutes": lag * 5,
                "acf": acf,
                "valid_pairs": pairs,
            })

    return results


# ============================================================
# CHRONOLOGICAL STABILITY
# ============================================================

def analyse_chronological_stability(
    values,
    threshold,
    approach,
    series_name
):
    values = np.asarray(
        values,
        dtype=float
    )

    results = []

    bounds = chronological_segment_bounds(
        len(values),
        CHRONOLOGICAL_SEGMENTS
    )

    for segment_number, start, end in bounds:
        segment_values = values[start:end]

        valid_count = int(
            np.isfinite(segment_values).sum()
        )

        for lag in REPORT_LAGS:
            acf, pairs = calculate_acf(
                segment_values,
                lag
            )

            results.append({
                "threshold": threshold,
                "approach": approach,
                "series": series_name,
                "segment": segment_number,
                "segment_start_position": start,
                "segment_end_position": end - 1,
                "segment_length": end - start,
                "valid_candles": valid_count,
                "lag_candles": lag,
                "lag_minutes": lag * 5,
                "acf": acf,
                "valid_pairs": pairs,
            })

    return results


# ============================================================
# BLOCK-LENGTH DIAGNOSTICS
# ============================================================

def estimate_candidate_block_length(profile):
    """
    Heuristic diagnostic only.

    Returns the first lag followed by three
    consecutive ACF values below 1.96/sqrt(n).

    This is not a validated optimal block-length
    selector.
    """

    valid_pairs = [
        row["valid_pairs"]
        for row in profile
        if row["lag_candles"] == 1
    ]

    if not valid_pairs:
        return np.nan, np.nan

    n = valid_pairs[0]

    if n < MIN_ACF_PAIRS:
        return np.nan, np.nan

    threshold = 1.96 / np.sqrt(n)

    acf_values = {
        row["lag_candles"]: row["acf"]
        for row in profile
    }

    for lag in range(
        1,
        MAX_ACF_LAG - DECAY_CONSECUTIVE_LAGS + 2
    ):
        segment = [
            acf_values.get(
                lag + offset,
                np.nan
            )
            for offset in range(
                DECAY_CONSECUTIVE_LAGS
            )
        ]

        if not all(
            np.isfinite(value)
            for value in segment
        ):
            continue

        if all(
            abs(value) < threshold
            for value in segment
        ):
            return lag, threshold

    return np.nan, threshold


def analyse_block_lengths(
    values,
    threshold,
    approach,
    series_name,
    segment_name
):
    values = np.asarray(
        values,
        dtype=float
    )

    profile = calculate_acf_profile(
        values
    )

    candidate_lag, noise_threshold = (
        estimate_candidate_block_length(
            profile
        )
    )

    results = []

    for block_length in CANDIDATE_BLOCK_LENGTHS:
        acf, pairs = calculate_acf(
            values,
            block_length
        )

        results.append({
            "threshold": threshold,
            "approach": approach,
            "series": series_name,
            "segment": segment_name,
            "candidate_block_length": block_length,
            "candidate_block_minutes": (
                block_length * 5
            ),
            "acf_at_block_length": acf,
            "valid_pairs": pairs,
            "heuristic_decay_lag": candidate_lag,
            "heuristic_decay_minutes": (
                candidate_lag * 5
                if np.isfinite(candidate_lag)
                else np.nan
            ),
            "approx_noise_threshold": noise_threshold,
        })

    return results


# ============================================================
# SPARSE-SERIES MISSINGNESS DIAGNOSTICS
# ============================================================

def analyse_missingness(
    values,
    threshold,
    approach,
    series_name
):
    values = np.asarray(
        values,
        dtype=float
    )

    valid_positions = np.flatnonzero(
        np.isfinite(values)
    )

    missing_positions = np.flatnonzero(
        ~np.isfinite(values)
    )

    n_total = len(values)
    n_valid = len(valid_positions)
    n_missing = len(missing_positions)

    if n_valid > 1:
        gaps = np.diff(valid_positions)

        mean_gap = float(
            np.mean(gaps)
        )

        median_gap = float(
            np.median(gaps)
        )

        maximum_gap = int(
            np.max(gaps)
        )

        consecutive_fraction = float(
            np.mean(gaps == 1)
        )
    else:
        mean_gap = np.nan
        median_gap = np.nan
        maximum_gap = np.nan
        consecutive_fraction = np.nan

    results = []

    compressed_values = values[
        np.isfinite(values)
    ]

    for lag in REPORT_LAGS:
        pairwise_acf, pairwise_pairs = (
            calculate_acf(
                values,
                lag
            )
        )

        compressed_acf, compressed_pairs = (
            calculate_acf(
                compressed_values,
                lag
            )
        )

        results.append({
            "threshold": threshold,
            "approach": approach,
            "series": series_name,
            "lag_candles": lag,
            "lag_minutes": lag * 5,
            "pairwise_calendar_acf": pairwise_acf,
            "pairwise_valid_pairs": pairwise_pairs,
            "compressed_observation_order_acf": compressed_acf,
            "compressed_valid_pairs": compressed_pairs,
            "valid_candles": n_valid,
            "missing_candles": n_missing,
            "total_candles": n_total,
            "coverage_fraction": safe_ratio(
                n_valid,
                n_total
            ),
            "mean_gap_candles": mean_gap,
            "median_gap_candles": median_gap,
            "maximum_gap_candles": maximum_gap,
            "consecutive_observation_fraction": (
                consecutive_fraction
            ),
        })

    return results


# ============================================================
# SERIES SUMMARY
# ============================================================

def summarize_series(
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
        values
    )

    valid_values = values[
        np.isfinite(values)
    ]

    valid_count = len(valid_values)

    complete_series = (
        valid_count == len(values)
    )

    acf_lookup = {
        row["lag_candles"]: row["acf"]
        for row in profile
    }

    candidate_lag, noise_threshold = (
        estimate_candidate_block_length(
            profile
        )
    )

    return {
        "threshold": threshold,
        "approach": approach,
        "series": series_name,
        "total_candles": len(values),
        "valid_candles": valid_count,
        "missing_candles": (
            len(values) - valid_count
        ),
        "coverage_fraction": safe_ratio(
            valid_count,
            len(values)
        ),
        "complete_series": complete_series,
        "mean": safe_mean(valid_values),
        "std": safe_std(valid_values),
        "acf_lag_1": acf_lookup.get(1),
        "acf_lag_6": acf_lookup.get(6),
        "acf_lag_12": acf_lookup.get(12),
        "acf_lag_24": acf_lookup.get(24),
        "acf_lag_48": acf_lookup.get(48),
        "acf_lag_96": acf_lookup.get(96),
        "acf_lag_288": acf_lookup.get(288),
        "heuristic_decay_lag": candidate_lag,
        "heuristic_decay_minutes": (
            candidate_lag * 5
            if np.isfinite(candidate_lag)
            else np.nan
        ),
        "approx_noise_threshold": noise_threshold,
        "effective_sample_size": np.nan,
        "effective_sample_size_note": (
            "Not estimated in V20.23"
        ),
    }


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 78)
    print(
        "ATLAS V20.23 - DEPENDENCE AND BLOCK-LENGTH ROBUSTNESS AUDIT"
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

    all_detrending = []
    all_chronological = []
    all_block_lengths = []
    all_missingness = []
    all_summaries = []

    series_definitions = [
        (
            "All",
            [
                "total_observation_count",
                "any_observation",
                "mean_normalized_distance",
                "mean_width_atr",
            ]
        ),
        (
            "From Above",
            [
                "above_observation_count",
                "above_presence",
                "above_mean_normalized_distance",
                "above_mean_width_atr",
            ]
        ),
        (
            "From Below",
            [
                "below_observation_count",
                "below_presence",
                "below_mean_normalized_distance",
                "below_mean_width_atr",
            ]
        ),
    ]

    complete_series_names = {
        "total_observation_count",
        "any_observation",
        "above_observation_count",
        "above_presence",
        "below_observation_count",
        "below_presence",
    }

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

        for approach, columns in series_definitions:

            for column in columns:

                values = candle_series[
                    column
                ].to_numpy(dtype=float)

                print(
                    f"Analysing {approach}: {column}"
                )

                # --------------------------------------------
                # SERIES SUMMARY
                # --------------------------------------------

                summary = summarize_series(
                    values,
                    threshold,
                    approach,
                    column
                )

                all_summaries.append(
                    summary
                )

                # --------------------------------------------
                # DETRENDING
                # --------------------------------------------

                detrending_results = (
                    analyse_detrending(
                        values,
                        threshold,
                        approach,
                        column
                    )
                )

                all_detrending.extend(
                    detrending_results
                )

                # --------------------------------------------
                # CHRONOLOGICAL STABILITY
                # --------------------------------------------

                chronological_results = (
                    analyse_chronological_stability(
                        values,
                        threshold,
                        approach,
                        column
                    )
                )

                all_chronological.extend(
                    chronological_results
                )

                # --------------------------------------------
                # BLOCK-LENGTH DIAGNOSTICS
                # --------------------------------------------

                block_results = (
                    analyse_block_lengths(
                        values,
                        threshold,
                        approach,
                        column,
                        "Full"
                    )
                )

                all_block_lengths.extend(
                    block_results
                )

                bounds = chronological_segment_bounds(
                    len(values),
                    CHRONOLOGICAL_SEGMENTS
                )

                for segment_number, start, end in bounds:

                    segment_values = values[
                        start:end
                    ]

                    segment_results = (
                        analyse_block_lengths(
                            segment_values,
                            threshold,
                            approach,
                            column,
                            f"Segment_{segment_number}"
                        )
                    )

                    all_block_lengths.extend(
                        segment_results
                    )

                # --------------------------------------------
                # MISSINGNESS
                # --------------------------------------------

                if column not in complete_series_names:

                    missingness_results = (
                        analyse_missingness(
                            values,
                            threshold,
                            approach,
                            column
                        )
                    )

                    all_missingness.extend(
                        missingness_results
                    )

    # ========================================================
    # SAVE OUTPUTS
    # ========================================================

    detrending_df = pd.DataFrame(
        all_detrending
    )

    chronological_df = pd.DataFrame(
        all_chronological
    )

    block_df = pd.DataFrame(
        all_block_lengths
    )

    missingness_df = pd.DataFrame(
        all_missingness
    )

    summary_df = pd.DataFrame(
        all_summaries
    )

    output_files = {
        "detrending": (
            OUTPUT_DIR
            / "v20_23_detrending_diagnostics.csv"
        ),
        "chronological": (
            OUTPUT_DIR
            / "v20_23_chronological_stability.csv"
        ),
        "block_lengths": (
            OUTPUT_DIR
            / "v20_23_block_length_diagnostics.csv"
        ),
        "missingness": (
            OUTPUT_DIR
            / "v20_23_missingness_diagnostics.csv"
        ),
        "summary": (
            OUTPUT_DIR
            / "v20_23_dependence_summary.csv"
        ),
    }

    detrending_df.to_csv(
        output_files["detrending"],
        index=False
    )

    chronological_df.to_csv(
        output_files["chronological"],
        index=False
    )

    block_df.to_csv(
        output_files["block_lengths"],
        index=False
    )

    missingness_df.to_csv(
        output_files["missingness"],
        index=False
    )

    summary_df.to_csv(
        output_files["summary"],
        index=False
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 78)
    print("V20.23 COMPLETED")
    print("=" * 78)

    display_columns = [
        "threshold",
        "approach",
        "series",
        "valid_candles",
        "coverage_fraction",
        "acf_lag_1",
        "acf_lag_6",
        "acf_lag_12",
        "acf_lag_24",
        "heuristic_decay_lag",
    ]

    print("\nDEPENDENCE SUMMARY")

    print(
        summary_df[display_columns].to_string(
            index=False
        )
    )

    print("\nOUTPUT FILES")

    for path in output_files.values():
        print(path)

    print("\nMETHODOLOGICAL NOTES")

    print(
        "- Linear detrending removes a fitted linear time trend."
    )

    print(
        "- Rolling-median detrending removes a local trend."
    )

    print(
        "- Detrending does not guarantee stationarity."
    )

    print(
        "- Chronological segments are descriptive stability checks."
    )

    print(
        "- Candidate block lengths are diagnostics, not validated optimal choices."
    )

    print(
        "- Sparse-series pairwise ACF depends on observation availability."
    )

    print(
        "- Compressed observation-order ACF ignores candle gaps."
    )

    print(
        "- No sparse-series effective sample sizes are estimated."
    )

    print(
        "- No significance tests or randomized controls are generated."
    )

    print(
        "- No conclusions about profitability or predictive edge are generated."
    )


if __name__ == "__main__":
    main()