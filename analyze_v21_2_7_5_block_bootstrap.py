from pathlib import Path

import json
import numpy as np
import pandas as pd


# ============================================================
# ATLAS V21.2.7.5
# BLOCK BOOTSTRAP VALIDATION
# ============================================================

ROOT = Path("data/processed/v21/v21_2")

INPUT_DIR = (
    ROOT
    / "matched_controls_v21_2_6_1"
    / "audits"
)

OUTPUT_DIR = (
    ROOT
    / "v21_2_7_temporal_stability"
    / "block_bootstrap"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

THRESHOLDS = [25, 35]

HORIZONS = [3, 6]

MAX_SEPARATIONS = [12, 24]

BOOTSTRAP_REPETITIONS = 10000

RANDOM_SEED = 2175001

EVENT_TYPE = "APPROACH_050"
EVENT_SIDE = "FROM_BELOW"
SPECIFICATION = "TOTAL_ASSOCIATION"

REQUIRED_COLUMNS = [
    "threshold",
    "event_type",
    "event_side",
    "specification",
    "horizon_candles",
    "treatment_index",
    "control_index",
    "time_block",
    "difference_forward_return_atr",
]


# ============================================================
# LOAD MATCHED PAIRS
# ============================================================

def load_pairs(threshold):

    path = (
        INPUT_DIR
        / f"v21_2_6_1_matched_pairs_{threshold:03d}.csv"
    )

    if not path.exists():

        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns: {missing}"
        )

    df = df.loc[
        (df["threshold"] == threshold)
        & (df["event_type"] == EVENT_TYPE)
        & (df["event_side"] == EVENT_SIDE)
        & (df["specification"] == SPECIFICATION)
        & (df["horizon_candles"].isin(HORIZONS))
    ].copy()

    numeric_columns = [
        "horizon_candles",
        "treatment_index",
        "control_index",
        "time_block",
        "difference_forward_return_atr",
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=numeric_columns
    ).copy()

    df["absolute_separation"] = (
        df["treatment_index"]
        - df["control_index"]
    ).abs()

    return df


# ============================================================
# BOOTSTRAP
# ============================================================

def block_bootstrap(values_by_block, repetitions, rng):

    blocks = list(values_by_block.keys())

    number_of_blocks = len(blocks)

    if number_of_blocks < 2:

        raise ValueError(
            "Insufficient time blocks for bootstrap."
        )

    observed_values = np.concatenate(
        list(values_by_block.values())
    )

    observed_mean = float(
        observed_values.mean()
    )

    bootstrap_means = np.empty(
        repetitions,
        dtype=float
    )

    for iteration in range(repetitions):

        sampled_blocks = rng.choice(
            blocks,
            size=number_of_blocks,
            replace=True
        )

        sampled_values = []

        for block in sampled_blocks:

            sampled_values.append(
                values_by_block[block]
            )

        combined = np.concatenate(
            sampled_values
        )

        bootstrap_means[iteration] = (
            combined.mean()
        )

    lower = float(
        np.quantile(
            bootstrap_means,
            0.025
        )
    )

    upper = float(
        np.quantile(
            bootstrap_means,
            0.975
        )
    )

    probability_nonnegative = float(
        np.mean(bootstrap_means >= 0)
    )

    probability_nonpositive = float(
        np.mean(bootstrap_means <= 0)
    )

    return {
        "observed_mean": observed_mean,
        "bootstrap_ci_lower": lower,
        "bootstrap_ci_upper": upper,
        "bootstrap_probability_mean_nonnegative": (
            probability_nonnegative
        ),
        "bootstrap_probability_mean_nonpositive": (
            probability_nonpositive
        ),
        "bootstrap_mean": float(
            bootstrap_means.mean()
        ),
        "bootstrap_std": float(
            bootstrap_means.std(ddof=1)
        ),
        "bootstrap_repetitions": repetitions,
    }


# ============================================================
# ANALYZE ONE CONDITION
# ============================================================

def analyze_condition(
    df,
    threshold,
    horizon,
    maximum_separation,
    rng
):

    selected = df.loc[
        (df["horizon_candles"] == horizon)
        & (
            df["absolute_separation"]
            <= maximum_separation
        )
    ].copy()

    if selected.empty:

        return None

    # Each matched pair belongs to the time block
    # recorded in the original matching output.

    values_by_block = {}

    for block, group in selected.groupby(
        "time_block"
    ):

        values_by_block[int(block)] = (
            group[
                "difference_forward_return_atr"
            ].to_numpy(dtype=float)
        )

    values = selected[
        "difference_forward_return_atr"
    ].to_numpy(dtype=float)

    bootstrap = block_bootstrap(
        values_by_block,
        BOOTSTRAP_REPETITIONS,
        rng
    )

    result = {
        "threshold": threshold,
        "horizon_candles": horizon,
        "maximum_separation_candles": (
            maximum_separation
        ),
        "maximum_separation_minutes": (
            maximum_separation * 5
        ),
        "matched_pairs": len(selected),
        "unique_time_blocks": len(values_by_block),
        "negative_blocks": sum(
            np.mean(block_values) < 0
            for block_values in values_by_block.values()
        ),
        "positive_blocks": sum(
            np.mean(block_values) > 0
            for block_values in values_by_block.values()
        ),
        "mean_difference_atr": float(
            values.mean()
        ),
        "median_difference_atr": float(
            np.median(values)
        ),
        "negative_pair_fraction": float(
            np.mean(values < 0)
        ),
        "positive_pair_fraction": float(
            np.mean(values > 0)
        ),
    }

    result.update(bootstrap)

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print("ATLAS V21.2.7.5")
    print("BLOCK BOOTSTRAP VALIDATION")
    print("=" * 100)

    print(
        f"\nBootstrap repetitions: "
        f"{BOOTSTRAP_REPETITIONS:,}"
    )

    print(
        f"Random seed: {RANDOM_SEED}"
    )

    print(
        f"Maximum separations: {MAX_SEPARATIONS}"
    )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    all_results = []

    for threshold in THRESHOLDS:

        print("\n" + "=" * 100)

        print(
            f"THRESHOLD: {threshold / 100:.2f} ATR"
        )

        print("=" * 100)

        df = load_pairs(threshold)

        print(
            f"Selected matched-pair rows: {len(df):,}"
        )

        for horizon in HORIZONS:

            for maximum in MAX_SEPARATIONS:

                result = analyze_condition(
                    df=df,
                    threshold=threshold,
                    horizon=horizon,
                    maximum_separation=maximum,
                    rng=rng
                )

                if result is None:

                    continue

                all_results.append(result)

                print("\n" + "-" * 80)

                print(
                    f"Horizon: {horizon} candles"
                )

                print(
                    f"Maximum separation: {maximum} candles"
                )

                print(
                    f"Pairs: {result['matched_pairs']}"
                )

                print(
                    f"Time blocks: "
                    f"{result['unique_time_blocks']}"
                )

                print(
                    f"Negative blocks: "
                    f"{result['negative_blocks']}"
                )

                print(
                    f"Mean difference: "
                    f"{result['mean_difference_atr']:.6f} ATR"
                )

                print(
                    "95% bootstrap CI: "
                    f"[{result['bootstrap_ci_lower']:.6f}, "
                    f"{result['bootstrap_ci_upper']:.6f}]"
                )

                print(
                    "Bootstrap probability mean >= 0: "
                    f"{result['bootstrap_probability_mean_nonnegative']:.4f}"
                )

    results = pd.DataFrame(
        all_results
    )

    output_path = (
        OUTPUT_DIR
        / "v21_2_7_5_block_bootstrap_summary.csv"
    )

    results.to_csv(
        output_path,
        index=False
    )

    manifest = {
        "analysis": "ATLAS V21.2.7.5",
        "description": (
            "Time-block bootstrap of existing matched-pair "
            "differences under tighter temporal restrictions."
        ),
        "event_type": EVENT_TYPE,
        "event_side": EVENT_SIDE,
        "specification": SPECIFICATION,
        "thresholds": THRESHOLDS,
        "horizons": HORIZONS,
        "maximum_separations": MAX_SEPARATIONS,
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
        "random_seed": RANDOM_SEED,
        "bootstrap_unit": "time_block",
        "confidence_interval": "percentile 95%",
        "interpretation_warning": (
            "Bootstrap resamples complete time blocks. "
            "It does not eliminate residual confounding, "
            "dependence between adjacent blocks, or limitations "
            "in the original matching design. Results across "
            "nested separation limits are not independent."
        ),
        "output": str(output_path),
    }

    manifest_path = (
        OUTPUT_DIR
        / "v21_2_7_5_manifest.json"
    )

    with open(
        manifest_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4
        )

    print("\n" + "=" * 100)
    print("V21.2.7.5 COMPLETE")
    print("=" * 100)

    print(
        f"\nResults saved: {output_path}"
    )

    print(
        f"Manifest saved: {manifest_path}"
    )

    if not results.empty:

        columns = [
            "threshold",
            "horizon_candles",
            "maximum_separation_candles",
            "matched_pairs",
            "unique_time_blocks",
            "mean_difference_atr",
            "bootstrap_ci_lower",
            "bootstrap_ci_upper",
            "bootstrap_probability_mean_nonnegative",
        ]

        print("\nFINAL SUMMARY")

        print(
            results[columns].to_string(
                index=False
            )
        )


if __name__ == "__main__":

    main()