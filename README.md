# ATLAS
### Adaptive Trading Analysis and Learning System

ATLAS is a quantitative trading research project focused on studying market structure, support and resistance regions, price interactions, and statistical validation using historical XAUUSD (Gold) market data.

The project is being developed in Python, with MetaTrader 5 as its market-data platform.

Its primary objective is to investigate whether market structures and price interactions contain measurable information that can eventually support a systematic trading model.

**ATLAS is currently a research and validation project. Its findings do not establish profitability or guarantee future trading performance.**

---

## 1. Project Objectives

The main objectives are:

- Collect and analyze historical XAUUSD market data.
- Engineer candlestick, volatility, and market-structure features.
- Identify support and resistance zones as price regions rather than isolated price levels.
- Consolidate nearby zones into broader regions.
- Study how price interacts with these regions.
- Evaluate entry and reversal behavior over multiple future horizons.
- Test observed behavior against randomized controls.
- Investigate temporal dependence, zone persistence, and statistical robustness.
- Build a reliable research foundation before developing machine-learning models.

---

## 2. Technology Stack

- Python 3.12
- MetaTrader 5
- NumPy
- Pandas
- SciPy
- Scikit-learn
- XGBoost
- Matplotlib
- mplfinance

The currently documented core script dependencies are listed in `requirements.txt`.

---

## 3. Project Structure

```text
ATLAS/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── analyze_*.py
├── audit_*.py
├── build_*.py
├── validate_*.py
├── candle_features.py
├── collect_data.py
├── prepare_v19.py
│
└── data/
    ├── raw/
    └── processed/
        └── v19/
            ├── v20_11/
            ├── v20_12/
            ├── v20_13/
            ├── v20_14/
            ├── v20_15/
            ├── v20_16/
            ├── v20_17/
            ├── v20_18/
            ├── v20_19/
            ├── v20_20/
            ├── v20_21/
            ├── v20_22/
            ├── v20_23/
            └── v20_24_zone_identity_dependence/
```

---

## 4. Research Development

### Earlier Research: Feature Engineering and Market Structure

The earlier development stages focused on:

- Candlestick features and classifications.
- ATR and volatility measurements.
- Moving averages and momentum indicators.
- Swing highs and swing lows.
- Bullish, bearish, and mixed market structure.
- Support and resistance zone construction.
- Zone breakouts, false breakouts, and retests.

### V19: Validation Framework

V19 introduced a structured historical validation framework.

| Dataset | Observations |
|---|---:|
| Development | 94,932 |
| Validation | 40,686 |
| Total | 135,618 |

The framework introduced chronological separation, frozen volatility thresholds, region construction, randomized controls, and statistical evaluation.

### V20: Region Interaction and Robustness Research

V20 expanded the investigation into:

- Region-construction sensitivity.
- Entry and reversal behavior.
- Joint entry and reversal outcomes.
- Entry timing and delay distributions.
- Interval-based randomization inference.
- Chronological influence and regime analysis.
- Randomization p-value robustness.
- Temporal dependence.
- Zone identity and persistence.

The V20.11 research compares three region-consolidation thresholds: 0.15, 0.25, and 0.35 ATR.

Subsequent analyses investigate the assumptions and limitations of this methodology.

---

## 5. Statistical Methodology

ATLAS uses historical observations and randomized controls to investigate whether observed price interactions differ from a specified conditional null model.

The research includes:

- Chronological development and validation separation.
- Frozen development-period volatility thresholds.
- Multiple region-construction thresholds.
- Randomized comparison distributions.
- Multiple-comparison correction using the Holm procedure.
- Bootstrap-based uncertainty analysis.
- Leave-one-block-out sensitivity analysis.
- Chronological regime analysis.
- Temporal-dependence diagnostics.
- Zone-identity persistence analysis.

### Methodological Limitations

The randomized controls preserve selected characteristics of observations but do not necessarily preserve every dependency in the original market process.

Repeated observations involving persistent underlying zones and temporal dependence require careful treatment.

Statistical significance under a particular randomization procedure does not independently establish causality, predictive usefulness, or trading profitability.

Results across overlapping thresholds and analyses derived from the same observations should not be interpreted as independent replications.

---

## 6. Installation

ATLAS is currently developed on Windows using Python 3.12 and MetaTrader 5.

### Clone the Repository

```bash
git clone https://github.com/smhandrabi/ATLAS.git
cd ATLAS
```

### Create a Virtual Environment

```bash
py -3.12 -m venv atlas_env
```

### Activate the Environment

For Windows Command Prompt:

```cmd
atlas_env\Scripts\activate
```

For Windows Git Bash:

```bash
source atlas_env/Scripts/activate
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

---

## 7. Running the Research Scripts

Activate the virtual environment before running Python scripts.

For example:

```bash
python analyze_v20_24_zone_identity_dependence.py
```

Run scripts from the project root directory.

Some research scripts depend on datasets and outputs generated by earlier stages. Ensure the required input files are available before execution.

---

## 8. Data Management

Historical market data and intermediate research outputs are maintained separately from the GitHub source repository.

The following are excluded from Git tracking:

- Raw market datasets.
- Large randomized-control datasets.
- Intermediate CSV and Parquet files.
- Python virtual environments.
- Temporary files and caches.
- Local configuration and secrets.

The `.gitignore` file defines these exclusions.

The existing repository includes a selected V20.24 research dataset.

---

## 9. Research Status and Future Development

ATLAS is currently in its historical validation and methodological robustness research phase.

Future development priorities include:

- Further examination of temporal dependence.
- More rigorous treatment of persistent zone identities.
- Validation of region-construction methodology.
- Evaluation of alternative statistical approaches.
- Development of predictive features.
- Machine learning experiments after the research methodology is sufficiently validated.
- Out-of-sample evaluation and eventual paper-trading assessment.

No claim of trading profitability or predictive performance is made at this stage.

---

## 10. Disclaimer

ATLAS is an independent research and educational project.

Its historical analyses are experimental and do not constitute financial advice, investment recommendations, or guarantees of future market performance.

Historical relationships may not persist in future market conditions.

All trading decisions involve financial risk.

ATLAS is not currently presented as a production-ready automated trading system.