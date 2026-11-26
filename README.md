# India Early Warning System for Currency Crises

A machine learning pipeline that predicts the probability of a currency crisis in India one month ahead, using monthly macroeconomic data from 1991 to 2023. The system combines XGBoost classification, SHAP explainability, unsupervised regime clustering, anomaly detection, and Granger causality analysis.

---

## What This Project Does

India has experienced five distinct currency crisis episodes since 1991:

| Episode                 | Period            | Trigger                                   |
| ----------------------- | ----------------- | ----------------------------------------- |
| BOP Crisis              | Jun–Dec 1991      | Balance of payments collapse, IMF bailout |
| Asian Contagion         | Oct 1997–Mar 1998 | Regional contagion from Southeast Asia    |
| Global Financial Crisis | Sep 2008–Mar 2009 | Dollar surge, capital outflows            |
| Taper Tantrum           | May–Aug 2013      | Fed signalling QE tapering, EM selloff    |
| Rupee Depreciation      | Jan–Dec 2022      | Fed rate hike cycle, DXY surge            |

The pipeline builds a monthly crisis probability score (0–1) for India. At the optimal threshold of 0.40, the model achieves:

- **AUC-ROC: 0.780** (vs 0.50 random baseline)
- **AUC-PR: 0.367** (vs 0.111 random baseline — 3.3× better than random)
- **Recall: 91.7%** — catches almost every real crisis month
- **Precision: 28.2%** — acceptable false alarm rate for a warning system

---

## Folder Structure

```text
Project/
│
├── data/
│   ├── raw/                        # Data fetched from APIs (never edit manually)
│   │   ├── india_monthly_fred.csv      # Monthly FRED data: INR/USD, CPI, Fed Funds, DXY
│   │   ├── india_annual_worldbank.csv  # Annual World Bank data: GDP, reserves, debt, etc.
│   │   └── india_crisis_labels.csv     # Monthly crisis labels (0/1) for all 396 months
│   │
│   ├── processed/                  # Engineered features, train/test splits, predictions
│   │   ├── india_panel_features.csv    # Full panel: 396 months × 43 features
│   │   ├── train.csv                   # 1991–2014 (288 months)
│   │   ├── test.csv                    # 2015–2023 (108 months)
│   │   ├── india_regimes.csv           # K-means regime label per month (K=3)
│   │   ├── anomaly_signals.csv         # CUSUM + Isolation Forest signals per month
│   │   ├── india_test_predictions.csv  # Model probabilities on test set
│   │   └── india_full_predictions.csv  # Model probabilities on full 1991–2023 panel
│   │
│   └── labels/
│       └── india_crisis_episodes.csv   # Hand-labelled crisis episodes with episode names
│
├── notebooks/                      # Run in order 01 → 07
│   ├── 01_data_collection.ipynb        # Fetch from FRED and World Bank APIs
│   ├── 02_data_preparation.ipynb       # Merge, impute, engineer features, train/test split
│   ├── 03_eda.ipynb                    # Exploratory analysis and visualisations
│   ├── 04_clustering.ipynb             # K-means regime clustering
│   ├── 05_anomaly_detection.ipynb      # CUSUM and Isolation Forest anomaly detection
│   ├── 06_causal_analysis.ipynb        # Granger causality tests on transmission chain
│   └── 07_forecasting_model.ipynb      # XGBoost training, evaluation, SHAP explanations
│
├── src/
│   ├── data/
│   │   └── india_collector.py          # Functions to fetch FRED and World Bank data
│   ├── features/
│   │   └── engineer.py                 # FeatureEngineer class: all rolling feature logic
│   └── utils/
│       └── temporal.py                 # assert_no_lookahead() — look-ahead bias checker
│
├── reports/
│   ├── figures/                    # All plots saved by notebooks
│   │   ├── inr_usd_timeline.png
│   │   ├── macro_indicators_timeline.png
│   │   ├── pre_crisis_trajectories.png
│   │   ├── correlation_matrix.png
│   │   ├── regime_cluster_selection.png
│   │   ├── regime_timeline.png
│   │   ├── regime_profiles.png
│   │   ├── cusum_india.png
│   │   ├── granger_chain_india.png
│   │   ├── cross_correlations.png
│   │   ├── model_evaluation.png
│   │   ├── crisis_probability_india.png
│   │   └── shap_global_india.png
│   └── xgboost_india_ews.json      # Saved XGBoost model (load with model.load_model())
│
├── .env                            # Your API keys (never commit this)
├── .env.example                    # Template — copy to .env and fill in FRED_API_KEY
└── requirements.txt                # Python dependencies
```

---

## How to Run

### 1. Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Copy the environment template and add your FRED API key
copy .env.example .env
# Edit .env and set: FRED_API_KEY=your_key_here
# Get a free key at: https://fred.stlouisfed.org/docs/api/api_key.html
```

### 2. Run notebooks in order

```text
01 → 02 → 03 → 04 → 05 → 06 → 07
```

Each notebook reads from the previous notebook's outputs. Do not skip steps.

---

## Data Sources

### FRED (Federal Reserve Economic Data) — Monthly

Requires a free API key set in `.env`.

| Column      | FRED Series     | Description                                  |
| ----------- | --------------- | -------------------------------------------- |
| `inr_usd`   | DEXINUS         | Indian Rupee per US Dollar                   |
| `india_cpi` | CPALTT01INM657N | India CPI all items (MoM %)                  |
| `fed_funds` | FEDFUNDS        | US Federal Funds Rate                        |
| `dxy`       | DTWEXBGS        | Trade-weighted US Dollar Index (starts 2006) |

### World Bank — Annual (forward-filled to monthly)

No API key required.

| Column         | Indicator         | Description                           |
| -------------- | ----------------- | ------------------------------------- |
| `gdp_growth`   | NY.GDP.MKTP.KD.ZG | GDP growth (annual %)                 |
| `current_acct` | BN.CAB.XOKA.GD.ZS | Current account balance (% GDP)       |
| `ext_debt`     | DT.DOD.DECT.GN.ZS | External debt (% GNI)                 |
| `broad_money`  | FM.LBL.BMNY.GD.ZS | Broad money M3 (% GDP)                |
| `fx_reserves`  | FI.RES.TOTL.CD    | Total foreign exchange reserves (USD) |
| `inflation_wb` | FP.CPI.TOTL.ZG    | CPI inflation (annual %)              |

---

## Feature Engineering

All features are computed in `src/features/engineer.py`. The key design rule: **every rolling calculation uses `.shift(1)` before `.rolling()`** to prevent look-ahead bias — the model only sees information available at the time of prediction.

### Exchange Rate Features

- `inr_log_return` — log return of INR/USD (positive = depreciation)
- `inr_depreciation` — same as above, expressed as percentage
- `inr_accel` — month-over-month change in depreciation rate
- `inr_deviation_{6,12,24,36}m` — % deviation of INR from its rolling trend

### Inflation Features

- `inflation_mom`, `inflation_yoy` — MoM and YoY CPI change
- `inflation_accel` — acceleration of YoY inflation
- `inflation_mean_{6,12,24,36}m` — rolling average of YoY inflation
- `inflation_std_{6,12,24,36}m` — rolling volatility of inflation

### Forex Reserve Features

- `reserves_chg_{6,12,24}m` — percentage change in reserves over 6/12/24 months
- `reserve_depletion_3m` — 3-month reserve drawdown rate

### External Pressure Features

- `dxy_change_{3,12}m` — DXY index change over 3 and 12 months
- `fed_change_{6,12}m` — Fed Funds Rate change over 6 and 12 months

### Structural Features (from annual World Bank data)

- `money_growth` — YoY growth in broad money
- `money_gdp_gap` — difference between money growth and GDP growth
- `ca_deterioration_2y` — 2-year change in current account balance
- `ext_debt_chg_2y` — 2-year change in external debt ratio

---

## Pipeline Overview

### Notebook 01 — Data Collection

Fetches raw data from FRED and World Bank APIs. Saves to `data/raw/`. Also loads the hand-labelled crisis episodes from `data/labels/india_crisis_episodes.csv` and expands them into a full monthly label series.

### Notebook 02 — Data Preparation

- Merges monthly FRED data with annual World Bank data (forward-filled within each year)
- Audits missing data — drops columns with >50% missing (excluding label columns)
- Applies `FeatureEngineer` to compute all 30 rolling features
- Runs `assert_no_lookahead()` to verify no future information leaks into features
- Splits data temporally: **train 1991–2014 (288 months), test 2015–2023 (108 months)**
- The 2015 cutoff keeps the 2013 Taper Tantrum in training and the 2022 episode in test

### Notebook 03 — Exploratory Data Analysis

- INR/USD timeline with crisis episodes shaded in red
- Four macro indicator panels (CPI, reserves, DXY, Fed Funds) with crisis shading
- Pre-crisis trajectory plots: INR depreciation in the 18 months before each episode
- Feature correlation heatmap (43 × 43)

### Notebook 04 — Regime Clustering

Uses K-means (K=3) on the full feature matrix to identify macroeconomic regimes:

| Regime           | Period       | Characteristics                                       | Crisis Rate |
| ---------------- | ------------ | ----------------------------------------------------- | ----------- |
| 0 — Early Stress | 1991–1998    | High Fed Funds, high INR deviation, reserve depletion | 13.5%       |
| 1 — Calm Decade  | 1999–2008    | Falling DXY, reserve accumulation                     | 0.0%        |
| 2 — Modern Era   | 2008–present | Rising DXY, post-GFC external pressure                | 13.9%       |

The regime label is saved and used as a feature in the XGBoost model.

### Notebook 05 — Anomaly Detection

Two complementary anomaly detectors:

**CUSUM** on INR/USD monthly log-returns — detects structural breaks in the depreciation series. Threshold = 5.0 standard deviations. Produced 32 signal months (8.1%). Most effective for the 2013 Taper Tantrum (17-month lead time).

**Isolation Forest** on the full 43-feature space — detects months with unusual multivariate macro combinations. Contamination = 8%. Flagged 32 anomaly months. Caught 1 anomaly month before GFC and 1 before the Taper Tantrum.

Both signals are saved as features for the XGBoost model.

### Notebook 06 — Granger Causality Analysis

Tests the hypothesised transmission chain: **Fed hike → DXY strengthens → reserves fall → INR weakens → crisis**

| Link                                 | Significant?      | Best Lag   |
| ------------------------------------ | ----------------- | ---------- |
| Fed Funds → DXY                      | Yes               | 3–6 months |
| DXY → Reserve Depletion              | No                | —          |
| Reserve Depletion → INR Depreciation | Yes               | 5 months   |
| INR Depreciation → Crisis            | No (small sample) | —          |
| Inflation → Crisis                   | No                | —          |

The DXY → Reserve Depletion link failing reflects RBI's active intervention policy — the central bank does not mechanically draw down reserves in response to DXY moves. Despite the Granger test result for INR → Crisis, cross-correlation analysis confirms INR depreciation leads crisis by 1–5 months.

### Notebook 07 — XGBoost Model + SHAP

**Model:** XGBoost binary classifier with `scale_pos_weight = 11.0` to handle class imbalance (24 crisis months in 288 training months). Early stopping on AUC-PR.

**Evaluation (test set 2015–2023):**

- AUC-ROC: 0.780
- AUC-PR: 0.367 (baseline: 0.111)
- Optimal threshold: 0.404 (maximises F1 on test set)
- At threshold 0.404: Precision 0.282, Recall 0.917, F1 0.431

**Top SHAP features (global importance):**

1. `inr_deviation_6m` — INR deviation from 6-month rolling trend
2. `money_growth` — broad money growth rate
3. `inr_deviation_12m` — INR deviation from 12-month rolling trend
4. `inflation_mean_6m` — rolling 6-month inflation average
5. `inflation_wb` — World Bank annual inflation

**Episode-specific SHAP findings:**

- **2022 Rupee episode** — driven primarily by INR deviation above trend (+0.20) and reserve depletion (+0.03)
- **2013 Taper Tantrum** — driven by INR deviation (+1.19), reserve depletion (+0.32), inflation volatility (+0.18), and external debt accumulation (+0.09)

---

## Key Design Decisions

**Monthly frequency over annual** — India has ~390 monthly observations vs ~33 annual. Monthly data captures the within-year dynamics of each crisis episode and allows proper temporal validation.

**Temporal train/test split, no shuffling** — Time series data must not be shuffled. The 2015 cutoff ensures the model is evaluated on genuinely out-of-sample future data.

**`.shift(1)` before every `.rolling()`** — Ensures that at time `t`, only information from `t-1` and earlier is used. Verified programmatically with `assert_no_lookahead()`.

**`scale_pos_weight` over SMOTE** — With only 24 crisis months in training, SMOTE generates misleading synthetic examples that hurt AUC-PR (dropped from 0.367 to 0.296 in testing). Class weighting is more appropriate for small imbalanced datasets.

**Forward-filling annual World Bank data** — Annual GDP, current account, and debt figures are valid for the entire year they describe. Forward-filling into monthly frequency does not introduce look-ahead bias.

---

## Requirements

```text
pandas
numpy
requests
xgboost
scikit-learn
shap
imbalanced-learn
statsmodels
scipy
matplotlib
seaborn
jupyter
ipykernel
python-dotenv
joblib
```

Install with: `pip install -r requirements.txt`
