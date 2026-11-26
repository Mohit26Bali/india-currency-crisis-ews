# India Early Warning System for Currency Crises

A machine-learning pipeline that estimates, for each month since 1991, the probability that India is in a currency-crisis month, using monthly macroeconomic data. It combines an XGBoost classifier, SHAP explainability, unsupervised regime clustering, anomaly detection and Granger causality analysis, with a Plotly Dash dashboard.

**Status: a research prototype with modest predictive skill.** Read the results below before relying on any score. They are honest numbers: the model's settings are chosen without looking at the test years, and the test result is reported with its uncertainty and next to a no-model baseline.

---

## Results

<!-- METRICS:START -->
_Generated from `reports/metrics.json` on 2026-11-26 by `python -m src.models.build`. Do not edit by hand._

**Test period 2015-01 to 2023-12** (108 months, 12 of them crisis months: one episode, 2022). The number of trees and the alert threshold were chosen on training-period validation episodes only; the test years were scored once.

| | AUC-ROC (95% range) | AUC-PR (random = 0.11) | Precision | Recall | Months flagged |
|---|---|---|---|---|---|
| **Forecast**: month t from data known by end of t-1 | **0.64** (0.44 to 0.81) | 0.16 (0.03 to 0.46) | 15% | 83% | 66 of 108 |
| Nowcast: may also read month t's own rupee move | 0.71 (0.46 to 0.87) | 0.21 (0.03 to 0.55) | 18% | 83% | 55 of 108 |
| Baseline, no model: "crisis if last month was" | 0.95 | 0.85 | 92% | 92% | 12 of 108 |

The forecast is **modest**: its AUC-ROC range (0.44 to 0.81) includes 0.5, and it flags 66 of 108 test months at a threshold of 0.007, so 56 of those alerts were false alarms. The "same as last month" rule beats it because crisis months come in runs; the model's value, if any, is that it raised its probability before episodes began:

| Episode | Evaluated | Crisis months flagged | First alert | Lead before start |
|---|---|---|---|---|
| Asian Contagion (1997-10 to 1998-03) | held-out validation | 5 of 6 | 1996-12 | 10 months before |
| GFC (2008-09 to 2009-03) | held-out validation | 4 of 7 | 2008-10 | 1 month after |
| Taper Tantrum (2013-05 to 2013-08) | held-out validation | 3 of 4 | 2012-05 | 12 months before |
| 2022 Rupee Depreciation (2022-01 to 2022-12) | test (2022) | 10 of 12 | 2021-02 | 11 months before |

Validation (3 held-out episodes inside the training years): forecast AUC-ROC 0.59, AUC-PR 0.25 (random = 0.19). Features used: 36. Months before 1992-04 are excluded (too little history for the rolling features).

Features that move the forecast most (mean absolute SHAP value over the test months): `inr_deviation_6m`, `dxy_change_3m`, `inflation_yoy`, `reserves_chg_24m`, `money_growth`.
<!-- METRICS:END -->

### How to read this

- **Forecast vs nowcast.** The forecast answers the early-warning question: given everything known by the end of last month, is this month a crisis month? The nowcast may also use this month's own rupee move, so it measures how well an already-visible crisis is *recognised*. Only the forecast is an early warning.
- **One test episode.** The test years contain a single crisis (2022, 12 months), so every test number is noisy. The 95% ranges come from a moving-block bootstrap and are wide on purpose.
- **Crisis months come in runs**, so "same as last month" is a very strong baseline for month-by-month accuracy. It cannot warn of anything before an episode starts; the table of lead times shows what the model adds.
- **Not trading or policy advice.** This is a study of five historical episodes.

### Why these numbers are lower than the project's first numbers

The first version of this project reported AUC-ROC 0.780, AUC-PR 0.367, recall 91.7% and precision 28.2%. Those numbers were overstated, for reasons that are now fixed and covered by tests:

| In the first version | Now |
|---|---|
| The number of trees and the alert threshold (0.404) were chosen **on the test set** | Both are chosen on held-out validation episodes inside the training years; the test years are scored once |
| The model predicted month *t* using month *t*'s own rupee move and CPI (a nowcast, called "one month ahead") | The forecast only uses data known by the end of month *t-1*; annual World Bank data is lagged 12 months. The nowcast is reported separately |
| Raw trending levels (rupee rate, CPI level, dollar index, reserves in USD) were inputs, so a tree could read "higher than ever" as "crisis" | Only changes and ratios are used |
| Regime clusters and CUSUM / Isolation Forest signals, fitted on all 1991 to 2023, were inputs; missing values were filled with the test set's median | They are not model inputs (they remain descriptive analysis); no imputation is done |
| No comparison with a simple baseline, no uncertainty | Baseline, 95% ranges, lead times and false alarms are reported |

---

## What This Project Does

India has experienced five distinct currency-crisis episodes since 1991, hand-labelled in `data/labels/india_crisis_episodes.csv`:

| Episode                 | Period            | Trigger                                   |
| ----------------------- | ----------------- | ----------------------------------------- |
| BOP Crisis              | Jun to Dec 1991   | Balance of payments collapse, IMF bailout |
| Asian Contagion         | Oct 1997 to Mar 1998 | Regional contagion from Southeast Asia |
| Global Financial Crisis | Sep 2008 to Mar 2009 | Dollar surge, capital outflows         |
| Taper Tantrum           | May to Aug 2013   | Fed signalling QE tapering, EM selloff    |
| Rupee Depreciation      | Jan to Dec 2022   | Fed rate hike cycle, DXY surge            |

The 1991 episode starts at the very beginning of the data, before the rolling features have enough history, so it is not used to train or test the model (it stays in the descriptive notebooks).

---

## Folder Structure

```text
.
|-- data/
|   |-- raw/               fetched from APIs (never edit by hand)
|   |   |-- india_monthly_fred.csv, india_annual_worldbank.csv, india_crisis_labels.csv
|   |-- processed/         features, splits, predictions
|   |   |-- india_panel_features.csv      396 months x 43 columns (notebook 02)
|   |   |-- india_regimes.csv, anomaly_signals.csv   descriptive only (notebooks 04, 05)
|   |   |-- india_full_predictions.csv    every month: probability + where it came from (in-sample / out-of-fold / test)
|   |   |-- india_test_predictions.csv    the test years only
|   `-- labels/india_crisis_episodes.csv  hand-labelled episodes
|-- notebooks/             run in order 01 -> 07
|-- src/
|   |-- data/              FRED / World Bank / IMF collectors
|   |-- features/engineer.py   rolling features (FeatureEngineer)
|   |-- models/
|   |   |-- ews.py         the model: feature lags, validation, threshold, metrics, bootstrap, lead times
|   |   |-- report.py      writes reports/metrics.json and the results block of this README
|   |   `-- build.py       `python -m src.models.build`
|   `-- utils/temporal.py  look-ahead sanity check, walk-forward splits
|-- tests/                 pytest suite (see "Tests")
|-- dashboard/app.py       Plotly Dash dashboard
|-- reports/
|   |-- metrics.json       EVERY number reported anywhere comes from this file
|   |-- xgboost_india_ews.json   the saved forecast model
|   `-- figures/           plots saved by the notebooks
|-- .env.example           copy to .env and add your FRED key
`-- requirements.txt
```

---

## How to Run

### 1. Setup

```bash
pip install -r requirements.txt

copy .env.example .env      # then edit .env and set FRED_API_KEY=your_key
# free key: https://fred.stlouisfed.org/docs/api/api_key.html
```

`.env` is git-ignored; `.env.example` is committed and must only ever hold the placeholder.

### 2. Run the notebooks in order

```text
01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07
```

Notebook 01 fetches fresh data (needs the key and an internet connection). The processed files are committed, so you can start at 07 to reproduce the results.

### 3. Refresh the results without opening a notebook

```bash
python -m src.models.build
```

This re-runs the model and rewrites `reports/metrics.json`, the predictions, the saved model and the results block above. The run is deterministic (fixed seeds).

### 4. The dashboard

```bash
run_dashboard.bat            # or:  python dashboard/app.py
```

Open http://127.0.0.1:8050. The score cards, threshold and probability chart all read `reports/metrics.json` and the predictions file, so they always match this README. Set `DASH_DEBUG=1` for Dash's developer mode (off by default: debug mode exposes an interactive debugger).

---

## Tests

```bash
python -m pytest
```

The suite protects the properties that make the numbers trustworthy:

| Test | What it proves |
|---|---|
| `test_forecast_inputs_for_month_t_ignore_everything_from_month_t_on` | Rewriting month *t* and every later month of the raw data cannot change month *t*'s model inputs |
| `test_changing_the_test_years_changes_nothing_that_was_chosen` | Flipping every test label and scrambling every test input leaves the chosen depth, trees, threshold and validation scores identical |
| validation-fold tests | Validation windows stay inside the training years and have a 12-month purge gap around them |
| metric, bootstrap and lead-time tests | Confusion counts, F1 threshold, repeatable bootstrap, episode lead times |
| `test_readme_sync` | The results block in this README matches `reports/metrics.json` |
| feature-engineering tests | Rolling features use only earlier months |

---

## Data Sources

### FRED (Federal Reserve Economic Data), monthly

Requires a free API key set in `.env`.

| Column      | FRED Series     | Description                                  |
| ----------- | --------------- | -------------------------------------------- |
| `inr_usd`   | DEXINUS         | Indian rupee per US dollar                   |
| `india_cpi` | CPALTT01INM657N | India CPI all items (MoM %)                  |
| `fed_funds` | FEDFUNDS        | US Federal Funds Rate                        |
| `dxy`       | DTWEXBGS        | Trade-weighted US dollar index               |

### World Bank, annual (spread over the months of each year)

No API key required.

| Column         | Indicator         | Description                           |
| -------------- | ----------------- | ------------------------------------- |
| `gdp_growth`   | NY.GDP.MKTP.KD.ZG | GDP growth (annual %)                 |
| `current_acct` | BN.CAB.XOKA.GD.ZS | Current account balance (% GDP)       |
| `ext_debt`     | DT.DOD.DECT.GN.ZS | External debt (% GNI)                 |
| `broad_money`  | FM.LBL.BMNY.GD.ZS | Broad money M3 (% GDP)                |
| `fx_reserves`  | FI.RES.TOTL.CD    | Total foreign exchange reserves (USD) |
| `inflation_wb` | FP.CPI.TOTL.ZG    | CPI inflation (annual %)              |

An annual value describes the whole year but is published long after it ends. Spreading it over the year's months (as the panel does) means January would "know" the whole year, so the model uses annual series **lagged 12 months**.

---

## Feature Engineering

Features are built in `src/features/engineer.py` (rolling calculations use `.shift(1)` first, so they only look at earlier months). The model then applies **availability lags** in `src/models/ews.py`, in three groups:

| Group | Lag the model applies | Features |
|---|---|---|
| Already built from earlier months | 0 | rolling inflation mean / volatility, dollar-index changes, Fed-funds changes |
| Built from the month itself | 1 month | Fed funds rate, rupee return, depreciation and acceleration, deviation from trend, monthly / yearly inflation and its acceleration |
| Annual World Bank data and what is derived from it | 12 months | GDP growth, current account, external debt, broad money, World Bank inflation, money growth gap, reserve changes, current-account and debt changes |

Not used as inputs: the raw rupee rate, CPI level, dollar index and reserves in dollars (they trend, so a tree reads "higher than ever" as "crisis"), and the regime / anomaly outputs of notebooks 04 and 05 (fitted on the full history).

---

## Pipeline Overview

### Notebook 01: Data collection
Fetches FRED and World Bank data into `data/raw/` and expands the hand-labelled episodes into a monthly label series.

### Notebook 02: Data preparation
Merges the monthly and annual data, audits missing values, builds the rolling features and checks them with `assert_no_lookahead()`. That function is a heuristic only (it catches features correlating better with the *next* month's label); the real guarantee is the test that rewrites the data, described under Tests.

### Notebook 03: Exploratory analysis
INR/USD timeline with the crisis episodes shaded, macro panels, pre-crisis trajectories and a correlation heatmap.

### Notebook 04: Regime clustering (descriptive)
K-means (K=3) on the full feature matrix gives three macro regimes (early stress, calm decade, modern era). It is fitted on all 33 years, so it describes the history but is **not** a model input.

### Notebook 05: Anomaly detection (descriptive)
CUSUM on rupee returns and an Isolation Forest on the feature space, both using full-history statistics. Useful for looking back at the episodes; not model inputs.

### Notebook 06: Granger causality
Tests the chain *Fed hike, then dollar strength, then falling reserves, then a weaker rupee, then crisis*. Granger tests on a handful of episodes have little power, so treat the results as suggestive.

| Link                                 | Significant?      | Best lag   |
| ------------------------------------ | ----------------- | ---------- |
| Fed Funds to DXY                     | Yes               | 3 to 6 months |
| DXY to reserve depletion             | No                | n/a        |
| Reserve depletion to INR depreciation | Yes              | 5 months   |
| INR depreciation to crisis           | No (small sample) | n/a        |
| Inflation to crisis                  | No                | n/a        |

### Notebook 07: The model and its evaluation
Chooses the settings on validation episodes, scores the test years once, compares with the baseline, reports lead times and false alarms, explains with SHAP, and writes `reports/metrics.json` plus the results block of this README. See "Results" at the top.

---

## Key Design Decisions

- **Monthly frequency.** About 390 monthly observations against about 33 annual ones, which allows proper temporal validation.
- **Strictly temporal split, no shuffling.** Training is 1992 to 2014 and the test is 2015 to 2023. The 2013 Taper Tantrum stays in training and the 2022 episode in the test.
- **Validation by crisis episode.** The training years hold only three usable episodes, so each fold holds out one episode (plus 12 calm months either side) with a 12-month purge gap, and the pooled out-of-fold predictions choose depth, trees and the threshold.
- **Class weighting over SMOTE.** With 17 crisis months in training, synthetic samples would mislead; `scale_pos_weight` is used instead.
- **No imputation.** XGBoost handles missing values natively, so no statistic is ever computed from future or test data.
- **Everything reported comes from one file.** `reports/metrics.json` feeds the README, the dashboard and the notebook.

---

## Limitations

- Five episodes in 33 years, and one in the test period: any score has very wide uncertainty.
- The crisis labels are judgement-based episode dates, not a formula. A different definition would change every number.
- Annual World Bank values are revised after publication; the data here is the latest vintage, not what was known at the time.
- The model flags many calm months at its chosen threshold (see the false-alarm count above), so it is a screening signal, not a trigger.

---

## Requirements

See `requirements.txt` (tested with Python 3.12, XGBoost 3.0, SHAP 0.51, Dash 4.0). Install with `pip install -r requirements.txt`.
