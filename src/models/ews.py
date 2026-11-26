"""
The early-warning model, written so that its headline numbers can be trusted.

The rules this module enforces (and tests/test_ews.py proves):

1. INFORMATION AVAILABLE AT THE TIME.  A prediction for month t may only use data that was known by the end of
   month t-1.  Monthly market series are lagged one month; annual World Bank series are lagged twelve months
   (they are published well after the year they describe, and the panel spreads each annual value over its own
   year's months, so without a lag January would "know" the whole year).
2. NO RAW TRENDING LEVELS.  The rupee rate, the CPI level, the dollar index and the reserves in dollars all
   trend upward.  A tree model reads "above anything seen before" as "crisis".  Only changes and ratios are used.
3. NOTHING FITTED ON THE FUTURE.  The k-means regimes and the CUSUM / Isolation Forest signals were fitted on the
   whole 1991-2023 history, so they are not used as model inputs.  There is no imputation either (XGBoost
   handles gaps natively), so no median is ever computed from test data.
4. THE TEST YEARS ARE TOUCHED ONCE.  The number of trees and the alert threshold are chosen on held-out
   validation episodes inside the training years; the 2015-2023 test set is scored once, afterwards.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

TARGET = "crisis"
CUTOFF = pd.Timestamp("2015-01-01")  # first test month
SEED = 42

# --- which columns the model may see, and how late each one becomes known -------------------------------------------
# lag 0: already built from data up to the PREVIOUS month (src/features/engineer.py shifts them before rolling)
AVAILABLE_AT_T_MINUS_1 = [
    "inflation_mean_6m", "inflation_std_6m", "inflation_mean_12m", "inflation_std_12m",
    "inflation_mean_24m", "inflation_std_24m", "inflation_mean_36m", "inflation_std_36m",
    "dxy_change_3m", "dxy_change_12m", "fed_change_6m", "fed_change_12m",
]
# lag 1: built from month t itself, so shift by one month
MONTHLY_SAME_MONTH = [
    "fed_funds", "inr_log_return", "inr_depreciation", "inr_accel",
    "inr_deviation_6m", "inr_deviation_12m", "inr_deviation_24m", "inr_deviation_36m",
    "inflation_mom", "inflation_yoy", "inflation_accel",
]
# lag 12: annual World Bank series (and everything derived from them), published long after the year ends
ANNUAL = [
    "gdp_growth", "current_acct", "ext_debt", "broad_money", "inflation_wb",
    "money_growth", "money_gdp_gap", "ca_deterioration_2y", "ext_debt_chg_2y",
    "reserves_chg_6m", "reserves_chg_12m", "reserves_chg_24m", "reserve_depletion_3m",
]
LAGS = {**{c: 0 for c in AVAILABLE_AT_T_MINUS_1}, **{c: 1 for c in MONTHLY_SAME_MONTH}, **{c: 12 for c in ANNUAL}}
FEATURES = list(LAGS)

# "forecast" (the real early-warning question): predict month t from data known by the end of month t-1.
# "nowcast": the same model, but it may also read month t's own rupee move and CPI. That measures how well an
# already-visible crisis is RECOGNISED, which is what the project's first numbers actually measured.
MODES = ("forecast", "nowcast")


def lags_for(mode: str) -> dict:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    return LAGS if mode == "forecast" else {**LAGS, **{c: 0 for c in MONTHLY_SAME_MONTH}}

# deliberately NOT model inputs
RAW_TRENDING_LEVELS = ["inr_usd", "india_cpi", "dxy", "fx_reserves"]
FITTED_ON_FULL_HISTORY = ["regime", "cusum_signal", "cusum_pos", "cusum_neg", "iso_score", "iso_anomaly", "anomaly_score"]

MIN_FEATURE_COVERAGE = 0.5  # a month needs at least half of its features to be usable (drops the first months of 1991)

# --- validation: leave one crisis episode out (the training years hold only three usable episodes) -----------------
VALIDATION_EPISODES = {
    "Asian Contagion": ("1997-10-01", "1998-03-01"),
    "GFC": ("2008-09-01", "2009-03-01"),
    "Taper Tantrum": ("2013-05-01", "2013-08-01"),
}
WINDOW_MONTHS = 12  # a validation window is the episode plus 12 calm months either side
PURGE_MONTHS = 12   # months removed from training around each window, so labels cannot leak across the border

PARAM_GRID = {"max_depth": [2, 3], "n_estimators": [100, 200, 400]}
FIXED_PARAMS = dict(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=3)


def model_features() -> list[str]:
    return list(FEATURES)


def forecast_features(panel: pd.DataFrame, mode: str = "forecast") -> pd.DataFrame:
    """
    Turns the engineered panel (one row per month, features computed at month t) into model inputs for predicting
    month t using only what was known by the end of month t-1.

    Returns: date, crisis, episode_name (if present) and the model features. No infinities, no raw levels.
    """
    df = panel.sort_values("date").reset_index(drop=True)
    out = df[["date", TARGET] + (["episode_name"] if "episode_name" in df.columns else [])].copy()
    for column, lag in lags_for(mode).items():
        if column in df.columns:
            out[column] = df[column].shift(lag) if lag else df[column]
    features = [c for c in FEATURES if c in out.columns]
    out[features] = out[features].replace([np.inf, -np.inf], np.nan)
    return out


def usable_months(frame: pd.DataFrame) -> pd.Series:
    """Months with enough history to have at least half of the features."""
    features = [c for c in FEATURES if c in frame.columns]
    return frame[features].notna().mean(axis=1) >= MIN_FEATURE_COVERAGE


def split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Usable training months (before 2015) and the test months (2015 onwards)."""
    usable = usable_months(frame)
    train = frame[usable & (frame["date"] < CUTOFF)].reset_index(drop=True)
    test = frame[frame["date"] >= CUTOFF].reset_index(drop=True)
    return train, test


# --------------------------------------------------------------------------------------------------------------------
def make_model(params: dict, scale_pos_weight: float) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        **FIXED_PARAMS,
        **params,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=SEED,
        n_jobs=1,
        tree_method="hist",
    )


def fit(train: pd.DataFrame, params: dict) -> xgb.XGBClassifier:
    features = [c for c in FEATURES if c in train.columns]
    y = train[TARGET]
    pos = int((y == 1).sum())
    if pos == 0:
        raise ValueError("The training months contain no crisis month.")
    model = make_model(params, scale_pos_weight=(len(y) - pos) / pos)
    model.fit(train[features], y)
    return model


def predict(model: xgb.XGBClassifier, frame: pd.DataFrame) -> np.ndarray:
    features = [c for c in FEATURES if c in frame.columns]
    return model.predict_proba(frame[features])[:, 1]


# --------------------------------------------------------------------------------------------------------------------
def validation_folds(train: pd.DataFrame) -> list[dict]:
    """One fold per validation episode: a held-out window, and training months with a purge gap around it."""
    folds = []
    for name, (start, end) in VALIDATION_EPISODES.items():
        w_start = pd.Timestamp(start) - pd.DateOffset(months=WINDOW_MONTHS)
        w_end = pd.Timestamp(end) + pd.DateOffset(months=WINDOW_MONTHS)
        p_start = w_start - pd.DateOffset(months=PURGE_MONTHS)
        p_end = w_end + pd.DateOffset(months=PURGE_MONTHS)
        val_mask = (train["date"] >= w_start) & (train["date"] <= w_end)
        fit_mask = (train["date"] < p_start) | (train["date"] > p_end)
        folds.append({"name": name, "val_idx": train.index[val_mask], "fit_idx": train.index[fit_mask],
                      "window": (w_start, w_end)})
    return folds


def select_on_validation(train: pd.DataFrame) -> dict:
    """
    Chooses the number of trees / depth and the alert threshold using ONLY the training years.
    Returns the chosen params, the threshold, every configuration's score, and the pooled out-of-fold probabilities.
    """
    folds = validation_folds(train)
    results = []
    best = None
    for depth, trees in itertools.product(PARAM_GRID["max_depth"], PARAM_GRID["n_estimators"]):
        params = {"max_depth": depth, "n_estimators": trees}
        oof = pd.Series(np.nan, index=train.index)
        for fold in folds:
            model = fit(train.loc[fold["fit_idx"]], params)
            oof.loc[fold["val_idx"]] = predict(model, train.loc[fold["val_idx"]])
        scored = oof.notna()
        y = train.loc[scored, TARGET]
        ap = float(average_precision_score(y, oof[scored]))
        auc = float(roc_auc_score(y, oof[scored]))
        results.append({"max_depth": depth, "n_estimators": trees, "oof_auc_pr": ap, "oof_auc_roc": auc})
        # ties go to the simpler model
        key = (round(ap, 6), -depth, -trees)
        if best is None or key > best[0]:
            best = (key, params, oof)
    _, params, oof = best
    scored = oof.notna()
    threshold = choose_threshold(train.loc[scored, TARGET].to_numpy(), oof[scored].to_numpy())
    return {"params": params, "threshold": threshold, "grid": results, "oof": oof, "folds": folds}


def choose_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """
    The alert cut-off that maximises Youden's J (hit rate minus false-alarm rate) on the given VALIDATION data.
    Ties: the middle of the best ones.

    Why Youden's J and not the best F1?  With a weak model F1 can drift towards "flag almost every month" (flagging
    everything already scores about 2p/(1+p), which is 0.32 when 19% of validation months are crisis months), while J
    weighs false alarms against the number of calm months. On this project's data both rules choose the same cut-off
    (checked); J is kept because it does not depend on how rare crisis months happen to be.
    """
    fpr, tpr, thresholds = roc_curve(y, p)
    keep = np.isfinite(thresholds)
    j = (tpr - fpr)[keep]
    candidates = thresholds[keep]
    best = np.flatnonzero(np.isclose(j, j.max()))
    return float(candidates[best[len(best) // 2]])


# --------------------------------------------------------------------------------------------------------------------
def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y).astype(int)
    flagged = np.asarray(p) >= threshold
    tp = int(((y == 1) & flagged).sum())
    fp = int(((y == 0) & flagged).sum())
    fn = int(((y == 1) & ~flagged).sum())
    tn = int(((y == 0) & ~flagged).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    has_both = len(np.unique(y)) == 2
    return {
        "auc_roc": float(roc_auc_score(y, p)) if has_both else None,
        "auc_pr": float(average_precision_score(y, p)) if has_both else None,
        "prevalence": float(y.mean()),
        "threshold": float(threshold),
        "precision": precision, "recall": recall, "f1": f1,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "months": int(len(y)), "crisis_months": int(y.sum()), "flagged_months": int(flagged.sum()),
    }


def block_bootstrap_ci(y: np.ndarray, p: np.ndarray, threshold: float, block: int = 12, n: int = 2000, seed: int = SEED) -> dict:
    """
    95% ranges from a moving-block bootstrap (blocks of `block` consecutive months, because neighbouring months are
    not independent). Resamples with no crisis month cannot be scored and are skipped; their share is reported.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p)
    rng = np.random.default_rng(seed)
    length = len(y)
    block = min(block, length)
    starts_max = length - block
    per_metric: dict[str, list[float]] = {"auc_roc": [], "auc_pr": [], "precision": [], "recall": [], "f1": []}
    skipped = 0
    for _ in range(n):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.integers(0, starts_max + 1, size=int(np.ceil(length / block)))])[:length]
        if y[idx].sum() == 0 or y[idx].sum() == len(idx):
            skipped += 1
            continue
        m = classification_metrics(y[idx], p[idx], threshold)
        for key in per_metric:
            per_metric[key].append(m[key])
    ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None for k, v in per_metric.items()}
    ci["resamples_used"] = n - skipped
    ci["resamples_skipped_no_crisis"] = skipped
    return ci


def persistence_baseline(frame: pd.DataFrame) -> np.ndarray:
    """The naive rule 'this month is a crisis if last month was': needs no model at all."""
    return frame[TARGET].shift(1).fillna(0).to_numpy()


def episode_report(frame: pd.DataFrame, prob: np.ndarray, threshold: float, kind: pd.Series) -> list[dict]:
    """
    For every crisis episode: when was the first alert, and how many months of the episode were flagged?
    lead_months > 0 means the first alert came that many months BEFORE the episode started.
    """
    d = frame[["date", TARGET, "episode_name"]].copy() if "episode_name" in frame.columns else frame[["date", TARGET]].copy()
    d["prob"] = prob
    d["kind"] = kind.to_numpy()
    d["alert"] = d["prob"] >= threshold
    reports = []
    crisis = d[d[TARGET] == 1]
    if "episode_name" not in d.columns:
        return reports
    for name, rows in crisis.groupby("episode_name", sort=False):
        start, end = rows["date"].min(), rows["date"].max()
        window = d[(d["date"] >= start - pd.DateOffset(months=12)) & (d["date"] <= end)]
        alerts_before = window[(window["date"] < start) & window["alert"]]
        first = window[window["alert"]]["date"].min() if window["alert"].any() else pd.NaT
        reports.append({
            "name": name, "start": start.strftime("%Y-%m"), "end": end.strftime("%Y-%m"), "months": int(len(rows)),
            "evaluated_as": str(rows["kind"].iloc[0]),
            "flagged_months": int(rows["alert"].sum()),
            "first_alert": None if pd.isna(first) else first.strftime("%Y-%m"),
            "lead_months": None if pd.isna(first) else int((start.year - first.year) * 12 + start.month - first.month),
            "alert_months_in_12_before_start": int(len(alerts_before)),
        })
    return reports


def top_shap_features(model: xgb.XGBClassifier, frame: pd.DataFrame, k: int = 8) -> list[dict]:
    """The features that move the predictions most (mean absolute SHAP value over the given months)."""
    import shap

    features = [c for c in FEATURES if c in frame.columns]
    values = shap.TreeExplainer(model).shap_values(frame[features])
    importance = np.abs(values).mean(axis=0)
    order = np.argsort(importance)[::-1][:k]
    return [{"feature": features[i], "mean_abs_shap": float(importance[i])} for i in order]


# --------------------------------------------------------------------------------------------------------------------
@dataclass
class Result:
    frame: pd.DataFrame          # all months: features, label, probability, prediction kind
    train: pd.DataFrame
    test: pd.DataFrame
    model: xgb.XGBClassifier
    selection: dict
    metrics: dict


def run(panel: pd.DataFrame, bootstrap_resamples: int = 2000, mode: str = "forecast") -> Result:
    """The whole honest pipeline. Everything chosen here is chosen without looking at the test years."""
    frame = forecast_features(panel, mode)
    train, test = split(frame)

    selection = select_on_validation(train)        # trees, depth and threshold: training years only
    model = fit(train, selection["params"])        # final model: all usable training months
    threshold = selection["threshold"]

    p_test = predict(model, test)                  # the test years are scored exactly once
    test_metrics = classification_metrics(test[TARGET].to_numpy(), p_test, threshold)
    test_metrics["ci95"] = block_bootstrap_ci(test[TARGET].to_numpy(), p_test, threshold, n=bootstrap_resamples)

    oof = selection["oof"]
    scored = oof.notna()
    oof_metrics = classification_metrics(train.loc[scored, TARGET].to_numpy(), oof[scored].to_numpy(), threshold)

    persistence_test = persistence_baseline(frame)[frame["date"] >= CUTOFF]
    baselines = {
        "persistence_test": classification_metrics(test[TARGET].to_numpy(), persistence_test, 0.5),
    }

    # one probability per month, and honesty about where it came from
    frame = frame.copy()
    frame["crisis_prob"] = np.nan
    frame["prediction_kind"] = "excluded_too_little_history"
    usable = usable_months(frame)
    in_train = usable & (frame["date"] < CUTOFF)
    frame.loc[in_train, "crisis_prob"] = predict(model, frame.loc[in_train])
    frame.loc[in_train, "prediction_kind"] = "in_sample"            # the model has seen these months
    # out-of-fold probabilities replace the in-sample ones inside the validation windows
    oof_by_date = pd.Series(oof.to_numpy(), index=train["date"])
    in_val = frame["date"].isin(oof_by_date[oof_by_date.notna()].index)
    frame.loc[in_val, "crisis_prob"] = frame.loc[in_val, "date"].map(oof_by_date)
    frame.loc[in_val, "prediction_kind"] = "out_of_fold"
    is_test = frame["date"] >= CUTOFF
    frame.loc[is_test, "crisis_prob"] = p_test
    frame.loc[is_test, "prediction_kind"] = "test"

    episodes = episode_report(frame[frame["crisis_prob"].notna()].reset_index(drop=True),
                              frame.loc[frame["crisis_prob"].notna(), "crisis_prob"].to_numpy(), threshold,
                              frame.loc[frame["crisis_prob"].notna(), "prediction_kind"].reset_index(drop=True))

    test_flagged = frame[is_test & (frame["crisis_prob"] >= threshold)]
    false_alarm_dates = test_flagged[test_flagged[TARGET] == 0]["date"].dt.strftime("%Y-%m").tolist()

    metrics = {
        "mode": mode,
        "test": test_metrics,
        "validation_out_of_fold": oof_metrics,
        "baselines": baselines,
        "episodes": episodes,
        "false_alarm_months_in_test": false_alarm_dates,
        "top_shap_features_test": top_shap_features(model, test),
        "selection": {
            "params": {**selection["params"], **FIXED_PARAMS},
            "threshold": threshold,
            "grid": selection["grid"],
            "validation_episodes": list(VALIDATION_EPISODES),
        },
        "data": {
            "first_month": frame["date"].min().strftime("%Y-%m"),
            "last_month": frame["date"].max().strftime("%Y-%m"),
            "train_first_month": train["date"].min().strftime("%Y-%m"),
            "train_last_month": train["date"].max().strftime("%Y-%m"),
            "train_months": int(len(train)),
            "train_crisis_months": int(train[TARGET].sum()),
            "test_first_month": test["date"].min().strftime("%Y-%m"),
            "test_last_month": test["date"].max().strftime("%Y-%m"),
            "test_months": int(len(test)),
            "test_crisis_months": int(test[TARGET].sum()),
            "months_excluded_for_too_little_history": int((~usable & (frame["date"] < CUTOFF)).sum()),
            "features": [c for c in FEATURES if c in frame.columns],
        },
    }
    return Result(frame=frame, train=train, test=test, model=model, selection=selection, metrics=metrics)
