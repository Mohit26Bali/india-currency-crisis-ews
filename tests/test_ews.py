"""Tests for the early-warning model: the rules in src/models/ews.py are enforced here."""

import numpy as np
import pandas as pd
import pytest

from src.features.engineer import FeatureEngineer
from src.models import ews


# ---------------------------------------------------------------------------------------------------------------
# a synthetic raw panel, so the tests can change the data and see what moves
def raw_panel(months=150, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2000-01-01", periods=months, freq="MS")
    walk = lambda start, step: start + np.cumsum(rng.normal(0, step, months))
    return pd.DataFrame({
        "date": dates,
        "inr_usd": 45 + np.cumsum(np.abs(rng.normal(0.1, 0.3, months))),
        "india_cpi": 100 + np.cumsum(np.abs(rng.normal(0.5, 0.2, months))),
        "fed_funds": np.abs(walk(2, 0.1)),
        "dxy": 90 + np.cumsum(rng.normal(0, 0.4, months)),
        "fx_reserves": 1e11 + np.cumsum(rng.normal(1e8, 5e8, months)),
        "gdp_growth": walk(6, 0.2),
        "current_acct": walk(-1, 0.1),
        "ext_debt": walk(20, 0.2),
        "broad_money": walk(70, 0.3),
        "inflation_wb": walk(6, 0.2),
        "crisis": (rng.random(months) < 0.1).astype(int),
    })


def engineered(raw):
    return FeatureEngineer().transform(raw)


# ---------------------------------------------------------------------------------------------------------------
class TestNoLookahead:
    """The most important property: a month's model inputs cannot depend on that month's own data."""

    @pytest.mark.parametrize("t", [60, 99, 120])
    def test_forecast_inputs_for_month_t_ignore_everything_from_month_t_on(self, t):
        raw = raw_panel()
        before = ews.forecast_features(engineered(raw), mode="forecast")

        tampered = raw.copy()
        cols = [c for c in raw.columns if c not in ("date", "crisis")]
        tampered.loc[t:, cols] = tampered.loc[t:, cols] * 3 + 50   # rewrite month t and every later month
        after = ews.forecast_features(engineered(tampered), mode="forecast")

        features = ews.model_features()
        pd.testing.assert_series_equal(before.loc[t, features], after.loc[t, features], check_names=False)

    def test_the_check_has_teeth_nowcast_inputs_DO_change(self):
        raw = raw_panel()
        t = 99
        before = ews.forecast_features(engineered(raw), mode="nowcast")
        tampered = raw.copy()
        tampered.loc[t:, ["inr_usd", "india_cpi", "fed_funds"]] *= 3
        after = ews.forecast_features(engineered(tampered), mode="nowcast")
        changed = [c for c in ews.MONTHLY_SAME_MONTH
                   if not np.isclose(before.loc[t, c], after.loc[t, c], equal_nan=True)]
        assert "inr_depreciation" in changed and "inflation_mom" in changed

    def test_annual_series_are_lagged_twelve_months(self):
        raw = raw_panel()
        eng = engineered(raw)
        out = ews.forecast_features(eng)
        for column in ["gdp_growth", "current_acct", "ext_debt", "broad_money", "inflation_wb"]:
            assert out.loc[40, column] == pytest.approx(eng.loc[28, column])

    def test_same_month_series_are_lagged_one_month(self):
        eng = engineered(raw_panel())
        out = ews.forecast_features(eng)
        for column in ["fed_funds", "inr_depreciation", "inflation_yoy"]:
            assert out.loc[70, column] == pytest.approx(eng.loc[69, column])


class TestFeatureSet:
    def test_raw_trending_levels_and_full_history_features_are_never_inputs(self, panel):
        frame = ews.forecast_features(panel)
        used = set(ews.model_features())
        assert not used & set(ews.RAW_TRENDING_LEVELS)
        assert not used & set(ews.FITTED_ON_FULL_HISTORY)
        assert set(frame.columns) - {"date", "crisis", "episode_name"} == used & set(frame.columns)

    def test_every_input_is_classified_with_a_lag(self):
        assert set(ews.LAGS) == set(ews.AVAILABLE_AT_T_MINUS_1) | set(ews.MONTHLY_SAME_MONTH) | set(ews.ANNUAL)

    def test_no_infinities_reach_the_model(self, panel):
        frame = ews.forecast_features(panel)
        assert not np.isinf(frame[ews.model_features()].to_numpy(dtype=float)).any()

    def test_modes_are_validated(self, panel):
        with pytest.raises(ValueError):
            ews.forecast_features(panel, mode="oracle")

    def test_months_with_too_little_history_are_excluded_from_training(self, panel):
        train, test = ews.split(ews.forecast_features(panel))
        assert train["date"].min() > pd.Timestamp("1991-12-01")
        assert train["date"].max() < ews.CUTOFF <= test["date"].min()
        assert len(test) == 108
        assert (ews.usable_months(ews.forecast_features(panel)) | (panel["date"] >= ews.CUTOFF)).sum() >= len(train)


class TestValidationDesign:
    def test_folds_never_train_near_the_window_they_are_scored_on(self, panel):
        train, _ = ews.split(ews.forecast_features(panel))
        folds = ews.validation_folds(train)
        assert [f["name"] for f in folds] == list(ews.VALIDATION_EPISODES)
        for fold in folds:
            val_dates = train.loc[fold["val_idx"], "date"]
            fit_dates = train.loc[fold["fit_idx"], "date"]
            assert len(val_dates) > 12 and len(fit_dates) > 60
            assert not set(val_dates) & set(fit_dates)
            gap = ews.PURGE_MONTHS
            nearest = min(abs((d.year - v.year) * 12 + d.month - v.month) for d in fit_dates for v in (val_dates.min(), val_dates.max()))
            assert nearest > gap                       # at least a year of buffer on either side
            assert val_dates.min() < pd.Timestamp(ews.VALIDATION_EPISODES[fold["name"]][0])   # calm months before the episode

    def test_validation_stays_inside_the_training_years(self, panel):
        train, _ = ews.split(ews.forecast_features(panel))
        for fold in ews.validation_folds(train):
            assert train.loc[fold["val_idx"], "date"].max() < ews.CUTOFF


class TestTestSetIsTouchedOnce:
    def test_changing_the_test_years_changes_nothing_that_was_chosen(self, panel):
        """The regression test for the old bug: trees, depth and threshold were picked on the test set."""
        a = ews.run(panel, bootstrap_resamples=20)

        tampered = panel.copy()
        test_rows = tampered["date"] >= ews.CUTOFF
        tampered.loc[test_rows, "crisis"] = 1 - tampered.loc[test_rows, "crisis"]          # flip every test label
        numeric = [c for c in tampered.columns if c not in ("date", "crisis", "episode_name") and pd.api.types.is_numeric_dtype(tampered[c])]
        rng = np.random.default_rng(1)
        tampered.loc[test_rows, numeric] = rng.normal(size=(int(test_rows.sum()), len(numeric)))   # scramble every test input
        b = ews.run(tampered, bootstrap_resamples=20)

        assert a.metrics["selection"] == b.metrics["selection"]                    # params, threshold, validation grid
        assert a.metrics["validation_out_of_fold"] == b.metrics["validation_out_of_fold"]
        assert a.metrics["test"]["auc_roc"] != b.metrics["test"]["auc_roc"]        # ...while the test score does move
        pd.testing.assert_series_equal(
            a.frame.loc[a.frame["date"] < ews.CUTOFF, "crisis_prob"], b.frame.loc[b.frame["date"] < ews.CUTOFF, "crisis_prob"])

    def test_running_twice_gives_identical_results(self, panel):
        a = ews.run(panel, bootstrap_resamples=20)
        b = ews.run(panel, bootstrap_resamples=20)
        assert a.metrics == b.metrics


class TestMetrics:
    def test_threshold_maximises_hit_rate_minus_false_alarm_rate_on_the_data_given(self):
        y = np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0])
        p = np.array([.1, .2, .1, .3, .8, .7, .4, .9, .2, .1])
        t = ews.choose_threshold(y, p)
        assert 0.4 < t <= 0.7
        m = ews.classification_metrics(y, p, t)
        assert m["recall"] == 1.0 and m["fp"] == 0

    def test_threshold_does_not_degenerate_to_flagging_everything_for_a_weak_model(self):
        """The reason F1 was replaced: with a weak signal the best-F1 threshold flags nearly every month."""
        rng = np.random.default_rng(0)
        y = (rng.random(400) < 0.19).astype(int)
        p = np.clip(0.4 * rng.random(400) + 0.12 * y, 0, 1)        # barely informative
        t = ews.choose_threshold(y, p)
        assert (p >= t).mean() < 0.85

    def test_confusion_counts(self):
        m = ews.classification_metrics(np.array([1, 1, 0, 0, 0]), np.array([.9, .2, .8, .1, .1]), 0.5)
        assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 2)
        assert m["precision"] == pytest.approx(0.5) and m["recall"] == pytest.approx(0.5)
        assert m["flagged_months"] == 2 and m["prevalence"] == pytest.approx(0.4)

    def test_no_crisis_means_no_auc_instead_of_a_wrong_number(self):
        assert ews.classification_metrics(np.zeros(5), np.linspace(0, 1, 5), 0.5)["auc_roc"] is None

    def test_bootstrap_is_repeatable_and_brackets_the_estimate(self):
        rng = np.random.default_rng(3)
        y = (np.arange(108) % 9 == 0).astype(int)
        p = np.clip(y * 0.4 + rng.random(108) * 0.6, 0, 1)
        a = ews.block_bootstrap_ci(y, p, 0.6, n=300)
        assert a == ews.block_bootstrap_ci(y, p, 0.6, n=300)
        point = ews.classification_metrics(y, p, 0.6)["auc_roc"]
        assert a["auc_roc"][0] <= point <= a["auc_roc"][1]

    def test_bootstrap_counts_resamples_it_could_not_score(self):
        y = np.zeros(48, dtype=int)
        y[:6] = 1
        ci = ews.block_bootstrap_ci(y, np.linspace(1, 0, 48), 0.5, block=6, n=200)
        assert ci["resamples_skipped_no_crisis"] > 0
        assert ci["resamples_used"] + ci["resamples_skipped_no_crisis"] == 200

    def test_persistence_baseline_is_last_months_label(self):
        frame = pd.DataFrame({"crisis": [0, 1, 1, 0]})
        assert ews.persistence_baseline(frame).tolist() == [0, 0, 1, 1]

    def test_episode_report_measures_lead_time(self):
        dates = pd.date_range("2020-01-01", periods=12, freq="MS")
        frame = pd.DataFrame({"date": dates, "crisis": [0] * 6 + [1] * 3 + [0] * 3, "episode_name": [None] * 6 + ["Test Crisis"] * 3 + [None] * 3})
        prob = np.array([0, 0, 0.9, 0, 0, 0, 0.9, 0.9, 0, 0, 0, 0])      # first alert in March, crisis starts in July
        report = ews.episode_report(frame, prob, 0.5, pd.Series(["test"] * 12))
        assert report[0]["lead_months"] == 4 and report[0]["flagged_months"] == 2 and report[0]["alert_months_in_12_before_start"] == 1

    def test_an_episode_never_alerted_says_so(self):
        dates = pd.date_range("2020-01-01", periods=6, freq="MS")
        frame = pd.DataFrame({"date": dates, "crisis": [0, 0, 1, 1, 0, 0], "episode_name": [None, None, "X", "X", None, None]})
        report = ews.episode_report(frame, np.zeros(6), 0.5, pd.Series(["test"] * 6))
        assert report[0]["first_alert"] is None and report[0]["lead_months"] is None
