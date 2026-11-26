"""Tests for src/features/engineer.py and src/utils/temporal.py."""

import numpy as np
import pandas as pd
import pytest

from src.features.engineer import FeatureEngineer
from src.utils.temporal import assert_no_lookahead, temporal_cv_splits


def monthly(n=60, **series):
    data = {"date": pd.date_range("2010-01-01", periods=n, freq="MS")}
    data.update({k: v if hasattr(v, "__len__") else np.full(n, v) for k, v in series.items()})
    return pd.DataFrame(data)


class TestFeatureEngineer:
    def test_rupee_depreciation_is_positive_when_the_rate_rises(self):
        df = monthly(inr_usd=np.linspace(50, 60, 60))
        out = FeatureEngineer().transform(df)
        assert (out["inr_depreciation"].dropna() > 0).all()
        assert out["inr_depreciation"].iloc[1] == pytest.approx(np.log(df["inr_usd"][1] / df["inr_usd"][0]) * 100)

    def test_rolling_means_are_built_from_the_previous_months_only(self):
        cpi = np.cumprod(np.full(60, 1.005)) * 100
        df = monthly(india_cpi=cpi)
        out = FeatureEngineer().transform(df)
        yoy = out["inflation_yoy"]
        assert out["inflation_mean_6m"].iloc[30] == pytest.approx(yoy.iloc[24:30].mean())   # months 24..29, not 30 itself

    def test_input_order_does_not_matter_and_the_input_is_not_modified(self):
        df = monthly(inr_usd=np.linspace(50, 60, 60))
        shuffled = df.sample(frac=1, random_state=1)
        before = shuffled.copy()
        out = FeatureEngineer().transform(shuffled)
        pd.testing.assert_frame_equal(shuffled, before)
        assert out["date"].is_monotonic_increasing

    def test_columns_that_are_missing_are_simply_skipped(self):
        out = FeatureEngineer().transform(monthly(inr_usd=np.linspace(50, 60, 60)))
        assert "inflation_yoy" not in out.columns and "inr_accel" in out.columns


class TestLookaheadChecker:
    def test_flags_a_feature_that_is_secretly_tomorrows_label(self):
        rng = np.random.default_rng(0)
        y = (rng.random(200) < 0.2).astype(int)
        df = pd.DataFrame({"date": pd.date_range("2000-01-01", periods=200, freq="MS"), "crisis": y,
                           "leaky": pd.Series(y).shift(-1).fillna(0), "noise": rng.normal(size=200)})
        with pytest.raises(AssertionError, match="leaky"):
            assert_no_lookahead(df)

    def test_passes_ordinary_features(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"date": pd.date_range("2000-01-01", periods=200, freq="MS"),
                           "crisis": (rng.random(200) < 0.2).astype(int), "noise": rng.normal(size=200)})
        assert_no_lookahead(df)

    def test_it_is_a_heuristic_only(self):
        """Documented limit: a feature copied from the SAME month's label is not caught, which is why
        tests/test_ews.py proves the property directly by rewriting the data instead."""
        y = (np.arange(200) % 7 == 0).astype(int)
        df = pd.DataFrame({"date": pd.date_range("2000-01-01", periods=200, freq="MS"), "crisis": y, "same_month": y})
        assert_no_lookahead(df)   # does not raise


class TestWalkForwardSplits:
    def test_each_fold_trains_strictly_before_it_tests(self):
        df = pd.DataFrame({"year": np.repeat(np.arange(1990, 2020), 12)})
        folds = list(temporal_cv_splits(df, n_splits=5, min_train_years=10))
        assert len(folds) == 5
        for train_idx, test_idx in folds:
            assert df.loc[train_idx, "year"].max() < df.loc[test_idx, "year"].min()

    def test_too_little_history_is_an_error(self):
        with pytest.raises(ValueError):
            list(temporal_cv_splits(pd.DataFrame({"year": [2000, 2001, 2002]}), n_splits=5))
