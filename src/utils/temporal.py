"""
Temporal utilities for time series modelling.
The key guard here is assert_no_lookahead, which verifies the feature panel
has no data leakage across the time axis.
"""

import pandas as pd
import numpy as np


def assert_no_lookahead(
    df: pd.DataFrame,
    date_col: str = "date",
    group_col=None,           # pass None for single-country (India) panel
    target_col: str = "crisis",
) -> None:
    """
    Checks that no feature column in df has a higher correlation with
    the *future* target than with the *current* target.

    This is a heuristic sanity check, not a formal proof.
    If it raises, your rolling features likely include current-period data.
    """
    feature_cols = [
        c for c in df.columns
        if c not in [date_col, group_col, target_col]
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    if target_col not in df.columns:
        return

    violations = []
    for col in feature_cols:
        current_corr = df[col].corr(df[target_col])
        if group_col and group_col in df.columns:
            future_target = df.groupby(group_col)[target_col].shift(-1)
        else:
            future_target = df[target_col].shift(-1)
        future_corr  = df[col].corr(future_target)
        if abs(future_corr) > abs(current_corr) + 0.15:
            violations.append((col, current_corr, future_corr))

    if violations:
        lines = "\n  ".join(
            f"{c}: current_corr={cc:.3f}, future_corr={fc:.3f}"
            for c, cc, fc in violations
        )
        raise AssertionError(
            f"Possible look-ahead bias detected in {len(violations)} feature(s):\n  {lines}"
        )


def temporal_cv_splits(
    df: pd.DataFrame,
    date_col: str = "year",
    n_splits: int = 5,
    min_train_years: int = 10,
):
    """
    Generator of (train_idx, test_idx) for walk-forward cross-validation.
    Each fold adds one year to the training window.
    """
    years = sorted(df[date_col].unique())
    if len(years) < min_train_years + n_splits:
        raise ValueError("Not enough years for the requested CV splits.")

    test_years = years[-(n_splits):]
    for i, test_year in enumerate(test_years):
        train_mask = df[date_col] < test_year
        test_mask  = df[date_col] == test_year
        yield df.index[train_mask].tolist(), df.index[test_mask].tolist()
