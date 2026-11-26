"""
Feature engineering for India currency crisis early warning system.
All rolling features use .shift(1) before .rolling() — no look-ahead bias.
Designed for monthly frequency (annual World Bank series are forward-filled into monthly panel).
"""

import pandas as pd
import numpy as np
from typing import List


class FeatureEngineer:
    def __init__(self, windows: List[int] = None):
        # Windows in months: 6m, 12m, 24m, 36m
        self.windows = windows or [6, 12, 24, 36]

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values("date").copy()
        df = self._add_features(df)
        return df.reset_index(drop=True)

    def _add_features(self, g: pd.DataFrame) -> pd.DataFrame:

        # --- Exchange rate features ---
        if "inr_usd" in g.columns:
            # Log return of INR/USD (positive = depreciation)
            g["inr_log_return"]  = np.log(g["inr_usd"] / g["inr_usd"].shift(1))
            g["inr_depreciation"] = g["inr_log_return"] * 100

            # Depreciation acceleration
            g["inr_accel"] = g["inr_depreciation"].diff()

            # Deviation from rolling trend (REER proxy)
            for w in self.windows:
                shifted = g["inr_usd"].shift(1)
                trend   = shifted.rolling(w, min_periods=w // 2).mean()
                g[f"inr_deviation_{w}m"] = ((g["inr_usd"] - trend) / trend) * 100

        # --- Inflation features ---
        if "india_cpi" in g.columns:
            g["inflation_mom"] = g["india_cpi"].pct_change() * 100
            g["inflation_yoy"] = g["india_cpi"].pct_change(12) * 100
            g["inflation_accel"] = g["inflation_yoy"].diff()

            for w in self.windows:
                shifted = g["inflation_yoy"].shift(1)
                g[f"inflation_mean_{w}m"] = shifted.rolling(w, min_periods=w // 2).mean()
                g[f"inflation_std_{w}m"]  = shifted.rolling(w, min_periods=w // 2).std()

        # --- Forex reserves ---
        if "fx_reserves" in g.columns:
            for w in [6, 12, 24]:
                shifted = g["fx_reserves"].shift(1)
                g[f"reserves_chg_{w}m"] = shifted.pct_change(periods=w) * 100

            # Reserve depletion speed (negative = falling fast)
            g["reserve_depletion_3m"] = g["fx_reserves"].shift(1).pct_change(3) * 100

        # --- External pressure: DXY and Fed Funds ---
        if "dxy" in g.columns:
            g["dxy_change_3m"]  = g["dxy"].shift(1).pct_change(3) * 100
            g["dxy_change_12m"] = g["dxy"].shift(1).pct_change(12) * 100

        if "fed_funds" in g.columns:
            g["fed_change_6m"]  = g["fed_funds"].shift(1).diff(6)
            g["fed_change_12m"] = g["fed_funds"].shift(1).diff(12)

        # --- Money supply vs GDP gap (annual series forward-filled into monthly) ---
        if "broad_money" in g.columns and "gdp_growth" in g.columns:
            # broad_money is % of GDP; use YoY change as growth proxy
            g["money_growth"] = g["broad_money"].shift(1).pct_change(12) * 100
            g["money_gdp_gap"] = g["money_growth"] - g["gdp_growth"].shift(1)

        # --- Current account deterioration ---
        if "current_acct" in g.columns:
            g["ca_deterioration_2y"] = g["current_acct"].shift(1).diff(24)

        # --- External debt pressure ---
        if "ext_debt" in g.columns:
            g["ext_debt_chg_2y"] = g["ext_debt"].shift(1).diff(24)

        return g
