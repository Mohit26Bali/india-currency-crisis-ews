"""
Fetches India macro data from FRED and World Bank.
No API key needed for World Bank. FRED key must be set in .env as FRED_API_KEY.
"""

import os
import time
import requests
import pandas as pd

FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"
WB_BASE   = "https://api.worldbank.org/v2"

INDIA_FRED_SERIES = {
    "inr_usd":   "DEXINUS",          # INR per USD (monthly)
    "india_cpi": "CPALTT01INM657N",  # CPI all items (monthly, index)
    "fed_funds": "FEDFUNDS",         # US Federal Funds Rate (monthly)
    "dxy":       "DTWEXBGS",         # Trade-weighted USD index (monthly)
}

INDIA_WB_INDICATORS = {
    "gdp_growth":   "NY.GDP.MKTP.KD.ZG",  # GDP growth (annual %)
    "current_acct": "BN.CAB.XOKA.GD.ZS",  # Current account balance (% GDP)
    "ext_debt":     "DT.DOD.DECT.GN.ZS",  # External debt (% GNI)
    "broad_money":  "FM.LBL.BMNY.GD.ZS",  # Broad money (% GDP)
    "fx_reserves":  "FI.RES.TOTL.CD",     # Total reserves (current USD)
    "inflation_wb": "FP.CPI.TOTL.ZG",     # CPI inflation (annual %)
}


def fetch_india_monthly(start: str = "1991-01-01", end: str = "2023-12-31") -> pd.DataFrame:
    """Returns monthly India data from FRED: inr_usd, india_cpi, fed_funds, dxy."""
    api_key = os.environ.get("FRED_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "FRED_API_KEY not set. Add it to your .env file. "
            "Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html"
        )

    frames = {}
    for col, series_id in INDIA_FRED_SERIES.items():
        url = (
            f"{FRED_BASE}?series_id={series_id}"
            f"&observation_start={start}&observation_end={end}"
            f"&frequency=m&aggregation_method=avg"
            f"&file_type=json&api_key={api_key}"
        )
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            obs = resp.json().get("observations", [])
            df_s = pd.DataFrame([
                {"date": o["date"], col: float(o["value"])}
                for o in obs if o["value"] != "."
            ])
            df_s["date"] = pd.to_datetime(df_s["date"])
            frames[col] = df_s.set_index("date")[col]
        except Exception as exc:
            print(f"FRED fetch failed — {series_id}: {exc}")
        time.sleep(0.5)

    if not frames:
        return pd.DataFrame()

    df = pd.DataFrame(frames).reset_index()
    df.columns = ["date"] + list(frames.keys())
    return df.sort_values("date").reset_index(drop=True)


def fetch_india_annual(start: int = 1991, end: int = 2023) -> pd.DataFrame:
    """Returns annual India data from World Bank."""
    frames = {}
    for col, indicator in INDIA_WB_INDICATORS.items():
        url = (
            f"{WB_BASE}/country/IN/indicator/{indicator}"
            f"?date={start}:{end}&format=json&per_page=500"
        )
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            if len(data) < 2 or not data[1]:
                continue
            df_i = pd.DataFrame([
                {"year": int(r["date"]), col: r["value"]}
                for r in data[1] if r.get("value") is not None
            ])
            frames[col] = df_i.set_index("year")[col]
        except Exception as exc:
            print(f"World Bank fetch failed — {indicator}: {exc}")

    if not frames:
        return pd.DataFrame()

    df = pd.DataFrame(frames).reset_index()
    df.columns = ["year"] + list(frames.keys())
    return df.sort_values("year").reset_index(drop=True)
