"""
Fetches data from the IMF International Financial Statistics (IFS) API.
Docs: https://datahelp.imf.org/knowledgebase/articles/667681-using-json-restful-web-service
"""

import time
import requests
import pandas as pd
from typing import List

IMF_BASE = "http://dataservices.imf.org/REST/SDMX_JSON.svc"


def fetch_imf_data(
    countries: List[str],
    indicators: List[str],
    start: int,
    end: int,
    freq: str = "A",          # A = Annual, M = Monthly
    pause: float = 1.5,       # seconds between requests (be polite to the API)
) -> pd.DataFrame:
    """
    Returns a long-format DataFrame: country_iso2, year, indicator, value.
    Retries once on HTTP errors.
    """
    records = []

    for country in countries:
        for indicator in indicators:
            key = f"IFS/{freq}.{country}.{indicator}"
            url = f"{IMF_BASE}/CompactData/{key}?startPeriod={start}&endPeriod={end}"
            try:
                resp = _get_with_retry(url)
                series = (
                    resp.get("CompactData", {})
                        .get("DataSet", {})
                        .get("Series", {})
                )
                if not series:
                    continue
                obs_list = series.get("Obs", [])
                if isinstance(obs_list, dict):
                    obs_list = [obs_list]
                for obs in obs_list:
                    records.append({
                        "country_iso2": country,
                        "year":         int(obs.get("@TIME_PERIOD", 0)),
                        "indicator":    indicator,
                        "value":        float(obs.get("@OBS_VALUE", float("nan"))),
                    })
            except Exception as exc:
                print(f"IMF fetch failed — {country} {indicator}: {exc}")
            time.sleep(pause)

    df = pd.DataFrame(records)
    if df.empty:
        return df

    # Pivot to wide format: one column per indicator
    df = df.pivot_table(
        index=["country_iso2", "year"],
        columns="indicator",
        values="value",
        aggfunc="first",
    ).reset_index()
    df.columns.name = None
    return df


def _get_with_retry(url: str, retries: int = 2, timeout: int = 30) -> dict:
    for attempt in range(retries):
        resp = requests.get(url, timeout=timeout)
        if resp.status_code == 200:
            return resp.json()
        time.sleep(2 ** attempt)
    resp.raise_for_status()
