"""
Fetches data from FRED (Federal Reserve Economic Data).
Requires FRED_API_KEY in environment (get one free at https://fred.stlouisfed.org/docs/api/api_key.html).
"""

import os
import requests
import pandas as pd
from typing import List

FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"


def fetch_fred_data(
    series: List[str],
    start: str,
    end: str,
    frequency: str = "a",    # a = annual, m = monthly, q = quarterly
) -> pd.DataFrame:
    """
    Returns a wide-format DataFrame: year, <series_columns>.
    Aggregates to annual by taking the mean within each year.
    """
    api_key = os.environ.get("FRED_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "FRED_API_KEY not set. Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html "
            "and add it to your .env file."
        )

    frames = []
    for s in series:
        url = (
            f"{FRED_BASE}?series_id={s}&observation_start={start}"
            f"&observation_end={end}&frequency={frequency}"
            f"&aggregation_method=avg&file_type=json&api_key={api_key}"
        )
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            obs = resp.json().get("observations", [])
            df_s = pd.DataFrame([
                {"year": int(o["date"][:4]), s: float(o["value"])}
                for o in obs if o["value"] != "."
            ])
            if not df_s.empty:
                df_s = df_s.groupby("year")[s].mean().reset_index()
            frames.append(df_s)
        except Exception as exc:
            print(f"FRED fetch failed — {s}: {exc}")

    if not frames:
        return pd.DataFrame()

    df = frames[0]
    for frame in frames[1:]:
        df = df.merge(frame, on="year", how="outer")

    return df.sort_values("year").reset_index(drop=True)
