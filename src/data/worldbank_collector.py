"""
Fetches data from the World Bank Indicators API.
Docs: https://datahelpdesk.worldbank.org/knowledgebase/articles/898590
"""

import requests
import pandas as pd
from typing import List

WB_BASE = "https://api.worldbank.org/v2"


def fetch_worldbank_data(
    countries: List[str],
    indicators: List[str],
    start: int,
    end: int,
    per_page: int = 1000,
) -> pd.DataFrame:
    """
    Returns a wide-format DataFrame: country_iso2, year, <indicator_columns>.
    Uses the World Bank v2 JSON API.
    """
    all_frames = []

    for indicator in indicators:
        iso_string = ";".join(countries)
        url = (
            f"{WB_BASE}/country/{iso_string}/indicator/{indicator}"
            f"?date={start}:{end}&format=json&per_page={per_page}"
        )
        try:
            rows = _paginate(url)
            if not rows:
                continue
            df_ind = pd.DataFrame([
                {
                    "country_iso2": r["countryiso3code"][:2] if r.get("countryiso3code") else r["country"]["id"],
                    "year":         int(r["date"]),
                    indicator:      r["value"],
                }
                for r in rows if r.get("value") is not None
            ])
            all_frames.append(df_ind)
        except Exception as exc:
            print(f"World Bank fetch failed — {indicator}: {exc}")

    if not all_frames:
        return pd.DataFrame()

    df = all_frames[0]
    for frame in all_frames[1:]:
        df = df.merge(frame, on=["country_iso2", "year"], how="outer")

    return df.sort_values(["country_iso2", "year"]).reset_index(drop=True)


def _paginate(url: str, timeout: int = 30) -> list:
    rows, page = [], 1
    while True:
        resp = requests.get(f"{url}&page={page}", timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        if len(data) < 2 or not data[1]:
            break
        rows.extend(data[1])
        total_pages = data[0].get("pages", 1)
        if page >= total_pages:
            break
        page += 1
    return rows
