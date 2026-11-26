import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def panel():
    """The real engineered panel (made by notebook 02)."""
    return pd.read_csv(ROOT / "data" / "processed" / "india_panel_features.csv", parse_dates=["date"])
