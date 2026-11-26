"""The README and the dashboard must report the numbers in reports/metrics.json, never stale ones."""

import json
import re
from pathlib import Path

from src.models import report

ROOT = Path(__file__).resolve().parents[1]
METRICS = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))


def test_readme_results_block_matches_metrics_json():
    assert report.readme_is_current(ROOT / "README.md", METRICS), "run: python -m src.models.build"


def test_dashboard_reads_numbers_from_metrics_json_not_literals():
    source = (ROOT / "dashboard" / "app.py").read_text(encoding="utf-8")
    assert "metrics.json" in source
    for stale in ("0.780", "0.404", "AUC-ROC 0.78"):
        assert stale not in source


def test_saved_predictions_agree_with_metrics():
    import pandas as pd
    frame = pd.read_csv(ROOT / "data" / "processed" / "india_full_predictions.csv")
    assert int((frame["prediction_kind"] == "test").sum()) == METRICS["forecast"]["test"]["months"]


def test_no_api_key_in_tracked_text_files():
    key_pattern = re.compile(r"FRED_API_KEY\s*=\s*[0-9a-f]{32}")
    for path in ROOT.rglob("*"):
        if path.suffix in {".py", ".md", ".txt", ".ipynb", ".json", ".bat", ".example"} or path.name == ".env.example":
            if ".git" in path.parts or ".pytest_cache" in path.parts:
                continue
            assert not key_pattern.search(path.read_text(encoding="utf-8", errors="ignore")), path
