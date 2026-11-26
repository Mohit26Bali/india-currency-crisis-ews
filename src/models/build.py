"""
Re-runs the whole model and refreshes every output that depends on it.

    python -m src.models.build

Reads data/processed/india_panel_features.csv (made by notebook 02) and writes reports/metrics.json,
reports/xgboost_india_ews.json, data/processed/india_full_predictions.csv, india_test_predictions.csv, and the
generated results block in README.md.
"""

from __future__ import annotations

import warnings

import pandas as pd

from src.models import ews, report


def main() -> dict:
    warnings.filterwarnings("ignore")
    panel = pd.read_csv(report.ROOT / "data" / "processed" / "india_panel_features.csv", parse_dates=["date"])
    results = {mode: ews.run(panel, mode=mode) for mode in ews.MODES}
    metrics = report.write_artifacts(results)
    changed = report.update_readme(report.ROOT / "README.md", metrics)
    forecast = metrics["forecast"]["test"]
    print(f"Forecast test AUC-ROC {forecast['auc_roc']:.3f}, AUC-PR {forecast['auc_pr']:.3f}; "
          f"README {'updated' if changed else 'already up to date'}.")
    return metrics


if __name__ == "__main__":
    main()
