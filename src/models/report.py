"""
Writes every number the project reports to ONE file (reports/metrics.json) and renders the README's results table
from it, so the README, the dashboard and the notebooks can never disagree about the results.

    python -m src.models.build      # re-runs the model and refreshes metrics.json, predictions and the README table
"""

from __future__ import annotations

import json
import platform
from datetime import date
from pathlib import Path

import pandas as pd
import sklearn
import xgboost

from src.models import ews

ROOT = Path(__file__).resolve().parents[2]
START, END = "<!-- METRICS:START -->", "<!-- METRICS:END -->"


def _plain(value):
    """Makes numpy numbers / timestamps JSON-friendly."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        return value.item()
    return value


def build_metrics(results: dict[str, ews.Result]) -> dict:
    return _plain({
        "generated": date.today().isoformat(),
        "primary_mode": "forecast",
        "environment": {
            "python": platform.python_version(),
            "xgboost": xgboost.__version__,
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
        },
        **{mode: result.metrics for mode, result in results.items()},
    })


def write_artifacts(results: dict[str, ews.Result], root: Path = ROOT) -> dict:
    """Saves the model, the metrics and the predictions. Returns the metrics dictionary."""
    metrics = build_metrics(results)
    primary = results["forecast"]

    (root / "reports").mkdir(exist_ok=True)
    (root / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    primary.model.save_model(str(root / "reports" / "xgboost_india_ews.json"))

    frame = primary.frame[["date", "crisis", "episode_name", "crisis_prob", "prediction_kind"]].copy()
    if "nowcast" in results:
        frame["crisis_prob_nowcast"] = results["nowcast"].frame["crisis_prob"].to_numpy()
    out = root / "data" / "processed"
    frame.to_csv(out / "india_full_predictions.csv", index=False)
    frame[frame["prediction_kind"] == "test"].to_csv(out / "india_test_predictions.csv", index=False)
    return metrics


# --------------------------------------------------------------------------------------------------------------------
def _num(x, digits=2):
    return "n/a" if x is None else f"{x:.{digits}f}"


def _range(ci, digits=2):
    return "n/a" if not ci else f"{ci[0]:.{digits}f} to {ci[1]:.{digits}f}"


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.0f}%"


def readme_block(metrics: dict) -> str:
    """The results section of the README, generated from metrics.json."""
    f, n = metrics["forecast"], metrics["nowcast"]
    ft, nt, base = f["test"], n["test"], f["baselines"]["persistence_test"]
    d = f["data"]
    lines = [
        START,
        f"_Generated from `reports/metrics.json` on {metrics['generated']} by `python -m src.models.build`. Do not edit by hand._",
        "",
        f"**Test period {d['test_first_month']} to {d['test_last_month']}** ({d['test_months']} months, {d['test_crisis_months']} of them "
        f"crisis months: one episode, 2022). The number of trees and the alert threshold were chosen on training-period "
        f"validation episodes only; the test years were scored once.",
        "",
        "| | AUC-ROC (95% range) | AUC-PR (random = {:.2f}) | Precision | Recall | Months flagged |".format(ft["prevalence"]),
        "|---|---|---|---|---|---|",
        f"| **Forecast**: month t from data known by end of t-1 | **{_num(ft['auc_roc'])}** ({_range(ft['ci95']['auc_roc'])}) | "
        f"{_num(ft['auc_pr'])} ({_range(ft['ci95']['auc_pr'])}) | {_pct(ft['precision'])} | {_pct(ft['recall'])} | "
        f"{ft['flagged_months']} of {ft['months']} |",
        f"| Nowcast: may also read month t's own rupee move | {_num(nt['auc_roc'])} ({_range(nt['ci95']['auc_roc'])}) | "
        f"{_num(nt['auc_pr'])} ({_range(nt['ci95']['auc_pr'])}) | {_pct(nt['precision'])} | {_pct(nt['recall'])} | "
        f"{nt['flagged_months']} of {nt['months']} |",
        f"| Baseline, no model: \"crisis if last month was\" | {_num(base['auc_roc'])} | {_num(base['auc_pr'])} | "
        f"{_pct(base['precision'])} | {_pct(base['recall'])} | {base['flagged_months']} of {base['months']} |",
        "",
        f"The forecast is **modest**: its AUC-ROC range ({_range(ft['ci95']['auc_roc'])}) includes 0.5, and it flags "
        f"{ft['flagged_months']} of {ft['months']} test months at a threshold of {f['selection']['threshold']:.3f}, "
        f"so {ft['fp']} of those alerts were false alarms. The \"same as last month\" rule beats it because crisis months "
        f"come in runs; the model's value, if any, is that it raised its probability before episodes began:",
        "",
        "| Episode | Evaluated | Crisis months flagged | First alert | Lead before start |",
        "|---|---|---|---|---|",
    ]
    for e in f["episodes"]:
        lead = e["lead_months"]
        plural = lambda k: "month" if k == 1 else "months"
        lead_txt = "no alert" if lead is None else (f"{lead} {plural(lead)} before" if lead > 0 else ("same month" if lead == 0 else f"{-lead} {plural(-lead)} after"))
        kind = "test (2022)" if e["evaluated_as"] == "test" else "held-out validation"
        lines.append(f"| {e['name']} ({e['start']} to {e['end']}) | {kind} | {e['flagged_months']} of {e['months']} | {e['first_alert'] or '-'} | {lead_txt} |")
    lines += [
        "",
        f"Validation (3 held-out episodes inside the training years): forecast AUC-ROC {_num(f['validation_out_of_fold']['auc_roc'])}, "
        f"AUC-PR {_num(f['validation_out_of_fold']['auc_pr'])} (random = {f['validation_out_of_fold']['prevalence']:.2f}). "
        f"Features used: {len(d['features'])}. Months before {d['train_first_month']} are excluded (too little history for the rolling features).",
        "",
        "Features that move the forecast most (mean absolute SHAP value over the test months): "
        + ", ".join(f"`{t['feature']}`" for t in f["top_shap_features_test"][:5]) + ".",
        END,
    ]
    return "\n".join(lines)


def update_readme(path: Path, metrics: dict) -> bool:
    """Replaces the generated block in the README. Returns True when the file changed."""
    text = path.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise ValueError(f"{path} has no {START} ... {END} block to update")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    new = head + readme_block(metrics) + tail
    changed = new != text
    if changed:
        path.write_text(new, encoding="utf-8")
    return changed


def readme_is_current(path: Path, metrics: dict) -> bool:
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    return readme_block(metrics) in text
