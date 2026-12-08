"""Evaluation and result files shared by every model.

Each run writes to <model folder>/results/<run name>/:
  metrics.json               accuracy, macro / weighted P-R-F1, per-class scores
  predictions.csv            item_id, text, gold, pred (+ raw LLM output when given)
  classification_report.txt  sklearn report
  confusion_matrix.csv       rows = gold, columns = predicted
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support)

from common.data import LABELS

INVALID = "INVALID"   # LLM answer that could not be mapped to a label (always counted as wrong)


def compute_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = list(y_true), list(y_pred)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    macro = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)
    return {
        "n": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": macro[0],
        "macro_recall": macro[1],
        "macro_f1": macro[2],
        "weighted_precision": weighted[0],
        "weighted_recall": weighted[1],
        "weighted_f1": weighted[2],
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
        "invalid_rate": sum(p_ == INVALID for p_ in y_pred) / max(len(y_pred), 1),
        "per_class": {lab: {"precision": p[i], "recall": r[i], "f1": f[i], "support": int(s[i])}
                      for i, lab in enumerate(LABELS)},
    }


def macro_f1(y_true, y_pred) -> float:
    return f1_score(list(y_true), list(y_pred), labels=LABELS, average="macro", zero_division=0)


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def save_results(out_dir: Path, df: pd.DataFrame, y_pred, extra: dict | None = None,
                 raw_outputs=None) -> dict:
    """Score predictions for `df` (columns item_id, text, label) and write the result files."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    y_true = df["label"].tolist()
    y_pred = list(y_pred)

    metrics = compute_metrics(y_true, y_pred)
    if extra:
        metrics = {**extra, **metrics}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=_jsonable))

    preds = pd.DataFrame({"item_id": df["item_id"], "text": df["text"], "gold": y_true, "pred": y_pred})
    if raw_outputs is not None:
        preds["raw_output"] = list(raw_outputs)
    preds["correct"] = preds["gold"] == preds["pred"]
    preds.to_csv(out_dir / "predictions.csv", index=False)

    report = classification_report(y_true, y_pred, labels=LABELS, zero_division=0, digits=3)
    (out_dir / "classification_report.txt").write_text(report)

    cm_labels = LABELS + ([INVALID] if INVALID in y_pred else [])
    cm = confusion_matrix(y_true, y_pred, labels=cm_labels)
    pd.DataFrame(cm, index=[f"gold_{l}" for l in cm_labels],
                 columns=[f"pred_{l}" for l in cm_labels]).to_csv(out_dir / "confusion_matrix.csv")

    print(f"[eval] {out_dir.name}: acc={metrics['accuracy']:.3f}  macro-F1={metrics['macro_f1']:.3f}  "
          f"weighted-F1={metrics['weighted_f1']:.3f}  (n={metrics['n']})")
    return metrics


def summarize_seeds(out_dir: Path, per_seed: list[dict], extra: dict | None = None) -> dict:
    """Mean and std of the headline metrics over several seeds (used by the fine-tuned models)."""
    keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "cohen_kappa"]
    summary = dict(extra or {})
    summary["n_seeds"] = len(per_seed)
    for k in keys:
        vals = np.array([m[k] for m in per_seed], dtype=float)
        summary[k] = float(vals.mean())
        summary[f"{k}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    summary["per_seed"] = [{k: m[k] for k in ["seed"] + keys if k in m} for m in per_seed]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "metrics.json").write_text(json.dumps(summary, indent=2, default=_jsonable))
    print(f"[eval] mean over {len(per_seed)} seeds: macro-F1={summary['macro_f1']:.3f} "
          f"+/- {summary['macro_f1_std']:.3f}, acc={summary['accuracy']:.3f} +/- {summary['accuracy_std']:.3f}")
    return summary
