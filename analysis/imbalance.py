
import argparse

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

import config


def imbalance_report(gold: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    counts = gold["label"].value_counts().reindex(config.LABEL_CODES, fill_value=0)
    present = counts[counts > 0]
    total = int(counts.sum())

    p = present / total
    entropy = float(-(p * np.log(p)).sum())
    norm_entropy = entropy / np.log(len(present)) if len(present) > 1 else 0.0
    ratio = present.max() / present.min() if len(present) else float("nan")

    weights = compute_class_weight("balanced", classes=present.index.to_numpy(), y=gold["label"].to_numpy())
    weight_map = dict(zip(present.index, weights))

    table = pd.DataFrame({
        "label": counts.index,
        "name": [config.LABEL_NAMES[c] for c in counts.index],
        "count": counts.values,
        "share": (counts.values / total).round(3) if total else 0,
    })
    table["status"] = np.where(table["count"] == 0, "EMPTY",
                       np.where(table["share"] < config.MINORITY_SHARE, "minority",
                       np.where(table["count"] == present.max(), "majority", "ok")))
    table["balanced_class_weight"] = table["label"].map(weight_map).round(3)

    summary = {
        "total_items": total,
        "classes_present": int(len(present)),
        "classes_empty": [c for c in config.LABEL_CODES if counts[c] == 0],
        "majority_class": present.idxmax() if len(present) else None,
        "minority_class": present.idxmin() if len(present) else None,
        "imbalance_ratio": round(float(ratio), 2),
        "normalized_entropy": round(norm_entropy, 3),
        "is_imbalanced": bool(ratio > config.IMBALANCE_RATIO_WARN),
    }
    return summary, table.sort_values("count", ascending=False).reset_index(drop=True)


def run(gold_path=None) -> dict:
    out_dir = config.ensure_output_dir()
    gold = pd.read_csv(gold_path or out_dir / "gold_standard.csv")
    summary, table = imbalance_report(gold)

    print("\n=== Class imbalance ===")
    for k, v in summary.items():
        print(f"  {k:20s} {v}")
    print()
    print(table.to_string(index=False))
    if summary["is_imbalanced"]:
        print(f"\nDataset is imbalanced (ratio {summary['imbalance_ratio']} > {config.IMBALANCE_RATIO_WARN}). "
              "Consider class weights, macro-F1 for evaluation, or merging/augmenting rare classes.")
    small = table[(table["count"] > 0) & (table["count"] < 3)]
    if len(small):
        print(f"Classes with fewer than 3 items cannot appear in all of train/dev/test: {small['label'].tolist()}")

    table.to_csv(out_dir / "class_imbalance.csv", index=False)
    pd.Series(summary).to_json(out_dir / "class_imbalance_summary.json", indent=2)
    print(f"\n[imbalance] wrote class_imbalance.csv/_summary.json to {out_dir}")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gold", default=None, help="defaults to outputs/gold_standard.csv")
    run(p.parse_args().gold)
