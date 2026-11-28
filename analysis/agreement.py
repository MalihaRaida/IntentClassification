import argparse

import numpy as np
import pandas as pd

import config
import data_io


def interpret_kappa(k: float) -> str:
    """Landis & Koch (1977) bands."""
    if pd.isna(k):
        return "n/a"
    if k < 0:
        return "poor"
    if k <= 0.20:
        return "slight"
    if k <= 0.40:
        return "fair"
    if k <= 0.60:
        return "moderate"
    if k <= 0.80:
        return "substantial"
    return "almost perfect"


def count_table(ann: pd.DataFrame) -> pd.DataFrame:
    table = pd.crosstab(ann["item_id"], ann["label"]).reindex(columns=config.LABEL_CODES, fill_value=0)
    return table[table.sum(axis=1) >= 2]


def fleiss_kappa(table: pd.DataFrame | np.ndarray) -> dict:
    counts = np.asarray(table, dtype=float)
    n_i = counts.sum(axis=1)                      # ratings per item
    N = counts.shape[0]
    if N == 0:
        return {"kappa": float("nan"), "P_bar": float("nan"), "P_e": float("nan"), "per_category": np.full(counts.shape[1], np.nan)}

    # Observed agreement per item: share of agreeing rater pairs
    P_i = (counts * (counts - 1)).sum(axis=1) / (n_i * (n_i - 1))
    P_bar = P_i.mean()

    # Expected agreement from the pooled share of each category
    p_j = counts.sum(axis=0) / n_i.sum()
    P_e = (p_j ** 2).sum()
    kappa = (P_bar - P_e) / (1 - P_e) if P_e < 1 else float("nan")

    # Per-category kappa: 1 - observed disagreement / expected disagreement for category j
    disagree_j = (counts * (n_i[:, None] - counts) / (n_i * (n_i - 1))[:, None]).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_cat = 1 - disagree_j / (N * p_j * (1 - p_j))
    per_cat[p_j == 0] = np.nan
    return {"kappa": float(kappa), "P_bar": float(P_bar), "P_e": float(P_e), "per_category": per_cat}


def run(annotations_path=config.ANNOTATIONS_CSV) -> dict:
    out_dir = config.ensure_output_dir()
    ann = data_io.load_annotations(annotations_path)

    print("\n=== Annotations per annotator ===")
    print(ann.groupby("annotator_code").agg(items=("item_id", "nunique")).to_string())

    ratings_per_item = ann.groupby("item_id").size()
    print("\n=== Items by number of annotators ===")
    print(ratings_per_item.value_counts().sort_index().rename_axis("annotators").rename("items").to_string())

    table = count_table(ann)
    result = fleiss_kappa(table)
    n_items = len(table)
    equal_n = table.sum(axis=1).nunique() == 1

    summary = {
        "n_annotators": int(ann["annotator_code"].nunique()),
        "n_items_used": n_items,
        "n_items_single_label_excluded": int((ratings_per_item < 2).sum()),
        "equal_ratings_per_item": bool(equal_n),
        "observed_agreement": round(result["P_bar"], 3),
        "expected_agreement": round(result["P_e"], 3),
        "fleiss_kappa": round(result["kappa"], 3),
        "interpretation": interpret_kappa(result["kappa"]),
    }
    print("\n=== Fleiss' kappa ===")
    for k, v in summary.items():
        print(f"  {k:30s} {v}")
    if not equal_n:
        print("  note: items have different numbers of annotators; used the unequal-raters extension of Fleiss' kappa")

    totals = table.sum(axis=0)
    per_cat = pd.DataFrame({
        "label": config.LABEL_CODES,
        "name": [config.LABEL_NAMES[c] for c in config.LABEL_CODES],
        "times_used": totals.values.astype(int),
        "fleiss_kappa": np.round(result["per_category"], 3),
    })
    per_cat["interpretation"] = per_cat["fleiss_kappa"].map(interpret_kappa)
    per_cat = per_cat.sort_values("fleiss_kappa", na_position="last")
    print("\n=== Fleiss' kappa per category (low = label used inconsistently) ===")
    print(per_cat.to_string(index=False))

    pd.Series(summary).to_json(out_dir / "agreement_fleiss_kappa.json", indent=2)
    per_cat.to_csv(out_dir / "agreement_per_category.csv", index=False)
    table.to_csv(out_dir / "agreement_count_table.csv")
    print(f"\n[agreement] wrote results to {out_dir}")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--annotations", default=config.ANNOTATIONS_CSV)
    run(p.parse_args().annotations)
