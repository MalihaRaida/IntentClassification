
import argparse

import pandas as pd

import config
import data_io
import resolve


def apply_adjudications(resolved: pd.DataFrame) -> pd.DataFrame:
    resolved = resolved.copy()
    if not config.ADJUDICATIONS_CSV.exists():
        return resolved
    adj = pd.read_csv(config.ADJUDICATIONS_CSV, dtype={"label": str})
    adj = adj.dropna(subset=["label"])
    adj["label"] = adj["label"].str.strip().str.upper()
    bad = adj[~adj["label"].isin(config.LABEL_CODES)]
    if len(bad):
        raise ValueError(f"Unknown labels in {config.ADJUDICATIONS_CSV}: {bad['label'].unique().tolist()}")
    decisions = adj.set_index("item_id")["label"]
    mask = resolved["item_id"].isin(decisions.index)
    resolved.loc[mask, "label"] = resolved.loc[mask, "item_id"].map(decisions)
    resolved.loc[mask, "method"] = "adjudicated"
    print(f"[gold] applied {int(mask.sum())} manual adjudication(s)")
    return resolved


def build_gold(annotations_path=config.ANNOTATIONS_CSV, items_path=config.ITEMS_CSV) -> pd.DataFrame:
    ann = data_io.load_annotations(annotations_path)
    resolved = apply_adjudications(resolve.resolve(ann))

    pending = resolved[resolved["label"].isna()]
    if len(pending):
        print(f"[gold] {len(pending)} item(s) still unresolved and excluded: {pending['item_id'].tolist()}")

    gold = resolved.dropna(subset=["label"])
    items = data_io.load_items(items_path)
    keep = ["item_id", "repo_name", "pr_number", "pr_group", "reviewer_comment"]
    gold = gold.merge(items[[c for c in keep if c in items.columns]], on="item_id", how="left")

    missing_meta = gold["pr_group"].isna().sum()
    if missing_meta:
        print(f"[gold] warning: {missing_meta} item(s) not found in {items_path}")

    gold["label_name"] = gold["label"].map(config.LABEL_NAMES)
    cols = ["item_id", "label", "label_name", "method", "n_annotators", "annotations",
            "repo_name", "pr_number", "pr_group", "reviewer_comment"]
    return gold[[c for c in cols if c in gold.columns]].sort_values("item_id").reset_index(drop=True)


def run(annotations_path=config.ANNOTATIONS_CSV, items_path=config.ITEMS_CSV) -> pd.DataFrame:
    out_dir = config.ensure_output_dir()
    gold = build_gold(annotations_path, items_path)
    path = out_dir / "gold_standard.csv"
    gold.to_csv(path, index=False)
    print(f"\n=== Gold standard: {len(gold)} items ===")
    print(gold["method"].value_counts().to_string())
    print(f"\n[gold] wrote {path}")
    return gold


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", default=config.ANNOTATIONS_CSV)
    p.add_argument("--items", default=config.ITEMS_CSV)
    a = p.parse_args()
    run(a.annotations, a.items)
