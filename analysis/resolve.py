"""
Rules, applied in order for each item:
  1. single        - only one annotator labelled it -> take that label
  2. unanimous     - all annotators gave the same label
  3. majority      - one label has a strict majority of votes (e.g. 2 of 3)
  4. confidence    - otherwise sum confidence weights (High=3, Medium=2, Low=1) per label;
                     the label with the strictly highest total wins
  5. unresolved    - still tied -> written to adjudication_needed.csv for a human decision
"""
import argparse

import pandas as pd

import config
import data_io


def resolve_item(group: pd.DataFrame) -> dict:
    votes = group["label"].value_counts()
    n = len(group)
    record = {
        "n_annotators": n,
        "annotations": "; ".join(f"{r.annotator_code}={r.label}({r.confidence})" for r in group.itertuples()),
    }

    if n == 1:
        return {**record, "label": group["label"].iloc[0], "method": "single"}
    if len(votes) == 1:
        return {**record, "label": votes.index[0], "method": "unanimous"}
    if votes.iloc[0] > n / 2:
        return {**record, "label": votes.index[0], "method": "majority"}

    weights = group.groupby("label")["conf_weight"].sum().sort_values(ascending=False)
    if len(weights) == 1 or weights.iloc[0] > weights.iloc[1]:
        return {**record, "label": weights.index[0], "method": "confidence"}

    tied = sorted(weights[weights == weights.iloc[0]].index)
    return {**record, "label": None, "method": "unresolved", "tied_labels": ",".join(tied)}


def resolve(ann: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for item_id, group in ann.groupby("item_id"):
        rows.append({"item_id": item_id, **resolve_item(group)})
    out = pd.DataFrame(rows)
    if "tied_labels" not in out:
        out["tied_labels"] = None
    return out


def run(annotations_path=config.ANNOTATIONS_CSV) -> pd.DataFrame:
    out_dir = config.ensure_output_dir()
    ann = data_io.load_annotations(annotations_path)
    resolved = resolve(ann)

    print("\n=== Resolution methods ===")
    print(resolved["method"].value_counts().to_string())

    resolved.to_csv(out_dir / "resolved_labels.csv", index=False)
    unresolved = resolved[resolved["method"] == "unresolved"]
    adj_path = out_dir / "adjudication_needed.csv"
    unresolved[["item_id", "annotations", "tied_labels"]].assign(label="").to_csv(adj_path, index=False)
    if len(unresolved):
        print(f"\n{len(unresolved)} item(s) need a human decision: fill the `label` column of\n"
              f"  {adj_path}\nand save it as\n  {config.ADJUDICATIONS_CSV}\nthen re-run gold.py.")
    print(f"\n[resolve] wrote {out_dir / 'resolved_labels.csv'}")
    return resolved


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--annotations", default=config.ANNOTATIONS_CSV)
    run(p.parse_args().annotations)
