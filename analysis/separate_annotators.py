
import argparse
from pathlib import Path

import pandas as pd

import config

COMBINED_CSV = config.PROJECT_DIR / "Intent annotation Labels.csv"


def run(combined=COMBINED_CSV, out_dir=config.ANNOTATIONS_CSV) -> None:
    out_dir = Path(out_dir)
    df = pd.read_csv(combined, dtype=str, keep_default_na=False)
    ids = pd.to_numeric(df["item_id"], errors="coerce")
    valid = set(pd.read_csv(config.ITEMS_CSV, usecols=["id"])["id"])
    stale = ~ids.isin(valid)
    if stale.any():
        print(f"[separate] dropped {int(stale.sum())} row(s) on retired item ids")
    df = df[~stale].assign(_id=ids[~stale])
    df = df.drop_duplicates(subset=["annotator_code", "_id"], keep="last").sort_values(["annotator_code", "_id"])

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.csv"):
        old.unlink()
    for code, group in df.groupby("annotator_code"):
        name = group["annotator_name"].iloc[0].strip() or "annotator"
        path = out_dir / f"{name}_{code}.csv"
        group.drop(columns="_id").to_csv(path, index=False)
        print(f"[separate] {path.name}: {len(group)} items")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--combined", default=COMBINED_CSV)
    p.add_argument("--out-dir", default=config.ANNOTATIONS_CSV)
    a = p.parse_args()
    run(a.combined, a.out_dir)
