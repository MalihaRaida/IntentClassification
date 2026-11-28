import json
import re
from pathlib import Path

import pandas as pd

import config


def _parse_label(raw) -> str | None:
    
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text.startswith("["):
        try:
            values = json.loads(text)
        except json.JSONDecodeError:
            values = re.findall(r"[A-Za-z]{2}", text)
    else:
        values = re.split(r"[,;|\s]+", text)
    codes = [str(v).strip().upper() for v in values if str(v).strip()]
    codes = [c for c in codes if c in config.LABEL_CODES]
    return codes[0] if codes else None


def _parse_confidence(raw) -> str | None:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    text = str(raw).strip().lower()
    for name in config.CONFIDENCE_WEIGHTS:
        if text == name.lower() or (text and name.lower().startswith(text)):
            return name
    return None


def load_annotations(path: Path | str = config.ANNOTATIONS_CSV) -> pd.DataFrame:

    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"No CSV files in {path}")
        df = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files], ignore_index=True)
        print(f"[data] read {len(df)} rows from {len(files)} file(s) in {path}: {[f.name for f in files]}")
    else:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = {"annotator_code", "item_id", "labels", "confidence"} - set(df.columns)
    if missing:
        raise ValueError(f"Annotation file is missing columns: {sorted(missing)}")

    df["annotator_code"] = df["annotator_code"].str.strip()
    df["item_id"] = pd.to_numeric(df["item_id"], errors="coerce")
    df["label"] = df["labels"].map(_parse_label)
    df["confidence"] = df["confidence"].map(_parse_confidence)

    total = len(df)
    df = df.dropna(subset=["item_id", "label"]).copy()
    dropped = total - len(df)
    if dropped:
        print(f"[data] dropped {dropped} row(s) with no valid item_id/label")

   
    valid_ids = set(pd.read_csv(config.ITEMS_CSV, usecols=["id"])["id"])
    stale = ~df["item_id"].isin(valid_ids)
    if stale.any():
        print(f"[data] dropped {int(stale.sum())} label(s) on retired item ids: "
              f"{sorted(df.loc[stale, 'item_id'].astype(int).unique().tolist())}")
        df = df[~stale].copy()

    df = df.drop_duplicates(subset=["annotator_code", "item_id"], keep="last")

    df["item_id"] = df["item_id"].astype(int)
    df["confidence"] = df["confidence"].fillna("Medium")  # unknown confidence -> neutral weight
    df["conf_weight"] = df["confidence"].map(config.CONFIDENCE_WEIGHTS)
    return df[["annotator_code", "item_id", "label", "confidence", "conf_weight"]].reset_index(drop=True)


def load_items(path: Path | str = config.ITEMS_CSV) -> pd.DataFrame:
    """Item metadata, with a `pr_group` key (repo#pr) used for grouped splits."""
    items = pd.read_csv(path)
    items = items.rename(columns={"id": "item_id"})
    items["pr_group"] = items["repo_name"].astype(str) + "#" + items["pr_number"].astype(str)
    return items


def label_matrix(ann: pd.DataFrame) -> pd.DataFrame:
   
    return ann.pivot(index="item_id", columns="annotator_code", values="label")
