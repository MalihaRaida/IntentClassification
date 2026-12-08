"""Loading the PR-grouped train/dev/test splits produced by analysis/split.py.

Every model uses the review comment text (`reviewer_comment`) as input and the gold
`label` as target. Splits are fixed, so all models are compared on the same items.
For the context ablation (common/context.py) a `context` column is added: "" for C0,
otherwise the reviewed code / thread / PR text for that item.
"""
from pathlib import Path

import pandas as pd

from common.context import build_context, check_setting

PROJECT_DIR = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_DIR / "analysis" / "outputs" / "splits"

TEXT_COL = "reviewer_comment"
LABEL_COL = "label"

# Same order as analysis/config.py; used as the label index for every model.
LABELS = ["RC", "SP", "RQ", "CN", "EX", "AK", "CR", "VF", "OB", "AT"]
LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}
ID2LABEL = {i: lab for lab, i in LABEL2ID.items()}


def load_split(name: str, splits_dir: Path = SPLITS_DIR, context: str = "C0") -> pd.DataFrame:
    """Return one split ("train", "dev" or "test") with columns item_id, text, context, label."""
    path = Path(splits_dir) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python analysis/run_all.py` first.")
    df = pd.read_csv(path)
    df = df.dropna(subset=[TEXT_COL, LABEL_COL])
    unknown = set(df[LABEL_COL]) - set(LABELS)
    if unknown:
        raise ValueError(f"{path.name} has labels outside the scheme: {sorted(unknown)}")
    item_ids = df["item_id"].to_numpy()
    return pd.DataFrame({
        "item_id": item_ids,
        "text": df[TEXT_COL].astype(str).str.strip().to_numpy(),
        "context": build_context(list(item_ids), context),
        "label": df[LABEL_COL].to_numpy(),
    })


def load_splits(splits_dir: Path = SPLITS_DIR, context: str = "C0") -> dict[str, pd.DataFrame]:
    context = check_setting(context)
    splits = {s: load_split(s, splits_dir, context) for s in ["train", "dev", "test"]}
    for s, df in splits.items():
        print(f"[data] {s:5s}: {len(df)} comments (context {context})")
    return splits
