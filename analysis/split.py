import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config


def _label_dist(labels: pd.Series, classes) -> np.ndarray:
    return labels.value_counts(normalize=True).reindex(classes, fill_value=0).to_numpy()


def _carve(df: pd.DataFrame, frac: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split `df` into (rest, held_out) with held_out ~= frac of df, grouped by PR."""
    n_groups = df["pr_group"].nunique()
    n_splits = int(min(max(2, round(1 / frac)), n_groups))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    classes = sorted(df["label"].unique())
    overall = _label_dist(df["label"], classes)
    target = frac * len(df)

    best, best_score = None, np.inf
    with warnings.catch_warnings():
        # Rare classes have fewer members than folds; expected with ~150 items.
        warnings.filterwarnings("ignore", message="The least populated class")
        folds = list(sgkf.split(df, df["label"], groups=df["pr_group"]))
    for rest_idx, held_idx in folds:
        held = df.iloc[held_idx]
        size_err = abs(len(held) - target) / max(target, 1)
        dist_err = np.abs(_label_dist(held["label"], classes) - overall).sum()
        score = size_err + dist_err
        if score < best_score:
            best, best_score = (rest_idx, held_idx), score
    rest_idx, held_idx = best
    return df.iloc[rest_idx], df.iloc[held_idx]


def make_splits(gold: pd.DataFrame, fractions=config.SPLIT_FRACTIONS, seed=config.RANDOM_SEED) -> pd.DataFrame:
    gold = gold.copy()
    # Items with no PR metadata become their own group so they are still split.
    gold["pr_group"] = gold["pr_group"].fillna("item#" + gold["item_id"].astype(str))

    total = sum(fractions.values())
    test_frac = fractions["test"] / total
    dev_frac = fractions["dev"] / total

    rest, test = _carve(gold, test_frac, seed)
    train, dev = _carve(rest, dev_frac / (1 - test_frac), seed)

    gold["split"] = None
    gold.loc[train.index, "split"] = "train"
    gold.loc[dev.index, "split"] = "dev"
    gold.loc[test.index, "split"] = "test"
    return gold


def check_no_leakage(df: pd.DataFrame) -> None:
    per_group = df.groupby("pr_group")["split"].nunique()
    leaked = per_group[per_group > 1]
    if len(leaked):
        raise AssertionError(f"PR groups appear in more than one split: {leaked.index.tolist()}")
    print("[split] leakage check passed: every PR is in exactly one split")


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    counts = pd.crosstab(df["label"], df["split"]).reindex(columns=["train", "dev", "test"], fill_value=0)
    counts = counts.reindex(config.LABEL_CODES, fill_value=0)
    counts.loc["TOTAL"] = counts.sum()
    counts["PRs"] = ""
    counts.loc["TOTAL", "PRs"] = " / ".join(str(df.loc[df["split"] == s, "pr_group"].nunique()) for s in ["train", "dev", "test"])
    return counts


def run(gold_path=None) -> pd.DataFrame:
    out_dir = config.ensure_output_dir()
    gold = pd.read_csv(gold_path or out_dir / "gold_standard.csv")
    df = make_splits(gold)
    check_no_leakage(df)

    summary = split_summary(df)
    print("\n=== Items per label and split (TOTAL row: items, PRs = train/dev/test) ===")
    print(summary.to_string())
    for s in ["train", "dev", "test"]:
        n = (df["split"] == s).sum()
        print(f"  {s:5s}: {n} items ({n / len(df):.0%})")
    missing = [(lab, s) for lab in df["label"].unique() for s in ["train", "dev", "test"]
               if not ((df["label"] == lab) & (df["split"] == s)).any()]
    if missing:
        print(f"  note: label/split combinations with no items: {missing}")

    # Splits go in their own folder; old copies are replaced.
    splits_dir = config.SPLITS_DIR
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name in ["train.csv", "dev.csv", "test.csv", "gold_with_splits.csv", "split_summary.csv"]:
        (out_dir / name).unlink(missing_ok=True)   # copies left in outputs/ by older versions
        (splits_dir / name).unlink(missing_ok=True)
    df.to_csv(splits_dir / "gold_with_splits.csv", index=False)
    for s in ["train", "dev", "test"]:
        df[df["split"] == s].drop(columns="split").to_csv(splits_dir / f"{s}.csv", index=False)
    summary.to_csv(splits_dir / "split_summary.csv")
    print(f"\n[split] wrote train.csv, dev.csv, test.csv, gold_with_splits.csv, split_summary.csv to {splits_dir}")
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gold", default=None, help="defaults to outputs/gold_standard.csv")
    run(p.parse_args().gold)
