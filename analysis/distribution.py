
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config


def label_distribution(gold: pd.DataFrame) -> pd.DataFrame:
    counts = gold["label"].value_counts().reindex(config.LABEL_CODES, fill_value=0)
    dist = pd.DataFrame({
        "label": counts.index,
        "name": [config.LABEL_NAMES[c] for c in counts.index],
        "count": counts.values,
    })
    dist["percent"] = (dist["count"] / dist["count"].sum() * 100).round(1)
    return dist.sort_values("count", ascending=False).reset_index(drop=True)


def plot_distribution(dist: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars = ax.bar(dist["label"], dist["count"], color="#4C72B0")
    ax.bar_label(bars, labels=[f"{c} ({p}%)" for c, p in zip(dist["count"], dist["percent"])], fontsize=11)
    ax.set_xlabel("Intent label", fontsize=14)
    ax.set_ylabel("Items", fontsize=14)
    ax.set_title("Gold-standard label distribution", fontsize=16)
    ax.tick_params(labelsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(gold_path=None) -> pd.DataFrame:
    out_dir = config.ensure_output_dir()
    gold = pd.read_csv(gold_path or out_dir / "gold_standard.csv")
    dist = label_distribution(gold)
    print("\n=== Label distribution ===")
    print(dist.to_string(index=False))
    dist.to_csv(out_dir / "label_distribution.csv", index=False)
    plot_distribution(dist, out_dir / "label_distribution.png")
    print(f"\n[distribution] wrote label_distribution.csv/.png to {out_dir}")
    return dist


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gold", default=None, help="defaults to outputs/gold_standard.csv")
    run(p.parse_args().gold)
