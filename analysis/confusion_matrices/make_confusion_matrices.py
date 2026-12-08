"""Confusion matrices (test split, main results) for every model.

Seeded fine-tuned models (BERT, CodeBERT): counts summed over the 5 seeds.
Writes one CSV per model run plus confusion_matrices.md into this folder.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
LABELS = ["RC", "SP", "RQ", "CN", "EX", "AK", "CR", "VF", "OB", "AT"]


def seeds(model):
    return sorted(str(p.relative_to(ROOT)) for p in ROOT.glob(f"{model}/results/seed_*/test/predictions.csv"))


RUNS = {
    "TF-IDF+LR": ["tfidf_logreg/results/test/predictions.csv"],
    "TF-IDF+SVM": ["tfidf_svm/results/test/predictions.csv"],
    "BERT (5 seeds pooled)": seeds("bert_base"),
    "CodeBERT (5 seeds pooled)": seeds("codebert_base"),
    "Llama-3.1-8B zero-shot": ["llama31_8b_instruct/results/zero_shot/test/predictions.csv"],
    "Llama-3.1-8B few-shot (k=2)": ["llama31_8b_instruct/results/few_shot_k2_seed42/test/predictions.csv"],
    "Qwen2.5-Coder-7B zero-shot": ["qwen25_coder_7b_instruct/results/zero_shot/test/predictions.csv"],
    "Qwen2.5-Coder-7B few-shot (k=2)": ["qwen25_coder_7b_instruct/results/few_shot_k2_seed42/test/predictions.csv"],
}


def to_md(cm):
    head = "| gold / pred | " + " | ".join(cm.columns) + " |"
    sep = "|---|" + "---:|" * len(cm.columns)
    rows = [f"| **{g}** | " + " | ".join(str(v) for v in r) + " |" for g, r in zip(cm.index, cm.values)]
    return "\n".join([head, sep, *rows])


def confusion(paths):
    df = pd.concat([pd.read_csv(ROOT / p) for p in paths])
    df["pred"] = df["pred"].fillna("INVALID").astype(str)
    cols = LABELS + sorted(set(df["pred"]) - set(LABELS))
    cm = pd.crosstab(pd.Categorical(df["gold"], LABELS), pd.Categorical(df["pred"], cols), dropna=False)
    cm.index.name, cm.columns.name = "gold/pred", None
    return cm, len(df), (df["gold"] == df["pred"]).mean()


md = ["# Confusion matrices (test set)", "",
      "Rows = gold label, columns = predicted label. BERT/CodeBERT counts are summed over 5 seeds.", ""]
for name, paths in RUNS.items():
    cm, n, acc = confusion(paths)
    slug = "".join(c if c.isalnum() else "_" for c in name).strip("_").lower()
    cm.to_csv(OUT / f"{slug}.csv")
    md += [f"## {name}", "", f"n = {n}, accuracy = {acc:.3f}", "", to_md(cm), ""]
    print(f"\n=== {name}  (n={n}, acc={acc:.3f})\n{cm.to_string()}")
(OUT / "confusion_matrices.md").write_text("\n".join(md), encoding="utf-8")
