
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_DIRS = {
    "tfidf_logreg": "TF-IDF + Logistic Regression",
    "tfidf_svm": "TF-IDF + Linear SVM",
    "bert_base": "BERT-base",
    "codebert_base": "CodeBERT-base",
    "llama31_8b_instruct": "Llama-3.1-8B-Instruct",
    "qwen25_coder_7b_instruct": "Qwen2.5-Coder-7B-Instruct",
}
COLS = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "cohen_kappa"]


def rows():
    for folder, name in MODEL_DIRS.items():
        results = ROOT / folder / "results"
        # Classical and fine-tuned: results/test/metrics.json. LLMs: results/<run>/test/metrics.json.
        for path in sorted(results.glob("test/metrics.json")) + sorted(results.glob("*/test/metrics.json")):
            if path.parent.parent.name.startswith("seed_"):
                continue   # per-seed files; the seed summary is in results/test/
            m = json.loads(path.read_text())
            setting = m.get("run") or ("fine-tuned" if "n_seeds" in m else "trained")
            row = {"model": name, "setting": setting}
            for c in COLS:
                row[c] = m.get(c)
                if f"{c}_std" in m:
                    row[f"{c}_std"] = m[f"{c}_std"]
            row["n_seeds"] = m.get("n_seeds", 1)
            row["invalid_rate"] = m.get("invalid_rate")
            yield row


if __name__ == "__main__":
    df = pd.DataFrame(list(rows()))
    if df.empty:
        print("No results yet; run the model scripts first.")
    else:
        df.to_csv(ROOT / "model_comparison.csv", index=False)
        with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
            print(df[["model", "setting"] + COLS + ["n_seeds"]].to_string(index=False))
        print(f"\nwrote {ROOT / 'model_comparison.csv'}")
