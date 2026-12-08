
import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from common.context import CONTEXT_SETTINGS, ENCODER_SETTINGS, NO_CODE, NO_DESCRIPTION, NO_THREAD, build_context  
from common.data import load_split  

MODELS = {
    "tfidf_logreg": "TF-IDF + Logistic Regression",
    "tfidf_svm": "TF-IDF + Linear SVM",
    "bert_base": "BERT-base",
    "codebert_base": "CodeBERT-base",
    "llama31_8b_instruct": "Llama-3.1-8B-Instruct",
    "qwen25_coder_7b_instruct": "Qwen2.5-Coder-7B-Instruct",
}
ENCODERS = {"bert_base", "codebert_base"}
COLS = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "cohen_kappa"]


# --------------------------------------------------------------------------- running

def run_models(models, settings, extra_args) -> list[tuple[str, str, int]]:
    failures = []
    for model in models:
        for setting in settings:
            if model in ENCODERS and setting not in ENCODER_SETTINGS:
                print(f"\n--- skipping {model} / {setting}: too long for a 512-token encoder")
                continue
            cmd = [sys.executable, str(ROOT / model / "run.py"), "--context", setting, *extra_args]
            if model in ENCODERS and setting != "C0" and "--max-length" not in extra_args:
                cmd += ["--max-length", "512"]
            print(f"\n=== {model} / {setting} ({CONTEXT_SETTINGS[setting]}) ===\n$ {' '.join(cmd)}", flush=True)
            code = subprocess.call(cmd, cwd=ROOT)
            if code != 0:
                print(f"!!! {model} / {setting} failed with exit code {code}; continuing")
                failures.append((model, setting, code))
    return failures


# --------------------------------------------------------------------------- summarizing

def collect() -> pd.DataFrame:
    rows = []
    for folder, name in MODELS.items():
        for setting in CONTEXT_SETTINGS:
            base = ROOT / folder / "ablation" / setting
            # TF-IDF / fine-tuned: <setting>/test/metrics.json; LLMs: <setting>/<run>/test/metrics.json
            for path in sorted(base.glob("test/metrics.json")) + sorted(base.glob("*/test/metrics.json")):
                if path.parent.parent.name.startswith("seed_"):
                    continue   # per-seed files; the seed summary is in <setting>/test/
                m = json.loads(path.read_text())
                run = m.get("run") or ("fine-tuned" if "n_seeds" in m else "trained")
                row = {"model": name, "run": run, "setting": setting,
                       "setting_name": CONTEXT_SETTINGS[setting], "n_seeds": m.get("n_seeds", 1)}
                for c in COLS:
                    row[c] = m.get(c)
                    if f"{c}_std" in m:
                        row[f"{c}_std"] = m[f"{c}_std"]
                row["invalid_rate"] = m.get("invalid_rate")
                row["n"] = m.get("n")
                rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Change relative to C0 for the same model and run.
    c0 = df[df["setting"] == "C0"].set_index(["model", "run"])
    for c in ["macro_f1", "accuracy"]:
        df[f"delta_{c}_vs_C0"] = [
            r[c] - c0.at[(r["model"], r["run"]), c] if (r["model"], r["run"]) in c0.index else None
            for _, r in df.iterrows()]
    return df


def coverage() -> pd.DataFrame:
    """Share of items per split that have real (non-placeholder) context for C1-C3."""
    placeholders = {"C1": NO_CODE, "C2": NO_THREAD, "C3": NO_DESCRIPTION}
    rows = []
    for split in ["train", "dev", "test"]:
        ids = list(load_split(split)["item_id"])
        row = {"split": split, "n": len(ids)}
        for setting, ph in placeholders.items():
            ctx = build_context(ids, setting)
            has = [ph not in c for c in ctx]   # C3 always has a title; this counts descriptions
            row[f"{setting}_with_context"] = sum(has)
            row[f"{setting}_mean_chars"] = round(sum(len(c) for c in ctx) / len(ctx))
        ctx = build_context(ids, "C4")
        row["C4_mean_chars"] = round(sum(len(c) for c in ctx) / len(ctx))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize() -> None:
    cov = coverage()
    cov.to_csv(ROOT / "ablation_context_coverage.csv", index=False)
    print("\nContext coverage (C3 counts items with a PR description; all have a title):")
    print(cov.to_string(index=False))

    df = collect()
    if df.empty:
        print("\nNo ablation results yet; run without --summarize-only first.")
        return
    df.to_csv(ROOT / "ablation_results.csv", index=False)

    def cell(r):
        std = r.get("macro_f1_std")
        return f"{r['macro_f1']:.3f}" + (f" ± {std:.3f}" if pd.notna(std) and r["n_seeds"] > 1 else "")

    df["macro_f1_cell"] = df.apply(cell, axis=1)
    pivot = df.pivot_table(index=["model", "run"], columns="setting", values="macro_f1_cell",
                           aggfunc="first").reindex(columns=[s for s in CONTEXT_SETTINGS if s in set(df["setting"])])
    pivot.to_csv(ROOT / "ablation_macro_f1.csv")
    print("\nTest macro-F1 by input setting (mean ± std over seeds for fine-tuned models):")
    with pd.option_context("display.width", 200, "display.max_colwidth", 40):
        print(pivot.to_string())
        if "delta_macro_f1_vs_C0" in df:
            d = df[df["setting"] != "C0"].pivot_table(index=["model", "run"], columns="setting",
                                                      values="delta_macro_f1_vs_C0", aggfunc="first")
            print("\nChange in macro-F1 vs C0:")
            print(d.to_string(float_format="{:+.3f}".format))
    print(f"\nwrote ablation_results.csv, ablation_macro_f1.csv, ablation_context_coverage.csv in {ROOT}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    p.add_argument("--settings", nargs="+", type=str.upper, choices=list(CONTEXT_SETTINGS),
                   default=list(CONTEXT_SETTINGS))
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args(argv)

    failed = [] if args.summarize_only else run_models(args.models, args.settings, extra)
    summarize()
    if failed:
        print("\nFailed runs: " + ", ".join(f"{m}/{s} (exit {c})" for m, s, c in failed))
        sys.exit(1)
