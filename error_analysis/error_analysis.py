
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "outputs"
LABELS = ["RC", "SP", "RQ", "CN", "EX", "AK", "CR", "VF", "OB", "AT"]
MODEL_DIRS = {
    "tfidf_logreg": "TF-IDF+LR",
    "tfidf_svm": "TF-IDF+SVM",
    "bert_base": "BERT",
    "codebert_base": "CodeBERT",
    "llama31_8b_instruct": "Llama-3.1-8B",
    "qwen25_coder_7b_instruct": "Qwen2.5-Coder-7B",
}


# --------------------------------------------------------------------------- loading
def load_runs() -> pd.DataFrame:
    """Long table: run, model, setting, seed, item_id, text, gold, pred, correct."""
    frames = []
    for folder, name in MODEL_DIRS.items():
        res = ROOT / folder / "results"
        for path in sorted(res.glob("**/test/predictions.csv")):
            parts = path.relative_to(res).parts[:-2]   # e.g. (), ('seed_42',), ('zero_shot',)
            seed, setting = None, "trained"
            if parts and parts[0].startswith("seed_"):
                seed, setting = parts[0], "fine-tuned"
            elif parts:
                setting = parts[0]
            df = pd.read_csv(path)
            df["model"], df["setting"], df["seed"] = name, setting, seed
            df["run"] = name if setting in ("trained", "fine-tuned") else f"{name} [{setting}]"
            frames.append(df[["run", "model", "setting", "seed", "item_id", "text", "gold", "pred"]])
    runs = pd.concat(frames, ignore_index=True)
    runs["correct"] = runs["gold"] == runs["pred"]
    return runs


# --------------------------------------------------------------------------- features
HEDGES = r"\b(might|may|maybe|perhaps|possibly|probably|i think|i guess|i believe|not sure|wonder|seems?|could be|i feel)\b"
DIRECTIVE_MODALS = r"\b(should|shouldn't|must|need to|needs to|have to|has to)\b"
SUGGEST_MARKERS = r"\b(could|consider|might want|what about|how about|alternatively|up to you|nit|optional|would be (nice|better|good))\b"
POLITE = r"\b(please|pls|thanks|thank you|thx)\b"
IMPERATIVE_VERBS = {
    "add", "remove", "rename", "fix", "use", "change", "move", "update", "delete", "drop", "replace",
    "make", "put", "avoid", "revert", "extract", "check", "keep", "set", "return", "call", "let's",
    "lets", "split", "merge", "simplify", "document", "handle", "ensure", "test", "pass", "wrap",
    "please", "don't", "do", "try", "run", "consider",
}


def first_word(text: str) -> str:
    t = re.sub(r"```.*?```", " ", text, flags=re.S)
    m = re.search(r"[A-Za-z][A-Za-z']*", t)
    return m.group(0).lower() if m else ""


def features(text: str) -> dict:
    t = str(text)
    low = t.lower()
    prose = re.sub(r"```.*?```", " ", t, flags=re.S)   # text without code blocks
    words = re.findall(r"\w+", prose)
    n_sent = len([s for s in re.split(r"(?<=[.!?])\s+|\n+", prose.strip()) if len(s.strip()) > 1])
    f = {
        "n_words": len(words),
        "is_short (<=8 words)": len(words) <= 8,
        "is_long (>40 words)": len(words) > 40,
        "multi_sentence (>=3)": n_sent >= 3,
        "has_question_mark": "?" in prose,
        "has_code_block": "```" in t,
        "has_suggestion_block": "```suggestion" in low,
        "has_inline_code": bool(re.search(r"`[^`\n]+`", prose)),
        "has_url": bool(re.search(r"https?://", t)),
        "has_mention": bool(re.search(r"(^|\s)@\w", t)),
        "hedging": bool(re.search(HEDGES, low)),
        "directive_modal": bool(re.search(DIRECTIVE_MODALS, low)),
        "suggestion_marker": bool(re.search(SUGGEST_MARKERS, low)),
        "imperative_start": first_word(t) in IMPERATIVE_VERBS,
        "politeness": bool(re.search(POLITE, low)),
        "first_person": bool(re.search(r"\b(i|i'm|i've|i'd|we|we're|my)\b", low)),
    }
    # several intent signals at once -> likely multi-intent comment
    f["mixed_signals (question + directive/suggestion)"] = f["has_question_mark"] and (
        f["directive_modal"] or f["suggestion_marker"] or f["imperative_start"])
    return f


# --------------------------------------------------------------------------- analyses
def n_seeds(runs):
    return runs.groupby("run")["seed"].nunique().clip(lower=1)


def confusion_pairs(runs):
    wrong = runs[~runs["correct"]]
    seeds = n_seeds(runs)
    cp = wrong.groupby(["run", "gold", "pred"]).size().rename("count").reset_index()
    cp["count"] = cp["count"] / cp["run"].map(seeds)
    support = runs.groupby(["run", "gold"]).size() / runs.groupby("run")["seed"].nunique().clip(lower=1)
    cp["gold_support"] = [support[(r, g)] for r, g in zip(cp["run"], cp["gold"])]
    cp["share_of_gold_class"] = cp["count"] / cp["gold_support"]
    errs = cp.groupby("run")["count"].transform("sum")
    cp["share_of_run_errors"] = cp["count"] / errs
    return cp.sort_values(["run", "count"], ascending=[True, False])


def per_class_errors(runs):
    seeds = n_seeds(runs)
    rows = []
    for (run, gold), g in runs.groupby(["run", "gold"]):
        k = seeds[run]
        wrong = g[~g["correct"]]
        top = wrong["pred"].value_counts()
        rows.append({
            "run": run, "gold": gold, "support": len(g) / k,
            "errors": len(wrong) / k, "error_rate": len(wrong) / len(g),
            "most_common_wrong_pred": top.index[0] if len(top) else "",
            "most_common_wrong_share": top.iloc[0] / len(wrong) if len(top) else np.nan,
        })
    return pd.DataFrame(rows)


def item_difficulty(runs, gold, feats):
    # per run and item: error rate over seeds and modal prediction
    agg = runs.groupby(["run", "item_id"]).agg(
        err=("correct", lambda s: 1 - s.mean()),
        pred=("pred", lambda s: s.value_counts().index[0])).reset_index()
    err = agg.pivot(index="item_id", columns="run", values="err")
    pred = agg.pivot(index="item_id", columns="run", values="pred").add_prefix("pred: ")
    out = gold.set_index("item_id")[["label", "method", "annotations", "reviewer_comment"]].rename(
        columns={"label": "gold", "method": "annotator_agreement", "reviewer_comment": "text"})
    out["n_runs"] = err.shape[1]
    out["runs_wrong"] = (err >= 0.5).sum(axis=1)
    out["mean_error_rate"] = err.mean(axis=1)
    wrong_preds = agg[agg["err"] >= 0.5].merge(gold[["item_id", "label"]], on="item_id")
    wrong_preds = wrong_preds[wrong_preds["pred"] != wrong_preds["label"]]
    out["most_common_wrong_pred"] = wrong_preds.groupby("item_id")["pred"].agg(
        lambda s: s.value_counts().index[0])
    out = out.join(pred).join(feats)
    return out.sort_values(["mean_error_rate", "runs_wrong"], ascending=False).reset_index()


def linguistic_factors(runs, feats):
    bool_feats = [c for c in feats.columns if feats[c].dtype == bool]
    df = runs.merge(feats, left_on="item_id", right_index=True)
    rows = []
    # pooled: per (run, item) error rate first, so 5-seed models count as one run like the others
    per_run_item = df.groupby(["run", "item_id"])["correct"].mean().reset_index()
    pooled = per_run_item.merge(feats, left_on="item_id", right_index=True)
    pooled["seed"] = None
    for run, g in list(df.groupby("run")) + [("ALL RUNS (pooled)", pooled)]:
        for f in bool_feats:
            on, off = g[g[f]], g[~g[f]]
            if len(on) == 0 or len(off) == 0:
                continue
            rows.append({
                "run": run, "feature": f,
                "n_items_with": on["item_id"].nunique(), "n_items_without": off["item_id"].nunique(),
                "error_rate_with": 1 - on["correct"].mean(),
                "error_rate_without": 1 - off["correct"].mean(),
            })
    lf = pd.DataFrame(rows)
    lf["difference"] = lf["error_rate_with"] - lf["error_rate_without"]
    lf["ratio"] = lf["error_rate_with"] / lf["error_rate_without"].replace(0, np.nan)
    return lf


def plot_heatmaps(runs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_names = list(dict.fromkeys(runs["run"]))
    cols = 4
    rws = int(np.ceil(len(run_names) / cols))
    fig, axes = plt.subplots(rws, cols, figsize=(5.2 * cols + 1.0, 5.6 * rws),
                             squeeze=False, layout="constrained")
    im = None
    for ax, run in zip(axes.flat, run_names):
        g = runs[runs["run"] == run]
        cm = pd.crosstab(g["gold"], g["pred"]).reindex(index=LABELS, columns=LABELS, fill_value=0)
        norm = cm.div(cm.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
        im = ax.imshow(norm.values, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(LABELS)), LABELS, fontsize=11, rotation=90)
        ax.set_yticks(range(len(LABELS)), LABELS, fontsize=11)
        ax.set_title(run, fontsize=13)
        ax.set_xlabel("Predicted label", fontsize=12)
        ax.set_ylabel("Gold label", fontsize=12)
        for i in range(len(LABELS)):
            for j in range(len(LABELS)):
                v = norm.values[i, j]
                if v > 0:
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                            color="white" if v > 0.5 else "black")
    for ax in list(axes.flat)[len(run_names):]:
        ax.axis("off")
    if im is not None:
        cbar = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
        cbar.set_label("Share of gold-class items (row-normalised)", fontsize=13)
        cbar.ax.tick_params(labelsize=12)
    fig.suptitle("Row-normalised confusion matrices (test set; seeded models pooled over 5 seeds)", fontsize=16)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def hardest_md(items, path, top=20):
    lines = ["# Hardest test items", "",
             "Items ranked by mean error rate across model runs (seeded models count as one run, "
             "error = share of seeds wrong). `wrong` = runs whose majority prediction is wrong.", ""]
    pred_cols = [c for c in items.columns if c.startswith("pred: ")]
    for _, r in items.head(top).iterrows():
        text = str(r["text"]).strip()
        if len(text) > 700:
            text = text[:700] + " [...]"
        preds = ", ".join(f"{c[6:]}={r[c]}" for c in pred_cols)
        lines += [
            f"## item {r['item_id']} — gold **{r['gold']}**, wrong in {r['runs_wrong']}/{r['n_runs']} runs "
            f"(mean error {r['mean_error_rate']:.2f})",
            "",
            f"- annotators: {r['annotator_agreement']} ({r['annotations']})",
            f"- predictions: {preds}",
            "",
            "```text", text, "```", "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    gold = pd.read_csv(ROOT / "analysis" / "outputs" / "splits" / "test.csv")
    feats = pd.DataFrame({i: features(t) for i, t in zip(gold["item_id"], gold["reviewer_comment"])}).T
    for c in feats.columns:
        feats[c] = feats[c].astype(int if c == "n_words" else bool)
    feats["annotator_disagreement (majority vote)"] = (gold.set_index("item_id")["method"] != "unanimous")

    cp = confusion_pairs(runs)
    cp.to_csv(OUT / "confusion_pairs.csv", index=False)
    top = cp.groupby("run").head(5)
    top.to_csv(OUT / "top_confusions.csv", index=False)

    overall = cp.groupby(["gold", "pred"])["count"].sum().rename("total_count_over_runs").reset_index()
    overall["n_runs_with_confusion"] = cp.groupby(["gold", "pred"]).size().values
    overall = overall.sort_values("total_count_over_runs", ascending=False)
    overall.to_csv(OUT / "confusion_pairs_overall.csv", index=False)

    pce = per_class_errors(runs)
    pce.to_csv(OUT / "per_class_errors.csv", index=False)

    mis = runs[~runs["correct"]].merge(feats, left_on="item_id", right_index=True)
    mis = mis.merge(gold[["item_id", "method", "annotations", "repo_name", "pr_number"]], on="item_id")
    mis.rename(columns={"method": "annotator_agreement"}).to_csv(OUT / "misclassified_comments.csv", index=False)

    items = item_difficulty(runs, gold, feats)
    items.to_csv(OUT / "item_difficulty.csv", index=False)
    hardest_md(items, OUT / "hardest_items.md")

    lf = linguistic_factors(runs, feats)
    lf.to_csv(OUT / "linguistic_factors.csv", index=False)

    plot_heatmaps(runs, OUT / "confusion_heatmaps.png")

    # ---- console summary
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 60)
    print("== Top 3 confusions per run (gold -> pred, mean count) ==")
    for run, g in cp.groupby("run", sort=False):
        s = "; ".join(f"{r.gold}->{r.pred} {r['count']:.1f}" for _, r in g.head(3).iterrows())
        print(f"  {run:32s} {s}")
    print("\n== Overall confusions ==")
    print(overall.head(12).to_string(index=False))
    print("\n== Error rate per gold class (mean over runs) ==")
    print(pce.groupby("gold")[["support", "error_rate"]].mean().sort_values("error_rate", ascending=False)
          .round(2).to_string())
    print("\n== Linguistic factors, pooled ==")
    print(lf[lf["run"] == "ALL RUNS (pooled)"].sort_values("difference", ascending=False)
          [["feature", "n_items_with", "error_rate_with", "error_rate_without", "difference"]]
          .round(3).to_string(index=False))
    print(f"\nItems wrong in >= half the runs: {(items['runs_wrong'] >= items['n_runs'] / 2).sum()} / {len(items)}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
