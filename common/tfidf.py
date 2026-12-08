"""Shared TF-IDF baseline routine (used by tfidf_logreg/ and tfidf_svm/).

Protocol (same as the fine-tuned models): every hyperparameter combination is fit on
train and scored on dev by macro-F1; the best one is evaluated once on test.
Features are a union of word 1-2 grams and character 2-5 grams (char n-grams cope with
code identifiers and short comments such as "LGTM" or "nit:").

Context ablation (C1-C4, see common/context.py): the comment keeps exactly these features;
the context gets its own word 1-2 gram TF-IDF block, joined with a ColumnTransformer, and
the weight of that block (relative to the comment) is tuned on dev as well.
"""
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import FeatureUnion, Pipeline

from common.data import load_splits
from common.context import check_setting
from common.metrics import macro_f1, save_results


def build_features() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", lowercase=True, sublinear_tf=True,
                                 token_pattern=r"(?u)\b\w+\b|[?!]")),
        ("char", TfidfVectorizer(analyzer="char_wb", lowercase=True, sublinear_tf=True)),
    ])


FEATURE_GRID = {
    "features__word__ngram_range": [(1, 1), (1, 2)],
    "features__word__min_df": [1, 2],
    "features__char__ngram_range": [(2, 5)],
}

CONTEXT_WEIGHTS = [0.25, 0.5, 1.0]   # context block weight relative to the comment block


def build_context_features() -> ColumnTransformer:
    context_vec = TfidfVectorizer(analyzer="word", lowercase=True, sublinear_tf=True,
                                  ngram_range=(1, 2), min_df=2, max_features=20000,
                                  token_pattern=r"(?u)\b\w+\b")
    return ColumnTransformer([("comment", build_features(), "text"),
                              ("context", context_vec, "context")])


def _inputs(df: pd.DataFrame, with_context: bool):
    return df[["text", "context"]] if with_context else df["text"]


def run_tfidf(clf, clf_grid: dict, out_dir: Path, save_model: bool = False, context: str = "C0") -> dict:
    context = check_setting(context)
    with_context = context != "C0"
    splits = load_splits(context=context)
    train, dev, test = splits["train"], splits["dev"], splits["test"]
    if with_context:
        base = Pipeline([("features", build_context_features()), ("clf", clf)])
        feature_grid = {k.replace("features__", "features__comment__"): v for k, v in FEATURE_GRID.items()}
        feature_grid["features__transformer_weights"] = [{"comment": 1.0, "context": w} for w in CONTEXT_WEIGHTS]
    else:
        base = Pipeline([("features", build_features()), ("clf", clf)])
        feature_grid = FEATURE_GRID
    X = {s: _inputs(df, with_context) for s, df in splits.items()}
    grid = list(ParameterGrid({**feature_grid, **clf_grid}))
    print(f"[tfidf] searching {len(grid)} configurations on dev (macro-F1)")

    results, best, best_score = [], None, -1.0
    for params in grid:
        model = clone(base).set_params(**params)
        model.fit(X["train"], train["label"])
        score = macro_f1(dev["label"], model.predict(X["dev"]))
        results.append({**{k: str(v) for k, v in params.items()}, "dev_macro_f1": score})
        if score > best_score:
            best, best_score = params, score

    print(f"[tfidf] best dev macro-F1 = {best_score:.3f} with {best}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "grid_search.json").write_text(json.dumps(results, indent=2))

    model = clone(base).set_params(**best)
    t0 = time.time()
    model.fit(X["train"], train["label"])
    train_time = time.time() - t0
    extra = {"context": context, "best_params": {k: str(v) for k, v in best.items()},
             "dev_macro_f1": best_score, "train_seconds": train_time}

    save_results(out_dir / "dev", dev, model.predict(X["dev"]), extra)
    metrics = save_results(out_dir / "test", test, model.predict(X["test"]), extra)
    if save_model:
        joblib.dump(model, out_dir / "model.joblib")
    return metrics
