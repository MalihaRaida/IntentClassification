
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from sklearn.linear_model import LogisticRegression  

from common.context import add_context_arg, results_dir 
from common.tfidf import run_tfidf  

CLF_GRID = {
    "clf__C": [0.1, 1.0, 10.0, 100.0],
    "clf__class_weight": [None, "balanced"],
}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save-model", action="store_true")
    add_context_arg(p)
    args = p.parse_args()
    clf = LogisticRegression(max_iter=5000, solver="lbfgs", random_state=42)
    run_tfidf(clf, CLF_GRID, results_dir(HERE, args.context), save_model=args.save_model,
              context=args.context or "C0")
