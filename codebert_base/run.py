"""CodeBERT-base (microsoft/codebert-base): fine-tune on train, early-stop on dev, evaluate on test.

    python codebert_base/run.py                # 5 seeds, defaults from common/finetune.py
    python codebert_base/run.py --seeds 42 --epochs 10
    python codebert_base/run.py --context C1 --max-length 512   # ablation, see common/context.py

CodeBERT ships without a classification head; a fresh one is initialised on top of the
RoBERTa encoder (the "newly initialized weights" warning is expected).

Results: codebert_base/results/seed_<n>/{dev,test}/ per seed, and
codebert_base/results/test/metrics.json with mean ± std over seeds.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common.context import results_dir  
from common.finetune import add_finetune_args, run_finetune  

MODEL_NAME = "microsoft/codebert-base"

if __name__ == "__main__":
    p = add_finetune_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--model-name", default=MODEL_NAME)
    args = p.parse_args()
    run_finetune(args.model_name, args, results_dir(HERE, args.context))
