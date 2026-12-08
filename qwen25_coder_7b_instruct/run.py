
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common.context import results_dir  
from common.llm import add_llm_args, run_llm  

MODEL_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"
API_DEFAULTS = {
    "base_url": "http://localhost:11434/v1",   # Ollama
    "model": "qwen2.5-coder:7b-instruct",
    "key_env": "none",
}

if __name__ == "__main__":
    p = add_llm_args(argparse.ArgumentParser(description=__doc__,
                                             formatter_class=argparse.RawDescriptionHelpFormatter),
                     API_DEFAULTS)
    p.add_argument("--model-name", default=MODEL_NAME, help="Hugging Face id for --backend local")
    args = p.parse_args()
    run_llm(args.model_name, args, results_dir(HERE, args.context))
