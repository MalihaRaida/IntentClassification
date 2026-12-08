"""Shared zero-shot / few-shot prompting routine for instruction-tuned LLMs
(used by llama31_8b_instruct/ and qwen25_coder_7b_instruct/).

- Zero-shot: system prompt with the taxonomy + the comment.
- Few-shot: same, plus k labelled examples per class sampled from *train* (fixed seed),
  given as alternating user/assistant chat turns before the target comment.
- Greedy decoding (temperature 0); the first label code in the answer is the prediction.
  Answers with no recognisable code are recorded as INVALID and count as wrong.
- Evaluated on test by default (no tuning is done, so dev is optional via --splits).
- Context ablation (--context C1/C2/C3/C4, see common/context.py): the prompt adds a labelled
  context block after the comment; few-shot examples carry their own (shortened) context.
  Prompts get longer: with Ollama, raise its context window before starting the server,
  e.g. `set OLLAMA_CONTEXT_LENGTH=8192` (Windows), or prompts are silently cut.

Two backends, same prompts:
- api   (default): any OpenAI-compatible chat endpoint, e.g. the Hugging Face router
         (https://router.huggingface.co/v1, uses HF_TOKEN), a local Ollama server
         (http://localhost:11434/v1) or OpenRouter. No GPU needed.
- local: load the model with transformers on your own CUDA GPU.
"""
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from common.context import CONTEXT_HEADINGS, CONTEXT_SETTINGS, add_context_arg, build_context, load_collection
from common.data import LABELS, PROJECT_DIR, load_splits
from common.metrics import INVALID, save_results
from common.taxonomy import DEFINITIONS, system_prompt, user_prompt

SHOT_CONTEXT_CHARS = 600   # context kept per few-shot example (the target item keeps its full context)
SHOT_C4_PART_CHARS = 200   # C4 few-shot examples: each of the three sections is cut to this

CODE_RE = re.compile(r"\b(" + "|".join(LABELS) + r")\b")
NAME_TO_CODE = {name.lower(): code for code, (name, _) in DEFINITIONS.items()}


def parse_label(text: str) -> str:
    # Case-sensitive so ordinary words ("at", "ex") are not read as codes.
    m = CODE_RE.search(text)
    if m:
        return m.group(1)
    low = text.lower()
    for name, code in NAME_TO_CODE.items():
        if name in low or name.split(" /")[0] in low:
            return code
    return INVALID


def sample_shots(train: pd.DataFrame, per_class: int, seed: int, max_chars: int = 500,
                 max_context_chars: int = SHOT_CONTEXT_CHARS, setting: str = "C0") -> list[tuple[str, str, str]]:
    """k examples per class from train as (comment, context, label), shuffled so labels are
    not grouped. The same seed picks the same comments in every context setting; their
    context is shortened so 20 examples still fit in the model's context window (for C4 each
    section is shortened, so an example keeps part of all three kinds of context)."""
    collection = load_collection() if setting == "C4" else None
    rng = random.Random(seed)
    shots = []
    for lab in LABELS:
        pool = train[train["label"] == lab]
        # Prefer comments short enough to keep the prompt compact.
        short = pool[pool["text"].str.len() <= max_chars]
        pool = short if len(short) >= per_class else pool
        idx = rng.sample(list(pool.index), min(per_class, len(pool)))
        for i in idx:
            ctx = train.at[i, "context"]
            if setting == "C4":
                ctx = build_context([train.at[i, "item_id"]], "C4", collection, SHOT_C4_PART_CHARS)[0]
            elif len(ctx) > max_context_chars:
                ctx = ctx[:max_context_chars].rstrip() + "\n[...]"
            shots.append((train.at[i, "text"], ctx, lab))
    rng.shuffle(shots)
    return shots


def build_messages(comment: str, shots: list[tuple[str, str, str]] | None,
                   context: str = "", setting: str = "C0") -> list[dict]:
    heading = CONTEXT_HEADINGS.get(setting, "Context")
    msgs = [{"role": "system", "content": system_prompt(setting)}]
    for text, ctx, lab in shots or []:
        msgs.append({"role": "user", "content": user_prompt(text, context=ctx, heading=heading)})
        msgs.append({"role": "assistant", "content": lab})
    msgs.append({"role": "user", "content": user_prompt(comment, context=context, heading=heading)})
    return msgs


# --------------------------------------------------------------------------- API backend

class ApiError(Exception):
    """(message, hint)"""


class ApiBackend:
    """OpenAI-compatible /chat/completions client with retries and a few parallel workers."""

    def __init__(self, base_url: str, model: str, api_key: str | None, max_new_tokens: int,
                 workers: int, max_retries: int = 8):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.max_new_tokens = max_new_tokens
        self.workers = workers
        self.max_retries = max_retries
        self.session = requests.Session()

    def describe(self) -> str:
        return f"{self.model} via {self.url}"

    def _hint(self, status: int | None) -> str:
        if status is None and ("localhost" in self.url or "127.0.0.1" in self.url):
            return ("Nothing is listening there. Install Ollama (https://ollama.com), then run "
                    f"`ollama pull {self.model}`; the Ollama app serves on port 11434.")
        if status in (401, 403) and "huggingface.co" in self.url:
            return ("Your HF token lacks permission for Inference Providers. At "
                    "https://huggingface.co/settings/tokens edit the token and tick "
                    "'Make calls to Inference Providers' (or create a token with that permission).")
        if status == 402:
            return ("No credits left at this provider. Buy credits, or use a free option: a local Ollama "
                    "server (--api-base http://localhost:11434/v1 --api-model llama3.1:8b --api-key-env none) "
                    "or another provider's free tier (pass its --api-base, --api-model and --api-key-env).")
        if status == 404:
            return f"Model id '{self.model}' is not served at this endpoint."
        return ""

    def _one(self, messages: list[dict]) -> str:
        body = {"model": self.model, "messages": messages, "temperature": 0,
                "max_tokens": self.max_new_tokens, "seed": 0}
        for attempt in range(self.max_retries):
            try:
                r = self.session.post(self.url, headers=self.headers, json=body, timeout=300)
            except requests.ConnectionError as e:
                if attempt >= 1:   # server unreachable: don't wait through all retries
                    raise ApiError(f"cannot connect to {self.url}: {e.__class__.__name__}", self._hint(None))
                err = str(e)
            except requests.RequestException as e:
                err = str(e)
            else:
                if r.ok:
                    return (r.json()["choices"][0]["message"].get("content") or "").strip()
                err = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code not in (408, 409, 425, 429, 500, 502, 503, 504):
                    raise ApiError(err, self._hint(r.status_code))
            wait = min(60, 2 ** attempt)
            print(f"\n  retry {attempt + 1}/{self.max_retries} in {wait}s ({err[:120]})")
            time.sleep(wait)
        raise ApiError(f"kept failing: {err}", "")

    def generate(self, conversations: list[list[dict]]) -> list[str]:
        try:
            return self._generate(conversations)
        except ApiError as e:
            raise SystemExit(f"[llm] API request failed for {self.model}: {e.args[0]}"
                             + (f"\n      -> {e.args[1]}" if e.args[1] else ""))

    def _generate(self, conversations: list[list[dict]]) -> list[str]:
        out, done = [None] * len(conversations), 0
        if conversations:   # one request first, so a bad key / URL fails before the parallel burst
            out[0], done = self._one(conversations[0]), 1
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = {pool.submit(self._one, c): i for i, c in enumerate(conversations) if i > 0}
            for fut in futures:   # in submission order; errors propagate
                out[futures[fut]] = fut.result()
                done += 1
                print(f"  {done}/{len(conversations)}", end="\r")
        print()
        return out


# --------------------------------------------------------------------------- local backend

class LocalBackend:
    """transformers on a local CUDA GPU (or CPU with --allow-cpu, small models only)."""

    def __init__(self, model_name: str, load_in_4bit: bool, allow_cpu: bool, batch_size: int,
                 max_new_tokens: int):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        has_cuda = torch.cuda.is_available()
        if not has_cuda and not allow_cpu:
            raise SystemExit(
                f"No CUDA GPU found (torch {torch.__version__}). {model_name} needs a GPU with ~16 GB "
                "(or ~6 GB with --load-in-4bit). Use --backend api to run it online, or pass --allow-cpu "
                "with a small model for a pipeline test, e.g. --model-name Qwen/Qwen2.5-Coder-0.5B-Instruct.")
        if load_in_4bit and not has_cuda:
            raise SystemExit("--load-in-4bit needs a CUDA GPU (bitsandbytes).")

        tok = AutoTokenizer.from_pretrained(model_name)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if has_cuda:
            kwargs = {"device_map": "auto"}
            if load_in_4bit:
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
            else:
                kwargs["dtype"] = torch.bfloat16
        else:
            # Plain CPU load: no device_map, so nothing is silently offloaded to disk (meta tensors).
            kwargs = {"dtype": torch.float32}
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)

        placed = {d for d in (getattr(model, "hf_device_map", None) or {}).values() if d in ("cpu", "disk")}
        if "disk" in placed:
            raise SystemExit(f"{model_name} does not fit in GPU + CPU memory (layers offloaded to disk). "
                             "Use --load-in-4bit, a larger GPU, or --backend api.")
        if placed:
            print("[llm] warning: some layers are on CPU (GPU too small); inference will be slow.")
        model.eval()
        self.model_name, self.tok, self.model = model_name, tok, model
        self.batch_size, self.max_new_tokens = batch_size, max_new_tokens

    def describe(self) -> str:
        return f"{self.model_name} on {self.model.device}"

    def generate(self, conversations: list[list[dict]]) -> list[str]:
        prompts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
                   for c in conversations]
        outputs = []
        with self.torch.no_grad():
            for i in range(0, len(prompts), self.batch_size):
                enc = self.tok(prompts[i:i + self.batch_size], return_tensors="pt", padding=True,
                               add_special_tokens=False).to(self.model.device)
                gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                          temperature=None, top_p=None, top_k=None,
                                          pad_token_id=self.tok.pad_token_id)
                outputs += self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                print(f"  {min(i + self.batch_size, len(prompts))}/{len(prompts)}", end="\r")
        print()
        return [o.strip() for o in outputs]


# --------------------------------------------------------------------------- runner

def add_llm_args(p, api_defaults: dict):
    """api_defaults: {"base_url", "model", "key_env"} for this model's default online endpoint."""
    p.add_argument("--backend", choices=["api", "local"], default="api",
                   help="api = online / Ollama endpoint (default), local = transformers on your GPU")
    p.add_argument("--modes", nargs="+", choices=["zero", "few"], default=["zero", "few"])
    p.add_argument("--splits", nargs="+", choices=["dev", "test"], default=["test"])
    p.add_argument("--shots-per-class", type=int, default=2, help="few-shot examples per label (10 labels)")
    p.add_argument("--shot-seeds", type=int, nargs="+", default=[42],
                   help="one few-shot run per seed (different example sets)")
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="only the first N items (quick test)")
    add_context_arg(p)

    g = p.add_argument_group("api backend")
    g.add_argument("--api-base", default=api_defaults["base_url"], help="OpenAI-compatible base URL")
    g.add_argument("--api-model", default=api_defaults["model"],
                   help="model id at that endpoint (HF router: append :provider to pin one, e.g. :groq)")
    g.add_argument("--api-key-env", default=api_defaults["key_env"],
                   help="environment variable (or .env entry) holding the API key; 'none' for Ollama")
    g.add_argument("--workers", type=int, default=4, help="parallel API requests")

    g = p.add_argument_group("local backend")
    g.add_argument("--batch-size", type=int, default=8)
    g.add_argument("--load-in-4bit", action="store_true", help="needs bitsandbytes; for GPUs with < 16 GB")
    g.add_argument("--allow-cpu", action="store_true",
                   help="run without a CUDA GPU (only practical with small models, for testing)")
    return p


def make_backend(model_name: str, args):
    load_dotenv(PROJECT_DIR / ".env")   # HF_TOKEN / other API keys
    if args.backend == "local":
        return LocalBackend(model_name, args.load_in_4bit, args.allow_cpu, args.batch_size, args.max_new_tokens)
    key = None
    if args.api_key_env and args.api_key_env.lower() != "none":
        key = os.environ.get(args.api_key_env)
        if not key:
            raise SystemExit(f"{args.api_key_env} is not set; add it to .env or pass --api-key-env none.")
    return ApiBackend(args.api_base, args.api_model, key, args.max_new_tokens, args.workers)


def run_llm(model_name: str, args, out_dir: Path) -> None:
    setting = getattr(args, "context", None) or "C0"
    splits = load_splits(context=setting)
    backend = make_backend(model_name, args)
    print(f"[llm] backend {args.backend}: {backend.describe()}; context={setting} ({CONTEXT_SETTINGS[setting]})")

    runs = []
    if "zero" in args.modes:
        runs.append(("zero_shot", None, None))
    if "few" in args.modes:
        for s in args.shot_seeds:
            shots = sample_shots(splits["train"], args.shots_per_class, s, setting=setting)
            runs.append((f"few_shot_k{args.shots_per_class}_seed{s}", shots, s))

    for run_name, shots, seed in runs:
        run_dir = Path(out_dir) / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        if shots:
            (run_dir / "shots.json").write_text(json.dumps(
                [{"text": t, "context": c, "label": l} for t, c, l in shots], indent=2, ensure_ascii=False),
                encoding="utf-8")
        for split in args.splits:
            df = splits[split].head(args.limit) if args.limit else splits[split]
            conversations = [build_messages(t, shots, c, setting) for t, c in zip(df["text"], df["context"])]
            if split == args.splits[0]:
                (run_dir / "example_prompt.json").write_text(
                    json.dumps(conversations[0], indent=2, ensure_ascii=False), encoding="utf-8")
            longest = max(sum(len(m["content"]) for m in c) for c in conversations) // 4   # ~chars per token
            print(f"[llm] {run_name} on {split} ({len(df)} items; longest prompt ~{longest} tokens)")
            if longest > 3500 and args.backend == "api" and "11434" in args.api_base:
                need = 8192 if longest < 5500 else 16384   # chars/4 underestimates code-heavy prompts
                print(f"[llm] warning: prompts may exceed Ollama's context window and be cut silently. "
                      f"Make sure Ollama was started with OLLAMA_CONTEXT_LENGTH={need} (or more).")
            t0 = time.time()
            raw = backend.generate(conversations)
            preds = [parse_label(r) for r in raw]
            extra = {"model": model_name, "context": setting, "run": run_name, "split": split, "shot_seed": seed,
                     "shots_per_class": args.shots_per_class if shots else 0,
                     "backend": args.backend, "endpoint": backend.describe(),
                     "load_in_4bit": args.load_in_4bit if args.backend == "local" else None,
                     "inference_seconds": time.time() - t0}
            save_results(run_dir / split, df, preds, extra, raw_outputs=raw)
