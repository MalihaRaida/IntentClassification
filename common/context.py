"""Input-context settings for the ablation study.

    C0  review comment only                              (the baseline used everywhere else)
    C1  review comment + reviewed code                   (diff hunk the comment is attached to)
    C2  review comment + preceding conversation thread   (previous comment in the same thread)
    C3  review comment + PR title and description
    C4  review comment + all of the above (PR, code, thread) as labelled sections
        (TF-IDF and LLMs only: it does not fit BERT / CodeBERT's 512-token limit)

The comment itself always stays the classification target; the extra context is kept
in a separate `context` field so each model can treat it as secondary input:
  - TF-IDF: a separate vectorizer on the context (comment features are unchanged).
  - BERT / CodeBERT: sentence-pair input [CLS] comment [SEP] context [SEP].
  - LLMs: a labelled context block in the prompt, after the comment.

Context comes from review_comment_collection.csv, joined on item_id == id. When an item
has no context of the requested kind (e.g. first comment in a thread), a short
placeholder is used so the model can tell "no context" apart from "context not given".
"""
import re
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
COLLECTION_CSV = PROJECT_DIR / "review_comment_collection.csv"

CONTEXT_SETTINGS = {
    "C0": "Review comment only",
    "C1": "Review comment + reviewed code",
    "C2": "Review comment + preceding conversation thread",
    "C3": "Review comment + PR title and description",
    "C4": "Review comment + all context (PR, code, thread)",
}
# Settings the 512-token encoders (BERT / CodeBERT) are run with.
ENCODER_SETTINGS = ["C0", "C1", "C2", "C3"]

# Character caps keep prompts / sequences bounded (descriptions go up to ~40k chars).
MAX_CODE_CHARS = 3000
MAX_THREAD_CHARS = 2000
MAX_DESCRIPTION_CHARS = 2000

NO_CODE = "(no code context available)"
NO_THREAD = "(no preceding comment: this is the first comment in the thread)"
NO_DESCRIPTION = "(no description)"

# Short heading per setting, used by the LLM prompt.
CONTEXT_HEADINGS = {
    "C1": "Reviewed code (diff hunk the comment is attached to)",
    "C2": "Preceding conversation in this review thread",
    "C3": "Pull request title and description",
    "C4": "Context",
}

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
_BLANK_LINES = re.compile(r"\n\s*\n+")


def _clean(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value).strip()


def _truncate(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[:max_chars].rstrip() + "\n[...]"


def format_code(row, max_chars: int | None = None) -> str:
    diff = _clean(row.get("diff_context"))
    if not diff:
        return NO_CODE
    path = _clean(row.get("file_path"))
    header = f"File: {path}\n" if path else ""
    return header + _truncate(diff, max_chars or MAX_CODE_CHARS)


def format_thread(row, max_chars: int | None = None) -> str:
    prev = _clean(row.get("previous_comment"))
    if not prev:
        return NO_THREAD
    author = _clean(row.get("previous_comment_author")) or "unknown"
    return f"@{author}: " + _truncate(prev, max_chars or MAX_THREAD_CHARS)


def format_pr(row, max_chars: int | None = None) -> str:
    title = _clean(row.get("pr_title"))
    desc = _clean(row.get("pr_description"))
    desc = _BLANK_LINES.sub("\n\n", _HTML_COMMENT.sub("", desc)).strip()   # drop PR-template comments
    desc = _truncate(desc, max_chars or MAX_DESCRIPTION_CHARS) if desc else NO_DESCRIPTION
    return f"Title: {title}\nDescription: {desc}"


def format_all(row, max_chars: int | None = None) -> str:
    """C4: the C3, C1 and C2 texts (same caps as alone), each under its own heading,
    ordered from broad to local: PR -> code -> preceding comment -> (the review comment)."""
    parts = [("C3", format_pr), ("C1", format_code), ("C2", format_thread)]
    return "\n\n".join(f"## {CONTEXT_HEADINGS[k]}\n{fmt(row, max_chars)}" for k, fmt in parts)


FORMATTERS = {"C1": format_code, "C2": format_thread, "C3": format_pr, "C4": format_all}


def check_setting(setting: str) -> str:
    setting = setting.upper()
    if setting not in CONTEXT_SETTINGS:
        raise ValueError(f"unknown context setting {setting!r}; choose from {list(CONTEXT_SETTINGS)}")
    return setting


def load_collection(path: Path = COLLECTION_CSV) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found; it supplies the code / thread / PR context.")
    return pd.read_csv(path).set_index("id")


def build_context(item_ids, setting: str, collection: pd.DataFrame | None = None,
                  max_part_chars: int | None = None) -> list[str]:
    """Context string per item for `setting` ("" for C0). `max_part_chars` overrides the
    per-part caps (used to shorten C4 few-shot examples)."""
    setting = check_setting(setting)
    if setting == "C0":
        return [""] * len(item_ids)
    collection = load_collection() if collection is None else collection
    missing = [i for i in item_ids if i not in collection.index]
    if missing:
        raise KeyError(f"{len(missing)} item_ids not in {COLLECTION_CSV.name}, e.g. {missing[:5]}")
    fmt = FORMATTERS[setting]
    return [fmt(collection.loc[i], max_part_chars) for i in item_ids]


# --------------------------------------------------------------------------- CLI helpers

def add_context_arg(parser, settings=None):
    """--context for the model scripts (all settings, or only `settings`). Without it, a
    script runs exactly as before (comment only) and writes to <model>/results/."""
    settings = list(settings or CONTEXT_SETTINGS)
    parser.add_argument("--context", type=str.upper, choices=settings, default=None,
                        help="ablation input setting; results then go to <model>/ablation/<setting>/. "
                             + "; ".join(f"{k}: {CONTEXT_SETTINGS[k]}" for k in settings))
    return parser


def results_dir(model_dir: Path, context: str | None) -> Path:
    """<model>/results for the normal run, <model>/ablation/<C> when --context is given."""
    return Path(model_dir) / ("results" if context is None else Path("ablation") / context)
