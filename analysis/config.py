
from pathlib import Path

ANALYSIS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ANALYSIS_DIR.parent

# Columns: key,annotator_code,item_id,labels,confidence
ANNOTATIONS_CSV = PROJECT_DIR / "annotator_labels"
ITEMS_CSV = PROJECT_DIR / "review_comment_collection.csv"      # id,repo_name,pr_number,reviewer_comment,...
ADJUDICATIONS_CSV = ANALYSIS_DIR / "data" / "adjudications.csv"  # optional: item_id,label (manual decisions)

# Outputs
OUTPUT_DIR = ANALYSIS_DIR / "outputs"
SPLITS_DIR = OUTPUT_DIR / "splits"   # train/dev/test files

# Label scheme (from the annotation site)
LABEL_CODES = ["RC", "SP", "RQ", "CN", "EX", "AK", "CR", "VF", "OB", "AT"]
LABEL_NAMES = {
    "RC": "Request a Change",
    "SP": "Suggest / Propose",
    "RQ": "Request Clarification",
    "CN": "Concern / Uncertainty",
    "EX": "Provide an Explanation",
    "AK": "Acknowledge",
    "CR": "Coordinate the Review",
    "VF": "Request Validation",
    "OB": "Report an Observation",
    "AT": "Action Taken",
}

# Confidence -> weight used when resolving disagreements
CONFIDENCE_WEIGHTS = {"High": 3, "Medium": 2, "Low": 1}

# Class imbalance thresholds
MINORITY_SHARE = 0.05       
IMBALANCE_RATIO_WARN = 3.0   

# Splits
SPLIT_FRACTIONS = {"train": 0.70, "dev": 0.15, "test": 0.15}
RANDOM_SEED = 42


def ensure_output_dir() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR
