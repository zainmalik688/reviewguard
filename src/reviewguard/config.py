"""Paths, labels and thresholds shared by every module."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

SEED = 42

# 0 = genuine, 1 = fake, everywhere in the project.
LABEL_NAMES = ["genuine", "fake"]

# How each raw file maps to the common columns `text` and `label`.
# Change the column names here if a download uses different ones.
COLUMN_MAP = {
    "fake_reviews": {"file": "fake_reviews.csv", "text": "text_", "label": "label",
                     "labels": {"OR": 0, "CG": 1}},
    "op_spam": {"file": "op_spam.csv", "text": "text", "label": "deceptive",
                "labels": {"truthful": 0, "deceptive": 1}},
    "yelp": {"file": "yelp.csv", "text": "text", "label": "label",
             "labels": {1: 0, -1: 1}},
}

# Split sizes from the proposal: 70% train, 15% validation, 15% test.
VAL_SHARE = 0.15
TEST_SHARE = 0.15

# A fake-probability inside this band is shown as "uncertain" (provisional; set on validation data).
UNCERTAIN_LOW = 0.40
UNCERTAIN_HIGH = 0.60

# Transformer settings (proposal: RoBERTa-base, DistilBERT as backup).
MAIN_MODEL = "roberta-base"
BACKUP_MODEL = "distilbert-base-uncased"
MAX_LENGTH = 256

# Reviewer profile thresholds (provisional; to be checked on the Yelp data).
NEW_ACCOUNT_DAYS = 30          # first review less than this many days before the checked review
BURST_WINDOW_HOURS = 24
BURST_COUNT = 3                # this many reviews inside one window counts as a burst
EXTREME_MIN_REVIEWS = 3        # rating pattern is judged only with at least this many reviews
COPY_SIMILARITY = 0.8          # word-set Jaccard similarity that counts as copied text

# How much each profile level moves the fake probability in the demo verdict (provisional).
PROFILE_SHIFT = {"Low": 0.0, "Medium": 0.05, "High": 0.10}
