"""Central configuration for the Product Review Classifier project.

Every path, seed and threshold used by the pipeline lives here so that the
whole project can be reproduced with one command and audited in one place.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Project layout
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

for _p in (DATA_RAW, DATA_INTERIM, DATA_PROCESSED, FIGURES, REPORTS, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
DATA_URL = "https://snap.stanford.edu/data/finefoods.txt.gz"
RAW_FILE = DATA_RAW / "finefoods.txt.gz"
PARSED_FILE = DATA_INTERIM / "reviews_parsed.csv.gz"
CLEAN_FILE = DATA_PROCESSED / "reviews_clean.csv.gz"
SPLIT_FILE = DATA_PROCESSED / "splits.json"
CLEANING_REPORT = REPORTS / "cleaning_report.json"

# --------------------------------------------------------------------------
# Target definition
# --------------------------------------------------------------------------
# Amazon star ratings are mapped to three sentiment classes.  3 stars is the
# neutral band: it is the smallest class (about 8% of the corpus) and it is
# the class every model struggles with, which is exactly what makes the
# imbalance work in this project non-trivial.
LABELS = ["Negative", "Neutral", "Positive"]
SCORE_TO_LABEL = {1: "Negative", 2: "Negative", 3: "Neutral", 4: "Positive", 5: "Positive"}
TEXT_COL = "text"           # raw review text as published
CLEAN_TEXT_COL = "text_clean"  # normalised text used by the models

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
SEED = 42
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}

# --------------------------------------------------------------------------
# Modelling scale
# --------------------------------------------------------------------------
# The cleaned corpus is larger than what a single-CPU / 2 GB machine can train
# on comfortably, so every model is trained on the SAME sample so that the
# comparison is fair.  The sample keeps the natural class proportions (it is a
# uniform sample of each split, not a balanced one), so the imbalance stays
# visible and has to be handled explicitly.  These numbers are in the report.
N_TRAIN = 120_000
N_VAL = 15_000
N_TEST = 15_000
N_TUNE = 40_000      # subset used by GridSearchCV (documented in the report)
# The search sample actually used for the all-model GridSearchCV sweep. It is
# smaller than N_TUNE on purpose: twelve grids x 3 folds on a single-CPU / 2 GB
# machine does not finish at 40,000 rows. Every model is searched on exactly
# this sample, so the comparison stays fair, and the report says so.
N_TUNE_SEARCH = 12_000

# --------------------------------------------------------------------------
# Text features
# --------------------------------------------------------------------------
TFIDF_KWARGS = dict(
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.90,
    max_features=50_000,
    sublinear_tf=True,
    lowercase=True,
)
# 200 components made the refit on 119,849 reviews peak at ~1.9 GB and the
# process was OOM-killed on the project's 2 GB machine. 100 halves the dense
# matrix and lets every SVD-space model finish; the cost is a little text
# detail, and it is stated in the README.
SVD_COMPONENTS = 100

NUMERIC_FEATURES = [
    "char_len", "word_count", "avg_word_len",
    "exclamation_count", "question_count", "upper_ratio", "digit_ratio",
]
