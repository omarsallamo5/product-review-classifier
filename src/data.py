"""Dataset loading and the stratified modelling sample.

The cleaned corpus (~0.5M rows) is streamed rather than loaded whole so the
project runs on a small machine.  ``sample_dataset`` draws a fixed-size
stratified sample per split and writes it once; every later stage reads that
file, so all models see exactly the same rows.
"""
from __future__ import annotations

import csv
import gzip
import random
from collections import Counter, defaultdict

import pandas as pd

from src import config
from src.utils import dump_json, get_logger

log = get_logger("data")

SAMPLE_FILE = config.DATA_PROCESSED / "model_sample.csv.gz"
SAMPLE_STATS = config.REPORTS / "sample_stats.json"


def _count_buckets(path) -> Counter:
    counts = Counter()
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            counts[(row["split"], row["label"])] += 1
    return counts


def sample_dataset(force: bool = False) -> pd.DataFrame:
    """Draw a fixed-size sample of each split, keeping the class proportions.

    Sampling keeps the *natural* class distribution on purpose: the imbalance
    (about 78% Positive vs 7.6% Neutral) is part of the problem the project has
    to solve, so the training sample must not silently flatten it.  Imbalance is
    handled with class weights and measured with macro metrics instead.
    """
    if SAMPLE_FILE.exists() and not force:
        # only the columns the models need: the raw text column doubles the
        # memory footprint and is not used for training
        return pd.read_csv(SAMPLE_FILE, usecols=["text_clean", "label", "split", "word_count"])

    targets = {"train": config.N_TRAIN, "val": config.N_VAL, "test": config.N_TEST}
    counts = _count_buckets(config.CLEAN_FILE)
    split_counts = Counter()
    for (split, _label), n in counts.items():
        split_counts[split] += n
    rates = {split: min(1.0, targets[split] / split_counts[split]) for split in targets}
    log.info("sampling rates: %s", {k: round(v, 4) for k, v in rates.items()})

    rng = random.Random(config.SEED)
    kept = defaultdict(list)
    with gzip.open(config.CLEAN_FILE, "rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if rng.random() < rates[row["split"]]:
                kept[row["split"]].append(row)

    parts = []
    for split, target in targets.items():
        rows = kept[split]
        frame = pd.DataFrame(rows)
        if len(frame) > target:                    # trim to the exact size, class-proportionally
            frame = pd.concat([
                g.head(int(round(len(g) / len(rows) * target)))
                for _, g in frame.groupby("label")])
        parts.append(frame)
    frame = pd.concat(parts, ignore_index=True)
    frame = frame.sample(frac=1.0, random_state=config.SEED).reset_index(drop=True)
    frame.to_csv(SAMPLE_FILE, index=False)

    stats = {
        "sample_file": str(SAMPLE_FILE),
        "rows": int(len(frame)),
        "per_split": frame["split"].value_counts().to_dict(),
        "per_split_class": frame.groupby(["split", "label"]).size().unstack().to_dict(),
        "class_share_pct": (frame["label"].value_counts(normalize=True) * 100).round(2).to_dict(),
        "share_of_cleaned_corpus_pct": round(len(frame) / sum(counts.values()) * 100, 2),
    }
    dump_json(stats, SAMPLE_STATS)
    log.info("wrote %s sampled rows to %s", len(frame), SAMPLE_FILE)
    return frame


def get_xy(split: str) -> tuple[pd.Series, pd.Series]:
    frame = sample_dataset()
    sub = frame[frame["split"] == split]
    return sub[config.CLEAN_TEXT_COL].reset_index(drop=True), sub["label"].reset_index(drop=True)
