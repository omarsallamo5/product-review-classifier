"""Does class balancing actually help? Same model, three strategies.

1. ``no weighting``    - plain Logistic Regression (accuracy looks great)
2. ``class weights``   - class_weight='balanced' (what the project uses)
3. ``undersampling``   - majority classes cut down to the size of the neutral class

    python -m src.imbalance_experiment
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import Pipeline

from src import config, data
from src.features import ToFrame, build_text_preprocessor
from src.utils import dump_json, get_logger, set_seed

log = get_logger("imbalance")


def evaluate(pipe, X_test, y_test, name, seconds) -> dict:
    pred = pipe.predict(X_test)
    recalls = recall_score(y_test, pred, labels=config.LABELS, average=None, zero_division=0)
    return {
        "strategy": name,
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1_macro": float(f1_score(y_test, pred, average="macro")),
        "recall_negative": float(recalls[0]),
        "recall_neutral": float(recalls[1]),
        "recall_positive": float(recalls[2]),
        "train_seconds": seconds,
    }


def main() -> None:
    set_seed(config.SEED)
    frame = data.sample_dataset()
    train, test = frame[frame.split == "train"], frame[frame.split == "test"]
    X_train = train[config.CLEAN_TEXT_COL]
    y_train = train["label"]
    X_test = test[config.CLEAN_TEXT_COL]
    y_test = test["label"]

    results = []

    for name, weights in (("no weighting", None), ("class weights (balanced)", "balanced")):
        pipe = Pipeline([
            ("frame", ToFrame()),
            ("pre", build_text_preprocessor()),
            ("clf", LogisticRegression(max_iter=2000, class_weight=weights,
                                       random_state=config.SEED)),
        ])
        start = time.perf_counter()
        pipe.fit(X_train, y_train)
        results.append(evaluate(pipe, X_test, y_test, name, round(time.perf_counter() - start, 1)))
        log.info("%s -> macro-F1 %.4f", name, results[-1]["f1_macro"])

    # undersample the two majority classes to the size of Neutral
    n_minor = int((y_train == "Neutral").sum())
    parts = [train[train.label == "Neutral"]]
    for label in ("Negative", "Positive"):
        parts.append(train[train.label == label].sample(n=n_minor, random_state=config.SEED))
    balanced = pd.concat(parts).sample(frac=1.0, random_state=config.SEED)
    pipe = Pipeline([
        ("frame", ToFrame()),
        ("pre", build_text_preprocessor()),
        ("clf", LogisticRegression(max_iter=2000, random_state=config.SEED)),
    ])
    start = time.perf_counter()
    pipe.fit(balanced[config.CLEAN_TEXT_COL], balanced["label"])
    results.append(evaluate(pipe, X_test, y_test, "undersampling majority", round(time.perf_counter() - start, 1)))
    log.info("undersampling -> macro-F1 %.4f (trained on %s rows)", results[-1]["f1_macro"], len(balanced))

    dump_json({"results": results, "rows_used": {
        "full_train": int(len(train)), "undersampled": int(len(balanced))}},
        config.REPORTS / "imbalance_experiment.json")
    for r in results:
        print(r)


if __name__ == "__main__":
    main()
