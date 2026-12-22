"""Learning curve for the winning model family + SVD variance (report figures)."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

from src import config, data, models
from src.features import build_text_preprocessor
from src.utils import dump_json, get_logger, set_seed

log = get_logger("learning_curve")
SIZES = [5_000, 10_000, 20_000, 40_000, 80_000, 120_000]


def main() -> None:
    set_seed(config.SEED)
    frame = data.sample_dataset()
    train = frame[frame.split == "train"]
    test = frame[frame.split == "test"]
    X_test = test[config.CLEAN_TEXT_COL].reset_index(drop=True)
    y_test = test["label"].reset_index(drop=True)

    scores = {"model": "Logistic Regression", "sizes": [], "f1_macro": [], "accuracy": [], "seconds": []}
    from sklearn.metrics import accuracy_score, f1_score
    for size in SIZES:
        if size > len(train):
            continue
        sub = pd.concat([g.sample(n=min(len(g), size // len(config.LABELS)),
                                  random_state=config.SEED)
                         for _, g in train.groupby("label")])
        start = time.perf_counter()
        pipe = models.build_pipeline("Logistic Regression")
        pipe.fit(sub[config.CLEAN_TEXT_COL], sub["label"])
        pred = pipe.predict(X_test)
        scores["sizes"].append(int(len(sub)))
        scores["f1_macro"].append(float(f1_score(y_test, pred, average="macro")))
        scores["accuracy"].append(float(accuracy_score(y_test, pred)))
        scores["seconds"].append(round(time.perf_counter() - start, 1))
        log.info("size=%s f1=%.4f acc=%.4f", len(sub), scores["f1_macro"][-1], scores["accuracy"][-1])
    dump_json(scores, config.REPORTS / "learning_curve.json")

    # SVD explained variance on a 30k subset (shape of the spectrum is stable)
    sub = pd.concat([g.sample(n=min(len(g), 10_000), random_state=config.SEED)
                     for _, g in train.groupby("label")])
    X = build_text_preprocessor().fit_transform(sub[[config.CLEAN_TEXT_COL]])
    svd = TruncatedSVD(n_components=config.SVD_COMPONENTS, random_state=config.SEED).fit(X)
    cumulative = np.cumsum(svd.explained_variance_ratio_)
    dump_json({"components": config.SVD_COMPONENTS,
               "cumulative": [round(float(x), 4) for x in cumulative]},
              config.REPORTS / "svd_variance.json")
    log.info("SVD %s components explain %.3f of the variance",
             config.SVD_COMPONENTS, cumulative[-1])


if __name__ == "__main__":
    main()
