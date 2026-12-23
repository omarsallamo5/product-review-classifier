"""GridSearchCV hyper-parameter tuning for every model.

Every classification model in ``src/models.py`` is searched, including the
classic Gradient Boosting and the ID3-style tree.

The search runs on a stratified 12,000-review sample of the training split with
3-fold cross-validation (``config.N_TUNE_SEARCH``); the tuned pipeline is then
refit on the full training split and scored on the validation and test splits.
The sample is a documented compute decision on a single-CPU / 2 GB machine, and
it is the same sample for every model, so the comparison stays fair. The grids
are deliberately small for the same reason; each model's grid is in ``GRIDS``
below and every combination that ran is in ``reports/tuning_grid.csv``.

Usage
-----
    python -m src.tune                # every model
    python -m src.tune --models "Logistic Regression"
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src import config, data, evaluate, models
from src.utils import dump_json, get_logger, load_json, set_seed

log = get_logger("tune")

GRIDS = {
    # Small grids on purpose: twelve models x 3 folds on a single-CPU / 2 GB
    # machine. Every grid is scored on macro-F1 with stratified 3-fold CV on the
    # same 12,000-review search sample (config.N_TUNE_SEARCH), so the models are
    # comparable even though the grids are not equally large.
    "Logistic Regression": {
        "clf__C": [0.5, 1.0],
        "pre__tfidf__stop_words": [None, "english"],
    },
    "SVM": {
        "clf__C": [0.1, 0.5, 1.0],
    },
    "Naive Bayes": {
        "clf__alpha": [0.1, 0.3, 1.0],
        "pre__tfidf__ngram_range": [(1, 1), (1, 2)],
    },
    "K-Nearest Neighbours": {
        "clf__n_neighbors": [15, 25],
        "pre__svd__n_components": [50, 100],
    },
    "Decision Tree": {
        "clf__max_depth": [20, 40],
        "clf__min_samples_leaf": [2, 40],
    },
    "ID3": {
        "clf__max_depth": [20, 40],
        "clf__min_samples_leaf": [2, 40],
    },
    "Random Forest": {
        # min_samples_leaf below 5 makes 150 trees on 119,849 reviews exceed the
        # 2 GB budget (measured: OOM kill), so the grid starts at 5.
        "clf__max_features": ["sqrt", 0.05],
        "clf__min_samples_leaf": [5, 20],
    },
    "Gradient Boosting": {
        "clf__base__n_estimators": [100, 200],
    },
    "Neural Network": {
        "clf__base__alpha": [1e-4, 1e-3],
    },
    "HistGradientBoosting": {
        "clf__max_iter": [200, 400],
        "clf__learning_rate": [0.05, 0.1],
    },
    "LightGBM": {
        "clf__n_estimators": [300, 600],
        "clf__learning_rate": [0.05, 0.1],
    },
    "ExtraTrees": {
        "clf__min_samples_leaf": [5, 20],
        "clf__max_features": ["sqrt", 0.05],
    },
}


def run(names=None, cv: int = 3, n_tune: int | None = None, out: str = "tuning"):
    set_seed(config.SEED)
    frame = data.sample_dataset()
    train = frame[frame.split == "train"]
    per_class = (n_tune or config.N_TUNE_SEARCH) // len(config.LABELS)
    tune_rows = [g.sample(n=min(len(g), per_class), random_state=config.SEED)
                 for _, g in train.groupby("label")]
    tune_idx = pd.concat(tune_rows).index
    X_tune = train.loc[tune_idx, config.CLEAN_TEXT_COL].reset_index(drop=True)
    y_tune = train.loc[tune_idx, "label"].reset_index(drop=True)

    X_train = train[config.CLEAN_TEXT_COL].reset_index(drop=True)
    y_train = train["label"].reset_index(drop=True)
    test = frame[frame.split == "test"]
    X_test = test[config.CLEAN_TEXT_COL].reset_index(drop=True)
    y_test = test["label"].reset_index(drop=True)
    val = frame[frame.split == "val"]
    X_val = val[config.CLEAN_TEXT_COL].reset_index(drop=True)
    y_val = val["label"].reset_index(drop=True)

    log.info("tuning on %s rows, refit on %s, test on %s", len(X_tune), len(X_train), len(X_test))
    names = names or list(GRIDS)
    skipped = [n for n in names if n not in GRIDS]
    if skipped:
        log.info("not tuned by design: %s", skipped)
        names = [n for n in names if n in GRIDS]
    out_path = config.REPORTS / f"{out}.json"
    results = load_json(out_path) if out_path.exists() else []
    done = {r["model"] for r in results}
    names = [n for n in names if n not in done]
    if results:                                # resume: keep finished models
        log.info("resuming: %s already done, %s to go", len(done), len(names))
    rows = []
    if (config.REPORTS / f"{out}_grid.csv").exists():
        rows = [pd.read_csv(config.REPORTS / f"{out}_grid.csv")]
    for name in names:
        grid = GRIDS[name]
        pipe = models.build_pipeline(name)
        n_combos = int(np.prod([len(v) for v in grid.values()]))
        log.info("=== %s: %s combos x %s folds = %s fits", name, n_combos, cv, n_combos * cv)
        search = GridSearchCV(pipe, grid, scoring="f1_macro", cv=StratifiedKFold(
            n_splits=cv, shuffle=True, random_state=config.SEED), n_jobs=1, refit=True,
            return_train_score=False, error_score="raise")
        start = time.perf_counter()
        search.fit(X_tune, y_tune)
        tune_seconds = round(time.perf_counter() - start, 1)

        cv_table = pd.DataFrame(search.cv_results_)[
            ["params", "mean_test_score", "std_test_score", "rank_test_score",
             "mean_fit_time"]]
        cv_table["model"] = name
        rows.append(cv_table)

        start = time.perf_counter()
        search.best_estimator_.fit(X_train, y_train)
        refit_seconds = round(time.perf_counter() - start, 1)
        val_metrics = evaluate.compute_metrics(
            y_val, search.best_estimator_.predict(X_val),
            evaluate.scores_for_auc(search.best_estimator_, X_val), name)
        test_metrics = evaluate.compute_metrics(
            y_test, search.best_estimator_.predict(X_test),
            evaluate.scores_for_auc(search.best_estimator_, X_test), name)

        record = {
            "model": name,
            "best_params": {k: str(v) for k, v in search.best_params_.items()},
            "best_cv_f1_macro": float(search.best_score_),
            "cv_f1_macro_std": float(search.cv_results_["std_test_score"][search.best_index_]),
            "n_combinations": n_combos,
            "n_fits": n_combos * cv,
            "search_rows": int(len(X_tune)),
            "search_sample": "stratified sample of the training split (config.N_TUNE_SEARCH)",
            "tuning_seconds": tune_seconds,
            "refit_seconds": refit_seconds,
            "val_f1_macro": val_metrics["f1_macro"],
            "test": test_metrics,
        }
        results = [r for r in results if r["model"] != name] + [record]
        dump_json(results, config.REPORTS / f"{out}.json")
        pd.concat(rows, ignore_index=True).to_csv(config.REPORTS / f"{out}_grid.csv", index=False)
        log.info("%-22s best_cv=%.4f val=%.4f test_f1=%.4f acc=%.4f (%.0fs)",
                 name, record["best_cv_f1_macro"], record["val_f1_macro"],
                 test_metrics["f1_macro"], test_metrics["accuracy"], tune_seconds)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--cv", type=int, default=3)
    parser.add_argument("--n-tune", type=int, default=None,
                        help="search sample size (default config.N_TUNE_SEARCH)")
    parser.add_argument("--out", default="tuning")
    args = parser.parse_args()
    run(args.models, args.cv, args.n_tune, args.out)


if __name__ == "__main__":
    main()
