"""Train every model on the same data, cross-validate, and score it.

Usage
-----
    python -m src.train                 # all models, full configured sizes
    python -m src.train --models "Logistic Regression" "SVM"
    python -m src.train --n-train 20000 --cv 2      # quick benchmark

Outputs
-------
    reports/baselines.json              metrics for every model
    reports/model_comparison.csv        the comparison table
    reports/predictions_<slug>.npz      validation/test scores of the best models
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from src import config, data, evaluate, models
from src.utils import dump_json, get_logger, load_json, set_seed

log = get_logger("train")

SCORING = {"accuracy": "accuracy", "f1_macro": "f1_macro", "roc_auc": "roc_auc_ovr"}


def slugify(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_").replace("(", "").replace(")", "")


def cross_validate_model(pipe, X, y, cv: int) -> dict:
    """Explicit stratified k-fold loop.

    Written by hand instead of ``cross_validate`` so that ROC-AUC can be
    computed from probabilities *or* decision scores: the linear SVM exposes no
    ``predict_proba``, and scikit-learn's built-in ``roc_auc_ovr`` scorer
    refuses to score it.
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=config.SEED)
    accs, f1s, aucs = [], [], []
    start = time.perf_counter()
    for train_idx, valid_idx in skf.split(X, y):
        model = clone(pipe)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        y_pred = model.predict(X.iloc[valid_idx])
        y_true = y.iloc[valid_idx]
        accs.append(accuracy_score(y_true, y_pred))
        f1s.append(f1_score(y_true, y_pred, average="macro"))
        aucs.append(evaluate.macro_ovr_auc(y_true, evaluate.scores_for_auc(model, X.iloc[valid_idx])))
    return {
        "cv_folds": cv,
        "cv_seconds": round(time.perf_counter() - start, 1),
        "cv_accuracy_mean": float(np.mean(accs)),
        "cv_accuracy_std": float(np.std(accs)),
        "cv_f1_macro_mean": float(np.mean(f1s)),
        "cv_f1_macro_std": float(np.std(f1s)),
        "cv_roc_auc_macro_mean": float(np.mean(aucs)),
        "cv_roc_auc_macro_std": float(np.std(aucs)),
    }


def run(names=None, n_train=None, cv=3, out_name="baselines"):
    set_seed(config.SEED)
    frame = data.sample_dataset()
    if n_train:
        frame = pd.concat([
            frame[frame.split == "train"].groupby("label").head(n_train // 3),
            frame[frame.split != "train"],
        ], ignore_index=True)

    X_train = frame.loc[frame.split == "train", config.CLEAN_TEXT_COL].reset_index(drop=True)
    y_train = frame.loc[frame.split == "train", "label"].reset_index(drop=True)
    X_val = frame.loc[frame.split == "val", config.CLEAN_TEXT_COL].reset_index(drop=True)
    y_val = frame.loc[frame.split == "val", "label"].reset_index(drop=True)
    X_test = frame.loc[frame.split == "test", config.CLEAN_TEXT_COL].reset_index(drop=True)
    y_test = frame.loc[frame.split == "test", "label"].reset_index(drop=True)
    log.info("train=%s val=%s test=%s", len(X_train), len(X_val), len(X_test))

    # a stratified subset for cross-validation / grid search (documented)
    tune_idx = pd.concat([
        g.sample(n=min(len(g), config.N_TUNE // len(config.LABELS)), random_state=config.SEED)
        for _, g in pd.DataFrame({"y": y_train, "i": y_train.index}).groupby("y")
    ])["i"].values
    X_tune, y_tune = X_train.loc[tune_idx], y_train.loc[tune_idx]
    log.info("tuning subset=%s", len(X_tune))

    names = names or list(models.MODEL_SPECS)
    out_path = config.REPORTS / f"{out_name}.json"
    results = load_json(out_path) if out_path.exists() else []
    done = {r["model"] for r in results}
    names = [n for n in names if n not in done]
    if results:                                # resume: keep finished models
        log.info("resuming: %s already done, %s to go", len(done), len(names))
    for name in names:
        log.info("=== %s", name)
        pipe = models.build_pipeline(name)
        record = {"model": name, "label": models.MODEL_SPECS[name]["label"],
                  "feature_space": models.MODEL_SPECS[name]["space"],
                  "bonus": models.MODEL_SPECS[name].get("bonus", False)}
        record.update(cross_validate_model(pipe, X_tune, y_tune, cv))

        start = time.perf_counter()
        pipe.fit(X_train, y_train)
        record["train_seconds"] = round(time.perf_counter() - start, 1)

        start = time.perf_counter()
        y_val_pred = pipe.predict(X_val)
        record["predict_seconds_per_1k"] = round(
            (time.perf_counter() - start) / max(len(X_val), 1) * 1000, 2)

        val_metrics = evaluate.compute_metrics(y_val, y_val_pred,
                                              evaluate.scores_for_auc(pipe, X_val), name)
        y_test_pred = pipe.predict(X_test)
        test_metrics = evaluate.compute_metrics(y_test, y_test_pred,
                                                evaluate.scores_for_auc(pipe, X_test), name)

        record["val"] = {k: v for k, v in val_metrics.items() if k not in ("report_text", "per_class")}
        record["test"] = test_metrics
        results = [r for r in results if r["model"] != name] + [record]
        log.info("%-22s val_f1=%.4f test_acc=%.4f test_f1=%.4f auc=%.4f",
                 name, val_metrics["f1_macro"], test_metrics["accuracy"],
                 test_metrics["f1_macro"], test_metrics["roc_auc_ovr_macro"])

        dump_json(results, config.REPORTS / f"{out_name}.json")
        table = evaluate.comparison_table([{**{k: r[k] for k in ("model", "train_seconds",
                                                                  "predict_seconds_per_1k")},
                                            **{k: r["test"][k] for k in
                                               ("accuracy", "balanced_accuracy", "precision_macro",
                                                "recall_macro", "f1_macro", "f1_weighted",
                                                "roc_auc_ovr_macro", "cohen_kappa")}}
                                           for r in results])
        table.to_csv(config.REPORTS / f"{out_name}.csv", index=False)

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--n-train", type=int, default=None)
    parser.add_argument("--cv", type=int, default=3)
    parser.add_argument("--out", default="baselines")
    args = parser.parse_args()
    run(args.models, args.n_train, args.cv, args.out)


if __name__ == "__main__":
    main()
