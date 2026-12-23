"""Fit the winning tuned model on the full training split, save it, and score it.

The winner is chosen on the validation split (never the test split) as the
tuned model with the best macro-F1, which is the right headline metric here
because the classes are imbalanced.

Outputs
-------
    models/best_model.joblib        the deployable pipeline (used by the GUI)
    reports/final_model.json        test metrics, ROC curves, top features
    reports/results_table.md        markdown table for the README
"""
from __future__ import annotations

import time

import joblib
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
import pandas as pd

from src import config, data, evaluate, models
from src.features import top_features
from src.utils import dump_json, get_logger, load_json, set_seed
from src.tune import GRIDS

log = get_logger("finalize")


def main() -> None:
    set_seed(config.SEED)
    tuning = load_json(config.REPORTS / "tuning.json")
    baselines = {r["model"]: r for r in load_json(config.REPORTS / "baselines.json")}

    # ------------------------------------------------------------------
    # Selection rule (documented in the README and the report):
    #   1. rank the tuned models by validation macro-F1;
    #   2. the deployed artifact must be able to report a probability
    #      (predict_proba) because the GUI shows a confidence score, so only
    #      models that do that natively are eligible;
    #   3. among them, take the best validation macro-F1.
    # The model that wins step 1 but fails step 2 is reported separately, with
    # the cost of calibrating it measured on the test split (see below).
    # ------------------------------------------------------------------
    calibrated_alternative = {}
    ranked = sorted(tuning, key=lambda r: -r["val_f1_macro"])
    best = ranked[0]
    with_proba = [r for r in ranked
                  if hasattr(models.build_pipeline(r["model"]).named_steps["clf"], "predict_proba")]
    winner = with_proba[0] if with_proba else best
    tolerance = max(best["cv_f1_macro_std"], 0.01)
    name = winner["model"]
    log.info("best by validation macro-F1: %s (%.4f); models with native probabilities: %s "
             "-> deployed winner %s", best["model"], best["val_f1_macro"],
             [r["model"] for r in with_proba], name)

    frame = data.sample_dataset()
    train, test, val = (frame[frame.split == s] for s in ("train", "test", "val"))
    X_train = train[config.CLEAN_TEXT_COL].reset_index(drop=True)
    y_train = train["label"].reset_index(drop=True)
    X_test = test[config.CLEAN_TEXT_COL].reset_index(drop=True)
    y_test = test["label"].reset_index(drop=True)
    X_val = val[config.CLEAN_TEXT_COL].reset_index(drop=True)
    y_val = val["label"].reset_index(drop=True)

    # rebuild the tuned pipeline from the stored best parameters
    raw_params = dict(winner["best_params"])
    parsed = {}
    for key, value in raw_params.items():
        if isinstance(value, str):
            try:
                value = eval(value, {"__builtins__": {}}, {})  # tuples / None / numbers
            except Exception:
                pass
        parsed[key] = value
    pipe = models.build_pipeline(name, **{k.split("clf__", 1)[1]: v
                                          for k, v in parsed.items() if k.startswith("clf__")})
    pre_params = {k: v for k, v in parsed.items() if not k.startswith("clf__")}
    if pre_params:
        pipe.set_params(**pre_params)

    start = time.perf_counter()
    pipe.fit(X_train, y_train)
    train_seconds = round(time.perf_counter() - start, 1)

    # The GUI shows a confidence score, so the deployed artifact must expose
    # predict_proba.  A linear SVM only gives decision scores, so it is
    # calibrated on the VALIDATION split (never the test split) with a
    # sigmoid.  The test numbers reported below are the calibrated model's.
    deployed = pipe
    calibration = None
    if not hasattr(pipe, "predict_proba"):
        from sklearn.calibration import CalibratedClassifierCV
        try:
            from sklearn.frozen import FrozenEstimator
            calibrated = CalibratedClassifierCV(FrozenEstimator(pipe), method="sigmoid")
        except Exception:
            calibrated = CalibratedClassifierCV(pipe, cv="prefit", method="sigmoid")
        calibrated.fit(X_val, y_val)
        deployed = calibrated
        calibration = {"method": "sigmoid", "fitted_on": "validation split",
                       "rows": int(len(X_val))}
        log.info("calibrated %s on %s validation rows", name, len(X_val))

    y_pred = deployed.predict(X_test)
    y_score = evaluate.scores_for_auc(deployed, X_test)
    metrics = evaluate.compute_metrics(y_test, y_pred, y_score, name)
    val_pred = pipe.predict(X_val)
    val_metrics = evaluate.compute_metrics(y_val, val_pred, evaluate.scores_for_auc(pipe, X_val), name)

    joblib.dump(deployed, config.MODELS / "best_model.joblib", compress=3)

    payload = {
        "model": name,
        "selection": {
            "rule": ("rank by validation macro-F1; the deployed artifact must report "
                     "a probability (the GUI shows a confidence score), so only models "
                     "with native predict_proba are eligible; among them, take the best "
                     "validation macro-F1. The model that wins the ranking but has no "
                     "native probabilities is reported with the measured cost of "
                     "calibrating it."),
            "best_by_metric": best["model"],
            "best_by_metric_val_f1": best["val_f1_macro"],
            "winner_val_f1": winner["val_f1_macro"],
            "tolerance": tolerance,
            "models_with_native_probabilities": [r["model"] for r in with_proba],
            "calibrated_alternative": calibrated_alternative,
        },
        "best_params": raw_params,
        "selection_metric": "validation macro-F1",
        "validation": {k: v for k, v in val_metrics.items() if k not in ("report_text", "per_class")},
        "test": metrics,
        "train_seconds": train_seconds,
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "roc_curves": evaluate.roc_curves(y_test, y_score),
        "confusion_labels": config.LABELS,
        "artifact": str(config.MODELS / "best_model.joblib"),
        "calibration": calibration,
    }

    # top TF-IDF words per class, when the winner is a linear model
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "coef_") and hasattr(pipe.named_steps["pre"], "named_transformers_"):
        vectorizer = pipe.named_steps["pre"].named_transformers_["tfidf"]
        n_tfidf = len(vectorizer.get_feature_names_out())
        payload["top_features"] = top_features(vectorizer, clf, config.LABELS)
        log.info("extracted top features over %s TF-IDF columns", n_tfidf)

    # a few real test reviews with their prediction, for the report
    rng = np.random.RandomState(config.SEED)
    idx = rng.choice(len(X_test), size=8, replace=False)
    payload["examples"] = [
        {"text": X_test.iloc[i][:280], "true": y_test.iloc[i], "predicted": y_pred[i]}
        for i in idx
    ]
    payload["selection"]["calibrated_alternative"] = calibrated_alternative
    dump_json(payload, config.REPORTS / "final_model.json")

    # machine-generated record of every search: sample size, grid size, fits,
    # search time and refit time, so the compute claims are checkable from a file
    summary = {
        "search_sample_rows": int(tuning[0].get("search_rows", config.N_TUNE_SEARCH)),
        "search_cv_folds": 3,
        "scoring": "macro-F1",
        "models": [
            {
                "model": t["model"],
                "search_rows": int(t.get("search_rows", config.N_TUNE_SEARCH)),
                "n_combinations": t["n_combinations"],
                "n_fits": t["n_fits"],
                "tuning_seconds": t["tuning_seconds"],
                "refit_seconds": t["refit_seconds"],
                "best_params": t["best_params"],
                "cv_f1_macro": t["best_cv_f1_macro"],
                "val_f1_macro": t["val_f1_macro"],
                "test_f1_macro": t["test"]["f1_macro"],
            }
            for t in tuning
        ],
    }
    dump_json(summary, config.REPORTS / "tuning_summary.json")

    # markdown table for the README: every model was tuned, so the table is the
    # tuned results, one row per model, straight from reports/tuning.json
    # The course requires exactly four models: SVM, Naive Bayes, Logistic
    # Regression and Decision Trees. Everything else is beyond the requirement.
    REQUIRED = {"SVM", "Naive Bayes", "Logistic Regression", "Decision Tree"}
    rows = []
    for t in tuning:
        rows.append({
            "Course": "required" if t["model"] in REQUIRED else "bonus",
            "Model": models.MODEL_SPECS[t["model"]]["label"],
            "Accuracy": t["test"]["accuracy"],
            "Macro-F1": t["test"]["f1_macro"],
            "Macro-AUC": t["test"]["roc_auc_ovr_macro"],
            "Val F1": t["val_f1_macro"],
            "CV F1": t["best_cv_f1_macro"],
            "Search s": t["tuning_seconds"],
        })
    table = pd.DataFrame(rows)
    table["_order"] = (table["Course"] != "required").astype(int)   # required rows first
    table = table.sort_values(["_order", "Val F1"], ascending=[True, False])
    md = ["| Course | Model | Accuracy | Macro-F1 | Macro-AUC | Val macro-F1 | CV macro-F1 | Search s |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        md.append(f"| **{r['Course']}** | {r['Model']} | {r['Accuracy']:.4f} | {r['Macro-F1']:.4f} | "
                  f"{r['Macro-AUC']:.4f} | {r['Val F1']:.4f} | {r['CV F1']:.4f} | "
                  f"{r['Search s']:.0f} |")
    (config.REPORTS / "results_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # For the report: what would it cost to calibrate the best model that has no
    # native probabilities? Run LAST, after every artifact is on disk, because
    # the SVM refit is the heaviest step in the pipeline and on a 2 GB machine it
    # can be OOM-killed. If it dies, the results above are already saved.
    if best["model"] != name and not hasattr(
            models.build_pipeline(best["model"]).named_steps["clf"], "predict_proba"):
        try:
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.frozen import FrozenEstimator
            alt = models.build_pipeline(best["model"])
            parsed_alt = {}
            for key, value in dict(best["best_params"]).items():
                if isinstance(value, str):
                    try:
                        value = eval(value, {"__builtins__": {}}, {})
                    except Exception:
                        pass
                parsed_alt[key] = value
            alt.set_params(**parsed_alt)
            alt.fit(X_train, y_train)
            cal = CalibratedClassifierCV(FrozenEstimator(alt), method="sigmoid")
            cal.fit(X_val, y_val)
            alt_pred = cal.predict(X_test)
            payload["selection"]["calibrated_alternative"] = {
                "model": best["model"],
                "test_f1_macro": float(f1_score(y_test, alt_pred, average="macro")),
                "test_accuracy": float(accuracy_score(y_test, alt_pred)),
                "fitted_on": "validation split, refit on the full training split",
            }
            dump_json(payload, config.REPORTS / "final_model.json")
            log.info("calibrated alternative %s -> test macro-F1 %.4f",
                     best["model"], payload["selection"]["calibrated_alternative"]["test_f1_macro"])
        except Exception as exc:            # never let the report block the build
            log.warning("calibration of the alternative failed: %s", exc)

    log.info("winner %s | test accuracy %.4f macro-F1 %.4f AUC %.4f", name,
             metrics["accuracy"], metrics["f1_macro"], metrics["roc_auc_ovr_macro"])


if __name__ == "__main__":
    main()
