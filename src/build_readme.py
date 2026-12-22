"""Inject the real results table and figures into README.md (between the markers)."""
from __future__ import annotations

from src import config
from src.utils import get_logger, load_json

log = get_logger("build_readme")
START, END = "<!--RESULTS-->", "<!--/RESULTS-->"


def main() -> None:
    final = load_json(config.REPORTS / "final_model.json")
    table = (config.REPORTS / "results_table.md").read_text(encoding="utf-8").strip()
    clean = load_json(config.CLEANING_REPORT)["target"]
    sel = final.get("selection", {})
    baselines = {r["model"]: r for r in load_json(config.REPORTS / "baselines.json")}
    best_model = sel.get("best_by_metric", final["model"])
    # The tuned test score of that model, not its untuned baseline: the
    # calibrated alternative is fitted on the tuned pipeline, so the cost of
    # calibrating it has to be measured against the tuned number.
    tuning = {t["model"]: t for t in load_json(config.REPORTS / "tuning.json")}
    best_test = tuning.get(best_model, {}).get("test", {}).get("f1_macro")
    if best_test is None:
        best_test = baselines.get(best_model, {}).get("test", {}).get("f1_macro", float("nan"))
    calibrated = sel.get("calibrated_alternative", {})
    cal_f1 = calibrated.get("test_f1_macro", float("nan"))
    cal_cost = best_test - cal_f1 if calibrated else float("nan")
    gap = abs(sel.get("best_by_metric_val_f1", 0) - final["validation"]["f1_macro"])

    block = f"""{START}
## Results (held-out test set, {final['test_rows']:,} reviews)

**Winner: {final['model']}** — accuracy **{final['test']['accuracy']:.4f}**,
macro-F1 **{final['test']['f1_macro']:.4f}**, macro ROC-AUC
**{final['test']['roc_auc_ovr_macro']:.4f}**.
Chosen on the validation split (macro-F1 {final['validation']['f1_macro']:.4f}), never on the test split.

*Selection rule (implemented in `src/finalize.py`):* rank the tuned models by
validation macro-F1 (only the tuned models are ranked, and only Logistic
Regression and SVM were tuned, see section 7), then require the deployed artifact to report a probability
(the GUI shows a confidence score), so only models with native `predict_proba`
are eligible; among them, take the best validation macro-F1.

The top model by raw validation score was
**{sel.get('best_by_metric', 'n/a')}** (validation macro-F1
{sel.get('best_by_metric_val_f1', 0):.4f}, tuned test macro-F1
{best_test:.4f}), {gap:.4f} above the winner on validation. It has no `predict_proba`, and
calibrating it on the validation split cost it
{cal_cost:.4f} macro-F1 on the test set (down to {cal_f1:.4f}), so it is
reported as the strongest raw classifier and not as the deployed model.

{table}

Per-class scores of the winner:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
""" + "\n".join(
        f"| {c} | {final['test']['per_class'][c]['precision']:.3f} | "
        f"{final['test']['per_class'][c]['recall']:.3f} | "
        f"{final['test']['per_class'][c]['f1']:.3f} | "
        f"{final['test']['per_class'][c]['support']:,} |" for c in config.LABELS) + f"""

![Class distribution](figures/01_class_distribution.png)
![Model comparison](figures/04_model_comparison.png)
![Confusion matrix](figures/05_confusion_matrix.png)
![ROC curves](figures/06_roc_curves.png)

The neutral class is the hard part: recall {final['test']['per_class']['Neutral']['recall']:.3f}
against {final['test']['per_class']['Positive']['recall']:.3f} for Positive. That is what
{clean['class_share_pct']['Neutral']}% Neutral reviews in the data buys you, and it is the honest
limitation of this model.
{END}"""

    readme = config.ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        text = head + block + tail
    else:
        text = text.replace("<!--RESULTS-->", block)
    readme.write_text(text, encoding="utf-8")
    log.info("README updated with the results table")


if __name__ == "__main__":
    main()
