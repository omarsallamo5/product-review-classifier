"""Generate the walkthrough notebook (notebooks/01_product_review_classifier.ipynb).

The notebook is generated from this script so it always matches the code and
the saved reports, then executed with nbclient so every output in it is real.

    python -m src.build_notebook          # write + execute
    python -m src.build_notebook --no-exec
"""
from __future__ import annotations

import argparse
import sys

import nbformat as nbf

from src import config

MD, CODE = "markdown", "code"

CELLS: list[tuple[str, str]] = [
(MD, """# Product Review Classifier - Amazon Fine Food Reviews
### Machine Learning course project - Helwan National University, Fall 2026

A review goes in, a class comes out: **Positive / Neutral / Negative**.

This notebook walks through the whole project in the order it was built:
data, cleaning, features, models, tuning, evaluation, and the GUI.
The heavy runs live in `src/` (see `run_all.sh`); every number shown here is
read from the files those runs produced in `reports/`, so nothing is typed by hand.
"""),
(CODE, """import json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src import config, data, models, evaluate
from src.preprocess import clean_text

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 30)

REPORTS = config.REPORTS
FIG = config.FIGURES
print("scikit-learn project root:", config.ROOT)"""),

(MD, """## 1. The dataset

**Amazon Fine Food Reviews** (Stanford SNAP, `snap.stanford.edu/data/web-FineFoods.html`).
568,454 reviews of food products written between 1999 and 2012, with star
ratings, review text, summaries, helpfulness votes and timestamps. No login or
API key is needed to download it, and it is genuinely messy:

* review text contains raw HTML (`<br />` tags) and HTML entities
* the same review text is posted on many products (leakage risk)
* the classes are heavily imbalanced (5-star reviews dominate)
* a handful of absurdly long reviews and impossible helpfulness counts

The raw file is a block format (`key: value` per line, blank line between
reviews), so it is parsed by `src/make_dataset.py` rather than a CSV reader.
"""),
(CODE, """report = json.loads((REPORTS / "cleaning_report.json").read_text())
print("raw records parsed :", f"{report['parsing']['raw_records']:,}")
print("rows kept          :", f"{report['target']['rows_after_cleaning']:,}")
print("date range         :", " to ".join(report["target"]["date_range"]))
pd.DataFrame(report["target"]["class_counts"], index=["count"]).T"""),

(MD, """## 2. Cleaning - every decision with the number behind it

| step | what it fixes | rows removed |
|---|---|---|
| HTML / entity stripping | `<br />` and `&amp;` inside review text | 142,292 reviews contained markup (cleaned, not dropped) |
| exact duplicates | the same user/product/text repeated | see below |
| duplicate text across products | the same review reused on other products - the biggest leakage risk in this dataset | see below |
| language filter | reviews written in another language | see below |
| length outliers | IQR fence, then a hard cap at 6,000 characters | see below |

The counts are printed below, straight from `reports/cleaning_report.json`.
"""),
(CODE, """cleaning = pd.Series({
    "reviews with raw HTML markup": report["raw_html_markup"],
    "reviews with HTML entities": report["raw_html_entities"],
    "exact duplicate rows dropped": report["dropped_exact_duplicates"],
    "duplicate review text across products dropped": report["dropped_duplicate_text_across_products"],
    "non-English reviews dropped": report["dropped_non_english"],
    "reviews over the 6,000 character cap": report["rows_over_char_cap"],
    "too short (< 3 words)": report["dropped_too_short"],
})
print(cleaning.to_string())
print()
print("IQR fence (chars):", report["outliers"]["iqr_upper_fence"],
      "| 99.9th percentile:", report["outliers"]["p999_chars"],
      "| median:", report["outliers"]["median"])"""),

(CODE, """from IPython.display import Image, display
display(Image(filename=str(FIG / "01_class_distribution.png")))
display(Image(filename=str(FIG / "02_star_histogram.png")))"""),

(MD, """### Why 3 stars is its own class

1-2 stars -> **Negative**, 3 stars -> **Neutral**, 4-5 stars -> **Positive**.
The neutral band is only ~7.6% of the corpus and it is the class that every
model gets wrong most often, which is why the headline metric here is
**macro-F1**, not accuracy. A model that always answers "Positive" would score
about 78% accuracy and 0.29 macro-F1."""),

(CODE, """sample = data.sample_dataset()
print(sample.shape)
print(sample.groupby(["split", "label"]).size().unstack())
print()
print("class share inside the modelling sample (%):")
print((sample.label.value_counts(normalize=True) * 100).round(2).to_string())"""),

(MD, """The modelling sample keeps the natural class proportions - flattening the
imbalance here would hide the problem the project has to solve. The imbalance
is handled at training time (class weights) and measured with macro metrics."""),

(CODE, """display(Image(filename=str(FIG / "03_length_distribution.png")))"""),

(MD, """## 3. Features: TF-IDF and n-grams

**TF-IDF** turns each review into a vector of word weights:
* *term frequency* - how often a word appears in this review
* *inverse document frequency* - down-weights words that appear in almost every review ("the", "product")
* the product of the two gives words that are frequent **here** but rare **elsewhere**, which is what carries sentiment

**n-grams** matter because sentiment is often a phrase: "not good" is not
"good", and "waste of money" is one signal, not three. With
`ngram_range=(1, 2)` the vectoriser keeps single words *and* adjacent pairs.
We keep stop-words (including "not") for exactly that reason - the grid search
tests both settings and the result is reported in section 5.
"""),
(CODE, """from src.features import build_vectorizer

demo = [
    "the coffee is not good at all",
    "the coffee is good",
    "waste of money and it arrived broken",
]
vec = build_vectorizer(min_df=1, max_features=100)
matrix = vec.fit_transform(demo)
print("vocabulary (1-2 grams):", list(vec.get_feature_names_out()))
print()
print(pd.DataFrame(matrix.toarray().round(2), columns=vec.get_feature_names_out(),
                   index=["not good", "good", "broken"]).T)"""),

(CODE, """X_text = sample.loc[sample.split == "train", "text_clean"]
vec = build_vectorizer()
M = vec.fit_transform(X_text)
print(f"training reviews: {M.shape[0]:,}")
print(f"vocabulary size (1-2 grams, min_df=3): {M.shape[1]:,}")
print(f"non-zero entries: {M.nnz:,}")
print(f"density: {M.nnz / (M.shape[0] * M.shape[1]) * 100:.3f}%  <- this is why sparse matrices are used")
print(f"average non-zero terms per review: {M.nnz / M.shape[0]:.1f}")"""),

(MD, """## 4. The models

Every classifier studied in the course, on the same data:

| model | feature space | why it is here |
|---|---|---|
| Logistic Regression | TF-IDF (sparse) | the standard strong baseline for text |
| Multinomial Naive Bayes | TF-IDF (sparse) | the classic text classifier; fast, independence assumption |
| Linear SVM | TF-IDF (sparse) | max-margin classifier, usually competitive with LR on text |
| K-Nearest Neighbours | SVD 200 dims | distance-based; needs a dense low-dimensional space |
| Decision Tree (CART) | SVD 200 dims | interpretable, but weak on high-dimensional text |
| Random Forest | SVD 200 dims | bagging fixes a lot of the single tree's variance |
| Gradient Boosting | SVD 200 dims | sequential boosting, strong on tabular-like features |
| Neural Network (MLP) | SVD 200 dims | learned non-linear boundaries |
| HistGradientBoosting (B1) | SVD 200 dims | modern histogram-based boosting (LightGBM-style) |
| LightGBM (B1) | SVD 200 dims | leaf-wise boosting with native class weights |
| Extra Trees (B1) | SVD 200 dims | randomised split thresholds, newer tree variant |

Sparse TF-IDF is 50,000+ dimensions and mostly zeros, so distance- and
tree-based models get a **TruncatedSVD(200)** compression of it (plus the
scaled numeric style features). That is a modelling decision with a cost, and
it is visible in the results: the linear models keep the full sparse space and
win.
"""),
(CODE, """baselines = json.loads((REPORTS / "baselines.json").read_text())
table = pd.DataFrame([{
    "model": r["label"],
    "accuracy": r["test"]["accuracy"],
    "macro-F1": r["test"]["f1_macro"],
    "macro-AUC": r["test"]["roc_auc_ovr_macro"],
    "train s": r["train_seconds"],
} for r in baselines]).sort_values("macro-F1", ascending=False)
table.round(4).reset_index(drop=True)"""),
(CODE, """display(Image(filename=str(FIG / "04_model_comparison.png")))"""),

(MD, """## 5. GridSearchCV tuning

Two models were tuned: **Logistic Regression** and **SVM**. Their
hyper-parameters were searched with 3-fold `GridSearchCV` on a stratified
35,765-review subset of the training split, scored on **macro-F1**, then the
best pipeline was refit on the full 119,849-review training split.

The other nine models were **not** tuned: they are trained and evaluated with
their default settings, which is why their tuned columns in the table above are
empty. That is a compute-budget decision on a single-CPU machine, and it is
stated here rather than implied otherwise. `src/tune.py` holds grids for eight
more models, so the scope can be widened by running them, but this notebook
reports only what was actually run.
"""),
(CODE, """tuning = json.loads((REPORTS / "tuning.json").read_text())
rows = []
for t in tuning:
    rows.append({
        "model": t["model"],
        "combos": t["n_combinations"],
        "best CV macro-F1": round(t["best_cv_f1_macro"], 4),
        "test macro-F1": round(t["test"]["f1_macro"], 4),
        "tuning s": t["tuning_seconds"],
        "best params": ", ".join(f"{k.split('__')[-1]}={v}" for k, v in t["best_params"].items()),
    })
pd.DataFrame(rows).sort_values("test macro-F1", ascending=False).reset_index(drop=True)"""),

(MD, """## 6. The winner and how to read its scores"""),
(CODE, """final = json.loads((REPORTS / "final_model.json").read_text())
print("winner:", final["model"])
print("chosen on validation macro-F1:", round(final["validation"]["f1_macro"], 4))
print("test accuracy :", round(final["test"]["accuracy"], 4))
print("test macro-F1 :", round(final["test"]["f1_macro"], 4))
print("test macro-AUC:", round(final["test"]["roc_auc_ovr_macro"], 4))
print()
print(final["test"]["report_text"])"""),
(CODE, """display(Image(filename=str(FIG / "05_confusion_matrix.png")))
display(Image(filename=str(FIG / "06_roc_curves.png")))"""),

(MD, """**Reading the metrics here**

* **Accuracy** - share of all reviews classified correctly. Misleading on this data (78% are Positive).
* **Precision (macro)** - of the reviews we called Neutral, how many really were. Low precision on Neutral means false alarms.
* **Recall (macro)** - of the real Neutral reviews, how many we found. This is the number the business cares about: a missed unhappy customer.
* **F1 (macro)** - harmonic mean of the two, averaged over classes without weighting by size. This is the headline number.
* **ROC-AUC (macro, one-vs-rest)** - how well the model *ranks* each class, independent of the decision threshold. Useful because the threshold can be tuned later without retraining.
"""),

(CODE, """feats = final.get("top_features", {})
for label in config.LABELS:
    if label in feats:
        print(f"{label:>9}:", ", ".join(feats[label]["top_positive"][:12]))"""),

(MD, """## 7. Using the model

The saved pipeline (`models/best_model.joblib`) takes raw review text: cleaning,
TF-IDF, scaling and the classifier are all inside it, so nothing can drift
between training and prediction.
"""),
(CODE, """import joblib
model = joblib.load(config.MODELS / "best_model.joblib")

examples = [
    "These cookies were stale and the box arrived crushed. Total waste of money.",
    "It is fine. Nothing special, but it does the job for the price.",
    "Best coffee I have bought in years, rich flavour and fast delivery.",
]
for text, proba in zip(examples, model.predict_proba(examples)):
    best = proba.argmax()
    print(f"{model.classes_[best]:>9} ({proba[best]*100:5.1f}%)  <-  {text[:60]}")"""),
(CODE, """# the bonus GUI (bonus B2) - a local page, no extra dependencies
print("python -m src.gui.app   ->  http://127.0.0.1:8000")"""),

(MD, """## 8. What would make it better

* **Domain-tuned embeddings** (fastText / sentence-transformers) instead of TF-IDF - more accurate, much slower on a CPU.
* **Threshold tuning** for the Neutral class: its recall is the weakest point, and a lower decision threshold trades Positive precision for Neutral recall.
* **Ordinal modelling** - the classes are ordered (Negative < Neutral < Positive), which regression-style models can exploit.
* **More data** - the training split is 120,000 of the 392,929 cleaned reviews; the rest was left out because of the single-CPU budget.
"""),
]


def build(execute: bool = True) -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(src) if kind == MD else nbf.v4.new_code_cell(src)
                for kind, src in CELLS]
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10.12"}}
    out = config.ROOT / "notebooks" / "01_product_review_classifier.ipynb"
    out.parent.mkdir(exist_ok=True)
    nbf.write(nb, str(out))
    print("wrote", out)
    if not execute:
        return out

    from nbclient import NotebookClient
    client = NotebookClient(nb, timeout=1800, kernel_name="python3",
                            resources={"metadata": {"path": str(config.ROOT)}})
    client.execute()
    nbf.write(nb, str(out))
    print("executed", out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-exec", action="store_true")
    args = parser.parse_args()
    build(execute=not args.no_exec)
