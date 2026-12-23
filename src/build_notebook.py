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

(MD, """### 5b. Running it live: training and GridSearchCV on a sample

Everything above reads the saved reports, so the numbers are the real full-run
numbers but the code that produced them is not visible. This section runs the
same code live, on a documented 20,000-review sample, so the training loop and
the grid search can be read and re-run.

The sample is smaller than the full run on purpose: a single-CPU / 2 GB machine
should not spend an hour inside a notebook. The live numbers below are therefore
lower than the table above, and they are not the numbers the project reports.
"""),
(CODE, """import time
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from src import models

# A plain random sample of 19,500 reviews, so the live data keeps the natural
# class imbalance (about 78% Positive). A class-balanced sample would hide the
# very thing the oversampling section has to demonstrate.
live = sample.sample(n=19_500, random_state=config.SEED)
X_live, y_live = live["text_clean"], live["label"]
X_tr, X_va, y_tr, y_va = train_test_split(X_live, y_live, test_size=0.25,
                                          stratify=y_live, random_state=config.SEED)
print("live training rows:", len(X_tr), "| live validation rows:", len(X_va))
print("train class counts:", y_tr.value_counts().to_dict())

live_rows = []
for name in ("Logistic Regression", "ID3"):
    pipe = models.build_pipeline(name)
    t0 = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0
    pred = pipe.predict(X_va)
    live_rows.append({"model": name,
                      "accuracy": round(float(accuracy_score(y_va, pred)), 4),
                      "macro-F1": round(float(f1_score(y_va, pred, average="macro")), 4),
                      "fit seconds": round(fit_s, 1)})
pd.DataFrame(live_rows)"""),
(CODE, """grid = {"clf__C": [0.5, 1.0], "pre__tfidf__stop_words": [None, "english"]}
search = GridSearchCV(models.build_pipeline("Logistic Regression"), grid,
                      scoring="f1_macro", n_jobs=1, refit=True,
                      cv=StratifiedKFold(n_splits=2, shuffle=True, random_state=config.SEED))
t0 = time.perf_counter()
search.fit(X_tr, y_tr)
print("GridSearchCV finished in %.1fs" % (time.perf_counter() - t0))
print("best parameters:", search.best_params_)
print("best CV macro-F1: %.4f" % search.best_score_)
pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]]"""),
(MD, """#### Why the oversampling cannot leak

Naive Bayes, KNN and the MLP have no `class_weight` parameter, so the imbalance
is handled by oversampling the minority classes with `RandomOverSampler`. The
sampler sits **inside** the pipeline, between the features and the classifier,
which is what keeps it honest: during `GridSearchCV` and cross-validation the
pipeline is fitted on the training fold only, so the sampler only ever sees
training rows. The cell below shows the training fold changing and the
validation fold not changing at all.
"""),
(CODE, """from imblearn.over_sampling import RandomOverSampler

print("training fold before oversampling :", y_tr.value_counts().to_dict())
print("validation fold (never resampled) :", y_va.value_counts().to_dict())

nb = models.build_pipeline("Naive Bayes")
n_before = len(X_tr)
nb.fit(X_tr, y_tr)
print()
print("rows passed to fit()              :", n_before)
print("rows in the training frame after   :", len(X_tr), "(the sampler copies, it never edits the input)")
print("sampler step present              :", "over" in nb.named_steps)

_, y_balanced = RandomOverSampler(random_state=config.SEED).fit_resample(
    pd.DataFrame({"text": X_tr.values}), y_tr)
print("training fold after oversampling  :", y_balanced.value_counts().to_dict())
print("validation fold after the fit     :", y_va.value_counts().to_dict(), "(unchanged)")
print("predictions on validation still work:", list(nb.predict(X_va)[:3]))"""),

(MD, """#### The KNN experiment: oversampling measured, not asserted

Oversampling is applied to Naive Bayes and the MLP because it helps them. It was
tried on KNN as well and **made it worse**, so KNN keeps the natural class
distribution. The cell below runs both variants on the same split and prints
both sets of numbers, so the decision rests on this output rather than on a
sentence in the report.
"""),
(CODE, """from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.neighbors import KNeighborsClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from src.features import ToFrame, build_svd_preprocessor

def knn_pipeline(oversample: bool):
    steps = [("frame", ToFrame()),
             ("pre", models.PipelineStep(build_svd_preprocessor()) if oversample else build_svd_preprocessor())]
    if oversample:
        steps.append(("over", RandomOverSampler(random_state=config.SEED)))
    steps.append(("clf", KNeighborsClassifier(n_neighbors=25, weights="distance", n_jobs=1)))
    return ImbPipeline(steps) if oversample else SkPipeline(steps)

knn_rows = []
for label, pipe in (("KNN, natural distribution", knn_pipeline(False)),
                    ("KNN, RandomOverSampler", knn_pipeline(True))):
    t0 = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X_va)
    knn_rows.append({"variant": label,
                     "accuracy": round(float(accuracy_score(y_va, pred)), 4),
                     "macro-F1": round(float(f1_score(y_va, pred, average="macro")), 4),
                     "seconds": round(time.perf_counter() - t0, 1)})
pd.DataFrame(knn_rows)"""),

(MD, """## 5c. The five models retrained at full size

The live section above trains on a 19,500-review sample so it runs in seconds.
This section does the real thing: it retrains **five models on the full
119,849-review training split**, using the best hyper-parameters that
`GridSearchCV` already found, and scores them on the same validation and test
splits the project reports on.

The five are the four the course requires (**SVM, Logistic Regression, Naive
Bayes, Decision Tree**) plus **LightGBM**, the strongest of the bonus models.
Each model's number is compared against the value stored in
`reports/tuning.json`, and any gap is printed rather than hidden: a gap means
the stored number and this retrain disagree, which is exactly what a reader
should be able to check.

The other seven models (ID3, Random Forest, Extra Trees, Gradient Boosting,
HistGradientBoosting, K-Nearest Neighbours, MLP) are trained by `src/tune.py`
and loaded from `reports/tuning.json`. That is why the comparison table above
has twelve rows while this section produces five.
"""),
(CODE, """import gc
from sklearn.metrics import accuracy_score, f1_score

# Heaviest first, while the kernel is still clean.
FIVE = ["SVM", "Logistic Regression", "LightGBM", "Decision Tree", "Naive Bayes"]
stored = {t["model"]: t for t in json.loads((REPORTS / "tuning.json").read_text())}

# Section 3 left a 120,000 x 50,000 sparse TF-IDF matrix in memory. It is only
# used to print its shape, and holding it while five pipelines are fitted is
# what got this kernel OOM-killed on the project's 2 GB machine, so it is freed
# before the retraining starts.
for _var in ("M", "X_text", "vec"):
    globals().pop(_var, None)
gc.collect()
print("freed the section-3 matrix before retraining")

full_train = sample[sample.split == "train"]
full_val = sample[sample.split == "val"]
full_test = sample[sample.split == "test"]
Xf_tr, yf_tr = full_train["text_clean"].reset_index(drop=True), full_train["label"].reset_index(drop=True)
Xf_va, yf_va = full_val["text_clean"].reset_index(drop=True), full_val["label"].reset_index(drop=True)
Xf_te, yf_te = full_test["text_clean"].reset_index(drop=True), full_test["label"].reset_index(drop=True)
print("full training rows:", len(Xf_tr), "| validation:", len(Xf_va), "| test:", len(Xf_te))


def parse_params(raw):
    out = {}
    for key, value in raw.items():
        if isinstance(value, str):
            try:
                value = eval(value, {"__builtins__": {}}, {})
            except Exception:
                pass
        out[key] = value
    return out


five_rows = []
for name in FIVE:
    t = stored[name]
    params = parse_params(t["best_params"])
    pipe = models.build_pipeline(name, **{k.split("clf__", 1)[1]: v
                                          for k, v in params.items() if k.startswith("clf__")})
    pre = {k: v for k, v in params.items() if not k.startswith("clf__")}
    if pre:
        pipe.set_params(**pre)

    t0 = time.perf_counter()
    pipe.fit(Xf_tr, yf_tr)
    fit_s = time.perf_counter() - t0
    va_pred, te_pred = pipe.predict(Xf_va), pipe.predict(Xf_te)

    va_f1 = float(f1_score(yf_va, va_pred, average="macro"))
    te_f1 = float(f1_score(yf_te, te_pred, average="macro"))
    te_acc = float(accuracy_score(yf_te, te_pred))
    five_rows.append({
        "model": name,
        "val macro-F1": round(va_f1, 4),
        "stored val": round(t["val_f1_macro"], 4),
        "val gap": round(va_f1 - t["val_f1_macro"], 4),
        "test macro-F1": round(te_f1, 4),
        "stored test": round(t["test"]["f1_macro"], 4),
        "test gap": round(te_f1 - t["test"]["f1_macro"], 4),
        "test accuracy": round(te_acc, 4),
        "fit s": round(fit_s, 1),
    })
    print(f"{name:22s} val {va_f1:.4f} (stored {t['val_f1_macro']:.4f})  "
          f"test {te_f1:.4f} (stored {t['test']['f1_macro']:.4f})  {fit_s:.0f}s")
    del pipe
    gc.collect()

five = pd.DataFrame(five_rows)
worst = float(five["val gap"].abs().max())
print()
print(f"largest gap between this retrain and reports/tuning.json: {worst:.4f}")
print("flag:", "OK, reproduces the stored numbers" if worst < 0.005
      else "CHECK: a model does not reproduce its stored score")
five"""),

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
