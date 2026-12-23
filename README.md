# Product Review Classifier

**Machine Learning course project — Helwan National University, Faculty of Computers and Information Technology, Fall 2026**

A review goes in, a sentiment class comes out: **Positive / Neutral / Negative**.

The project trains and compares every classification model from the course on a
real, messy, half-million-review dataset, tunes every one of them with
`GridSearchCV`, evaluates them with the right metrics for imbalanced
multi-class problems, and ships the winner behind a small local GUI.

```
python -m src.gui.app     ->  http://127.0.0.1:8000
```

## The four models this course requires

The course asks for four classifiers: **Logistic Regression, Naive Bayes,
Support Vector Machines and Decision Trees**. All four are trained on the same
data, tuned with `GridSearchCV` on the same search sample, and compared on the
same held-out test split.

| Required model | Where it lives | Tuned | In the table below |
|---|---|---|---|
| Logistic Regression | `src/models.py` | yes | marked **required** |
| Multinomial Naive Bayes | `src/models.py` | yes | marked **required** |
| Support Vector Machine (linear) | `src/models.py` | yes | marked **required** |
| Decision Tree (CART) | `src/models.py` | yes | marked **required** |

Everything else in the comparison is beyond the requirement and counts as bonus
work: the ID3-style entropy tree, Random Forest, Extra Trees, classic Gradient
Boosting, HistGradientBoosting, LightGBM, K-Nearest Neighbours and the MLP. The
results table marks each row `required` or `bonus` so the graded four can be
found at a glance.

<!--RESULTS-->
## Results (held-out test set, 14,870 reviews)

**Winner: Logistic Regression** — accuracy **0.8355**,
macro-F1 **0.6868**, macro ROC-AUC
**0.9210**.
Chosen on the validation split (macro-F1 0.6822), never on the test split.

*Selection rule (implemented in `src/finalize.py`):* rank the tuned models by
validation macro-F1 among the tuned models (every model is tuned, see section 7), then require the deployed artifact to report a probability
(the GUI shows a confidence score), so only models with native `predict_proba`
are eligible; among them, take the best validation macro-F1.

The top model by raw validation score was
**SVM** (validation macro-F1
0.7013, tuned test macro-F1
0.6979), 0.0192 above the winner on validation. It has no `predict_proba`, and
calibrating it on the validation split cost it
0.0390 macro-F1 on the test set (down to 0.6590), so it is
reported as the strongest raw classifier and not as the deployed model.

| Course | Model | Accuracy | Macro-F1 | Macro-AUC | Val macro-F1 | CV macro-F1 | Search s |
|---|---|---|---|---|---|---|---|
| **required** | Support Vector Machine (linear) | 0.8697 | 0.6979 | 0.9252 | 0.7013 | 0.6989 | 272 |
| **required** | Logistic Regression | 0.8355 | 0.6868 | 0.9210 | 0.6822 | 0.6991 | 40 |
| **required** | Multinomial Naive Bayes | 0.7921 | 0.6446 | 0.9029 | 0.6419 | 0.6946 | 23 |
| **required** | Decision Tree (CART) | 0.5431 | 0.4177 | 0.7073 | 0.4217 | 0.5018 | 65 |
| **bonus** | LightGBM (bonus B1) | 0.7775 | 0.5987 | 0.8690 | 0.5896 | 0.6470 | 183 |
| **bonus** | HistGradientBoosting (bonus B1) | 0.7315 | 0.5769 | 0.8632 | 0.5715 | 0.6394 | 115 |
| **bonus** | Extra Trees (bonus B1) | 0.7588 | 0.5651 | 0.8403 | 0.5526 | 0.6272 | 68 |
| **bonus** | Gradient Boosting (classic) | 0.6972 | 0.5534 | 0.8514 | 0.5467 | 0.6407 | 95 |
| **bonus** | Random Forest | 0.7804 | 0.5459 | 0.8371 | 0.5454 | 0.6128 | 145 |
| **bonus** | Neural Network (MLP) | 0.7169 | 0.5454 | 0.8252 | 0.5399 | 0.6541 | 33 |
| **bonus** | K-Nearest Neighbours | 0.8008 | 0.4339 | 0.7936 | 0.4198 | 0.5580 | 47 |
| **bonus** | Decision Tree (ID3-style, entropy) | 0.5351 | 0.4127 | 0.6993 | 0.4159 | 0.5037 | 68 |

Per-class scores of the winner:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negative | 0.690 | 0.767 | 0.726 | 2,206 |
| Neutral | 0.327 | 0.573 | 0.416 | 1,123 |
| Positive | 0.966 | 0.874 | 0.918 | 11,541 |

![Class distribution](figures/01_class_distribution.png)
![Model comparison](figures/04_model_comparison.png)
![Confusion matrix](figures/05_confusion_matrix.png)
![ROC curves](figures/06_roc_curves.png)

The neutral class is the hard part: recall 0.573
against 0.874 for Positive. That is what
7.56% Neutral reviews in the data buys you, and it is the honest
limitation of this model.
<!--/RESULTS-->

## 1. Dataset

**Amazon Fine Food Reviews** — [Stanford SNAP](https://snap.stanford.edu/data/web-FineFoods.html)

| | |
|---|---|
| Raw reviews | 568,454 |
| Written between | 1999-10-08 and 2012-10-26 |
| Download | direct HTTPS, no account, no API key, ~116 MB |
| Text | English review title + body, star rating 1-5, helpfulness votes |

The file is a `key: value` block format rather than a CSV, so it is parsed by
`src/make_dataset.py`.

**Why this dataset.** It is large and genuinely messy: raw HTML inside the
review text, the same review text reposted across many products, a 10:1 class
imbalance, and a long tail of absurdly long reviews. It also has a real
*neutral* class (3 stars), which most sentiment datasets do not have — a binary
problem would make the imbalance work disappear.

**Target definition.** 1-2 stars → `Negative`, 3 stars → `Neutral`,
4-5 stars → `Positive`.

## 2. Cleaning — every decision with the number behind it

Produced by `python -m src.make_dataset`, recorded in `reports/cleaning_report.json`.

| Step | Problem it fixes | Rows |
|---|---|---|
| HTML stripping | `<br />` tags and `&amp;` entities inside review text | 142,292 reviews cleaned (kept) |
| HTML entities | 166 reviews with encoded entities | cleaned |
| Exact duplicates | same product + user + text repeated | 1,309 dropped |
| Duplicate text across products | the same review reused on other products — the biggest leakage risk in this dataset | **174,029 dropped (30.6% of the corpus)** |
| Too short | fewer than 3 words after cleaning | 0 (the corpus has almost none) |
| Language filter | reviews not written in English | 87 dropped |
| Length outliers | IQR fence = 1,019 chars, hard cap at 6,000 | 100 dropped |
| **Result** | | **392,929 reviews kept** |

Class balance after cleaning: **Positive 77.94%**, **Negative 14.50%**,
**Neutral 7.56%** — a 10.31:1 majority-to-minority ratio.

**Outlier rule.** Median review length is 299 characters, Q1 = 179, Q3 = 515,
IQR = 336, so the 1.5×IQR fence sits at 1,019 characters. Cutting there would
throw away ~25% of the data, and long reviews are informative, so the hard cap
was set at 6,000 characters (the 99.9th percentile is 3,986). Only 100 reviews
were dropped.

**Encoding and scaling.**
* Text → numbers: TF-IDF (`src/features.py`).
* Target → class: label encoding (`Negative / Neutral / Positive`).
* Seven numeric style features (length, word count, average word length,
  exclamation marks, question marks, uppercase ratio, digit ratio) →
  `StandardScaler`, fitted inside the pipeline on training folds only.
* TF-IDF is deliberately **not** scaled: it is already L2-normalised and sparse,
  and scaling would densify it.

**Imbalance.** `class_weight="balanced"` inside every estimator that supports
it, which means Logistic Regression, Linear SVM, Decision Tree, the ID3-style
tree, Random Forest, Extra Trees, HistGradientBoosting and LightGBM; Gradient
Boosting gets balanced sample weights instead. **Naive Bayes, K-Nearest
Neighbours and the MLP have no class-weight parameter, so they are oversampled
instead**: `RandomOverSampler` sits inside the pipeline, between the features
and the classifier, so it only ever sees training rows and can never leak a
duplicated review into a validation or test fold. Oversampling was also tried on
KNN and cost it about 0.03 macro-F1 (accuracy fell from 0.80 to 0.47), because
duplicated minority rows take over every neighbourhood, so KNN keeps the natural
distribution and the experiment is reported rather than hidden; balanced sample weights for the ones that do not (Gradient Boosting), and
macro metrics everywhere. `src/imbalance_experiment.py` measures the
alternative (no weighting, and majority undersampling) so the choice is
evidence-based rather than assumed.

**No leakage.** Duplicates are removed *before* the split, the split is
stratified 70/15/15, every vectoriser/scaler lives inside a `Pipeline` so it is
refitted on each training fold, and the test split is touched exactly once.

## 3. Repository structure

```
product-review-classifier/
├── README.md
├── requirements.txt          pinned versions
├── Makefile                  one command per pipeline stage
├── run_all.sh                full pipeline, one model per process (resumable)
├── data/                     raw / interim / processed (git-ignored, regenerable)
├── figures/                  every figure used in the report (generated)
├── models/                   best_model.joblib (committed: the GUI needs it)
├── notebooks/
│   └── 01_product_review_classifier.ipynb    the walkthrough, executed
├── Explainer/                the Arabic explainer PDF
├── reports/                  metrics, cleaning report, tables
├── src/
│   ├── config.py             every path, seed and size in one place
│   ├── download_data.py      fetch the raw file
│   ├── make_dataset.py       parse + clean + split (streaming)
│   ├── data.py               sampling and loading
│   ├── preprocess.py         text cleaning and the language heuristic
│   ├── features.py           TF-IDF, numeric block, SVD, ToFrame
│   ├── models.py             the model zoo (12 classifiers, one interface)
│   ├── train.py              cross-validate + fit + score every model
│   ├── tune.py               GridSearchCV for every model
│   ├── finalize.py           fit the winner, save the artifact, build the table
│   ├── evaluate.py           metrics, confusion matrices, ROC
│   ├── figures.py            all figures
│   ├── learning_curve.py     learning curve + SVD variance
│   ├── imbalance_experiment.py
│   ├── predict.py            CLI prediction
│   ├── report_ar.py          the Arabic explainer PDF
│   ├── build_notebook.py     regenerates + executes the notebook
│   └── gui/app.py            bonus B2 GUI (standard library only)
└── tests/                    pytest smoke tests
```

## 4. Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

make data        # download 116 MB
make clean       # parse + clean + split        (~2 min)
make sample      # draw the modelling sample    (~1 min)
make train       # 11 models, 3-fold CV + fit   (~35 min on 1 CPU)
make tune        # GridSearchCV for all 12 models (~60 min on 1 CPU)
make finalize    # winner artifact + tables     (~6 min)
make figures     # all figures
make gui         # http://127.0.0.1:8000
```

Everything is seeded (`SEED = 42`) and every stage writes its result to
`reports/`, so a later stage can be re-run without redoing the earlier ones.

## 5. Features

| Feature block | What it is | Used by |
|---|---|---|
| TF-IDF word 1-2 grams | `min_df=3`, `max_df=0.9`, `max_features=50,000`, `sublinear_tf=True`, stop-words kept (negations matter) | Logistic Regression, Linear SVM, Naive Bayes |
| 7 numeric style features | scaled with `StandardScaler` inside the pipeline | all models except Naive Bayes |
| TruncatedSVD(200) | dense compression of the TF-IDF matrix + numeric block | KNN, Decision Tree, Random Forest, Gradient Boosting, HistGradientBoosting, LightGBM, Extra Trees, MLP |

**Why n-grams.** Sentiment lives in phrases: "not good" is not "good", and
"waste of money" is one signal rather than three. `ngram_range=(1, 2)` keeps
single words and adjacent pairs; `GridSearchCV` tests `(1, 1)` against `(1, 2)`
and the result is in `reports/tuning.json`.

**Why stop-words are kept.** Words like *not*, *never*, *no* and *but* flip the
meaning; the grid search also tests removing them.

**Why SVD for some models.** 50,000 sparse dimensions are fine for linear
models but hopeless for distance- and tree-based learners, which need a dense
low-dimensional space. The cost is real and shows up in the results: the
linear models keep the full sparse space and win.

## 6. Models

| Model | Feature space | Why it is in the comparison |
|---|---|---|
| Logistic Regression | TF-IDF | strong, fast, interpretable baseline for text |
| Multinomial Naive Bayes | TF-IDF | the classic text classifier; conditional-independence assumption |
| Linear SVM (`LinearSVC`) | TF-IDF | max-margin; usually the closest competitor on text |
| K-Nearest Neighbours | SVD 200 | non-parametric, distance based |
| Decision Tree (CART) | SVD 200 | interpretable, weak on high-dimensional text |
| Decision Tree (ID3-style, entropy) | SVD 200 | information-gain splitting instead of Gini; sklearn only approximates ID3 |
| Random Forest | SVD 200 | bagging reduces the single tree's variance |
| Gradient Boosting | SVD 200 | sequential boosting, strong on dense features |
| Neural Network (MLP) | SVD 200 | learned non-linear boundaries |
| HistGradientBoosting | SVD 200 | **bonus B1** — modern histogram-based boosting |
| LightGBM | SVD 200 | **bonus B1** — leaf-wise boosting, native class weights |
| Extra Trees | SVD 200 | **bonus B1** — randomised tree variant of CART |

## 7. Tuning

**Every model is searched.** All twelve classifiers in `src/models.py` go
through `GridSearchCV` with 3-fold stratified CV, scored on **macro-F1**,
including the two that were previously untuned: classic Gradient Boosting and
the ID3-style entropy tree.

**The search runs on a documented 12,000-review sample** of the training split
(`config.N_TUNE_SEARCH`), not on all 119,849 rows. That is a compute decision
for a single-CPU / 2 GB machine: twelve grids x 3 folds at full size does not
finish in a useful time, and the same sample for every model keeps the
comparison fair. After the search, each tuned pipeline is refit on the full
training split and scored on the validation and test splits, so the reported
accuracy, macro-F1 and ROC-AUC come from the full data. The search time of
every model is recorded in `reports/tuning.json`; every combination that ran,
with its CV score, is in `reports/tuning_grid.csv`.

## 8. Evaluation

Metrics: accuracy, balanced accuracy, macro precision/recall/F1, weighted F1,
macro one-vs-rest ROC-AUC, Cohen's kappa, per-class precision/recall/F1/support,
confusion matrix, training time and prediction latency.

Macro-F1 is the headline because 78% of the data is one class: a model that
always answers *Positive* would score 0.78 accuracy and ~0.29 macro-F1.
ROC-AUC (one-vs-rest, macro) is reported because it measures ranking quality
independently of the decision threshold.

## 9. Bonus work

* **B1 — newer model variants:** `HistGradientBoosting`, `LightGBM` and
  `ExtraTrees` next to the classic CART/RandomForest/GradientBoosting, with the
  same tuning and evaluation treatment.
* **B2 — GUI:** `src/gui/app.py` serves one page with the standard library only;
  type a review, get the class, the confidence and the full probability
  distribution. It loads the exact artifact that was evaluated.

## 10. Reproducibility

* Python 3.10.12, `numpy 2.2.6`, `pandas 2.3.3`, `scikit-learn 1.7.2`,
  `scipy 1.15.3`, `matplotlib 3.10.9`, `lightgbm 4.7.0` (all pinned in
  `requirements.txt`).
* `SEED = 42` everywhere (`src/utils.py`), plus `PYTHONHASHSEED`.
* Every size and threshold is a named constant in `src/config.py`.
* Hardware the reported numbers were produced on: 1 vCPU, 2 GB RAM, no GPU.
  `reports/*.json` stores the wall-clock time of every training run.
* `python -m src.build_notebook` regenerates and **executes** the notebook, so
  its outputs are real.

## 11. Limitations

* The models train on 119,849 of the 392,929 cleaned reviews (single-CPU budget).
  `config.N_TRAIN` raises it in one line.
* English only.
* Star ratings are an imperfect proxy for sentiment (5-star sarcasm exists).
* The split is random, not temporal; a deployment would train on the past and
  test on the future.
* Non-linear models see 200 SVD components, not the full vocabulary.


## 12. Team workflow (the 3 GitHub marks)

The marks are for *every member contributing*. A workflow that satisfies that
and stays honest:

1. `main` stays protected; nobody pushes to it directly.
2. One branch per person, one area each, e.g.
   `data/cleaning`, `models/baselines`, `models/tuning`, `app/gui`,
   `docs/report`.
3. Every change lands through a pull request that another member reviews and
   merges (GitHub keeps the review on record).
4. Commit messages say what changed and why, e.g.
   `drop duplicate review text before splitting (leakage fix)`.
5. `reports/`, `figures/` and `models/best_model.joblib` are committed so the
   results and the runnable GUI are visible in the repository, not only on
   someone's laptop.

The repository is structured so that this split is natural: each `src/` module
is one person's area, and `Makefile` targets run independently.
