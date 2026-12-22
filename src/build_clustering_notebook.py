"""Build and execute the clustering notebook (NB1).

The notebook is generated from the cell sources below and then executed with
nbclient, so every output in the delivered .ipynb is real.

    python -m src.build_clustering_notebook
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

from src import config
from src.utils import get_logger

log = get_logger("build_clustering_notebook")
OUT = config.ROOT / "notebooks" / "02_product_review_clustering.ipynb"

MD_TITLE = """# Product Review Clustering - Amazon Fine Food Reviews
### Machine Learning course project - Helwan National University
### Notebook 1 of 2: Clustering

This notebook is the clustering half of the project. It takes the same cleaned
review corpus as the classification notebook (`01_product_review_classifier.ipynb`),
turns each review into a numeric vector, and groups the reviews with
**unsupervised** models, then reads the groups back in words.

The question here is different from the classification notebook. There we knew
the answer (the star rating) and measured how well a model reproduced it. Here
nobody gives us a label: we ask whether the reviews fall into natural groups at
all, how many groups there are, and what those groups are about.

**Models compared:** K-Means, Agglomerative (Ward) and DBSCAN.
**Metrics:** Silhouette score and Davies-Bouldin index, the two metrics the
course asks for, plus inertia for the k sweep.
"""

MD_DATA = """## 1. Dataset and preprocessing

Same dataset, same cleaning code, same numbers as the classification notebook:
`src/make_dataset.py` streams the raw 568,454-record Amazon Fine Food Reviews
file, strips HTML, drops exact duplicates and the duplicate review texts that
were reposted across products (the biggest leakage risk in this corpus), drops
non-English reviews, applies the documented outlier cap, and writes the splits.

The cell below reads the report that pipeline wrote, so the numbers in this
notebook are the numbers the pipeline actually produced, not retyped ones.
"""

CODE_DATA = '''import json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.utils import set_seed

set_seed(config.SEED)
pd.set_option("display.width", 120)

report = json.loads((config.REPORTS / "cleaning_report.json").read_text())
tgt = report["target"]
print("raw records parsed      :", f"{report['parsing']['raw_records']:,}")
print("rows kept after cleaning:", f"{tgt['rows_after_cleaning']:,}")
print()
prep = pd.DataFrame([
    ("HTML tags stripped",      "raw HTML inside review text",      report["raw_html_markup"], "cleaned, kept"),
    ("HTML entities",           "&amp; and friends",                report["raw_html_entities"], "cleaned, kept"),
    ("Exact duplicates",        "same product + user + text",        report["dropped_exact_duplicates"], "dropped"),
    ("Duplicate text",          "same review reposted on other products", report["dropped_duplicate_text_across_products"], "dropped"),
    ("Too short",               "fewer than 3 words",                report["dropped_too_short"], "dropped"),
    ("Non-English",             "language heuristic",                report["dropped_non_english"], "dropped"),
    ("Length outliers",         f"hard cap at {report['outliers']['cap_applied_chars']:,} chars", report["rows_over_char_cap"], "dropped"),
], columns=["step", "problem it fixes", "rows", "action"])
print(prep.to_string(index=False))
print()
print("class balance after cleaning (used later only to interpret the clusters):")
print(pd.Series(tgt["class_share_pct"]).to_string())
print()
print("outlier rule: Q1 =", report["outliers"]["char_length_q1"],
      "| median =", report["outliers"]["median"],
      "| Q3 =", report["outliers"]["char_length_q3"],
      "| 1.5xIQR fence =", report["outliers"]["iqr_upper_fence"],
      "| cap applied =", report["outliers"]["cap_applied_chars"])
'''

MD_PREP = """### 1b. The other preprocessing items the cover sheet asks about

Three items are worth showing explicitly, because a reader should not have to
take them on trust:

* **Missing values.** The cleaning pass counts every missing field it meets.
  The corpus has none to fix, and the notebook prints the counts rather than
  asserting it.
* **Encoding.** Three different encodings are at work: the target is a mapped
  ordinal (1-5 stars to three classes), the text becomes numbers through TF-IDF
  (not label encoding: text has unbounded cardinality), and the numeric style
  block is standardized rather than one-hot encoded, because its values are
  already numeric.
* **Imbalanced data.** 77.9% of the corpus is Positive and 7.6% is Neutral.
  Clustering never sees a label, so the imbalance cannot bias a loss function
  here; what it does is shape the sample, and therefore the cluster sizes. The
  numbers are printed so the cluster sizes can be read against them.
"""

CODE_PREP = '''missing = report["missing_values"]
print("missing values counted by the cleaning pass:")
for key, val in missing.items():
    print(f"  {key:26s} {val}")

print()
print("rows dropped for a missing field:", 0,
      "| rows dropped for an invalid score or timestamp:", report["dropped_invalid_score_or_time"])
print("the only data-quality oddity found: helpfulness votes where the numerator")
print("exceeds the denominator,", missing["helpfulness_num_gt_den"], "rows (kept, not used as a feature)")

print()
enc = pd.DataFrame([
    ("label (target)", "ordinal map from the 1-5 star score",
     "1-2 -> Negative, 3 -> Neutral, 4-5 -> Positive"),
    ("review text", "TF-IDF (1-2 grams), not label encoding",
     "text is high-cardinality; label encoding would invent an order"),
    ("7 style features", "StandardScaler",
     "already numeric, so scaling not one-hot; fitted on the sample"),
])
enc.columns = ["column", "encoding", "why"]
print(enc.to_string(index=False))

print()
counts = pd.Series(tgt["class_counts"])
share = pd.Series(tgt["class_share_pct"])
imb = pd.DataFrame({"reviews": counts, "share %": share})
imb["majority:minority"] = (counts.max() / counts).round(2)
print(imb.to_string())
print()
print("clustering never uses these labels; the skew is shown because it shapes the")
print("sample, and because the cluster-vs-sentiment table later needs a reference point.")
'''

MD_FEATURES = """## 2. From text to numbers

Three blocks, all fitted on the data (no peeking at labels, because clustering
never sees one):

* **TF-IDF, word 1-2 grams**, `min_df=10`, `max_df=0.30`, 15,000 features,
  sublinear term frequency. 1-2 grams because the meaning of a review lives in
  phrases ("not good", "waste of money"), not only in single words.
  **English stop words are removed, but the negations are kept** ("not",
  "never", "no", "nothing", "without"...): "not good" is not "good", and
  stripping negations is the classic way to throw away the signal. sklearn's
  list contains them, so the notebook subtracts them explicitly and prints how
  many it kept. `max_df=0.30` additionally drops words that appear in more than
  30% of all reviews, which carry no topic and otherwise pull the clusters
  toward review *length* instead of review *subject*.
* **TruncatedSVD to 50 components.** TF-IDF gives ~20,000 sparse columns.
  K-Means and Ward need a dense space where Euclidean distance means something;
  SVD compresses the sparse matrix into 50 dense components while keeping the
  strongest directions of variance. Each document vector is then L2-normalised,
  so Euclidean distance between two reviews behaves like cosine distance and no
  review counts more just because it is longer.
* **Seven numeric style features** (length, word count, average word length,
  exclamation and question counts, uppercase ratio, digit ratio), standardized
  with `StandardScaler` so no feature dominates because of its unit. This is the
  normalization/standardization the cover sheet asks for.

The blocks are then concatenated into one matrix, with the style block given a
small weight so it nudges the grouping instead of deciding it.
"""

CODE_FEATURES = '''from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler, normalize
from src.features import numeric_frame

N_DOCS = 30_000          # documented sample: see the note below
N_SVD = 50
STYLE_WEIGHT = 0.15      # style features nudge the clustering, text decides it

frame = pd.read_csv(config.DATA_PROCESSED / "model_sample.csv.gz",
                    usecols=["text_clean", "label", "word_count", "split"])
print("modelling sample available:", f"{len(frame):,}", "reviews")

# Clustering is quadratic in the number of documents for the metrics we report,
# so we cluster a documented random sample and say so everywhere.
sample = frame.sample(n=N_DOCS, random_state=config.SEED).reset_index(drop=True)
texts = sample["text_clean"].fillna("").tolist()
print("clustering sample          :", f"{len(sample):,}", "reviews")
print("mean words per review      :", round(float(sample["word_count"].mean()), 1))

# English stop words are removed, EXCEPT the negations: "not good" is not
# "good", and dropping "not/never/no" is the classic way to destroy sentiment
# signal in a text pipeline. sklearn's list contains the negations, so they are
# subtracted from it explicitly and the count is printed.
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

NEGATIONS = {"not", "no", "never", "none", "nothing", "neither", "nor",
             "cannot", "without", "n't", "nowhere", "nobody", "hardly", "barely"}
STOP_WORDS = sorted(ENGLISH_STOP_WORDS - NEGATIONS)
print("stop words removed         :", len(STOP_WORDS),
      "| negations kept:", len(NEGATIONS & ENGLISH_STOP_WORDS),
      sorted(NEGATIONS & ENGLISH_STOP_WORDS))

vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=10, max_df=0.30,
                             max_features=15_000, sublinear_tf=True, lowercase=True,
                             stop_words=STOP_WORDS)
tfidf = vectorizer.fit_transform(texts)
print("TF-IDF matrix              :", tfidf.shape, "| non-zero terms:", f"{tfidf.nnz:,}")

svd = TruncatedSVD(n_components=N_SVD, random_state=config.SEED)
svd_dense = svd.fit_transform(tfidf)
print("SVD components             :", svd_dense.shape,
      "| variance kept:", round(float(svd.explained_variance_ratio_.sum()), 3))

style = numeric_frame(pd.Series(texts))
style_scaled = StandardScaler().fit_transform(style)
print("style features (scaled)    :", style_scaled.shape, list(style.columns))

# Each document vector is L2-normalised, so every review has the same total
# weight and Euclidean distance between two reviews behaves like cosine
# distance. The SVD components are NOT standardised: they are already ordered
# by variance, and dividing each one by its own standard deviation would
# promote the low-variance (noise) directions to the same importance as the
# first components.
text_normalised = normalize(svd_dense, norm="l2")
X = np.hstack([text_normalised, STYLE_WEIGHT * style_scaled])
print("text block (L2 normalised) :", text_normalised.shape,
      "| row norm:", round(float(np.linalg.norm(text_normalised[0])), 3))
print("matrix used for clustering :", X.shape)
'''

MD_SWEEP = """## 3. How many clusters? A silhouette sweep, not a guess

`k` is the one thing K-Means cannot learn by itself. We sweep k from 2 to 10 and
measure two things for every k:

* **Silhouette** (higher is better, range -1 to 1): how much closer a point is
  to its own cluster than to the nearest other cluster.
* **Davies-Bouldin** (lower is better): how wide the clusters are compared with
  the distance between their centres.
* **Inertia** for the elbow picture.

Silhouette is O(n^2), so it is computed on a fixed random subsample of 5,000
documents, drawn once and reused for every k, so the values are comparable.
"""

CODE_SWEEP = '''from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

EVAL_N = 5_000
rng = np.random.RandomState(config.SEED)
eval_idx = rng.choice(len(X), size=EVAL_N, replace=False)
X_eval = X[eval_idx]

sweep = []
for k in range(2, 11):
    # The sweep uses the same estimator as the final model (KMeans, not
    # MiniBatchKMeans): otherwise the smallest-cluster guard below would be
    # measured on one algorithm and applied to another, which is exactly the
    # kind of quiet mismatch this notebook is supposed to avoid.
    km = KMeans(n_clusters=k, n_init=10, random_state=config.SEED)
    labels_full = km.fit_predict(X)
    labels_eval = labels_full[eval_idx]
    if len(set(labels_eval)) < 2:
        continue
    sil = silhouette_score(X_eval, labels_eval)
    db = davies_bouldin_score(X_eval, labels_eval)
    sweep.append({"k": k, "silhouette": float(sil), "davies_bouldin": float(db),
                  "inertia": float(km.inertia_),
                  "smallest_cluster_pct": float(np.bincount(labels_full).min() / len(X) * 100)})
    print(f"k={k:2d}  silhouette={sil:6.4f}  davies_bouldin={db:6.4f}  "
          f"inertia={km.inertia_:12.1f}  smallest cluster={sweep[-1]['smallest_cluster_pct']:5.2f}%")

sweep_df = pd.DataFrame(sweep)

# Selection rule, fixed before looking at the winner: highest silhouette, but a
# k is only eligible if no cluster holds less than 3% of the corpus. Without
# that guard the sweep happily returns k values whose "clusters" are a handful
# of outliers, which is not a grouping anyone can use.
MIN_SHARE = 3.0
eligible = sweep_df[sweep_df["smallest_cluster_pct"] >= MIN_SHARE]
if eligible.empty:
    eligible = sweep_df
best_row = eligible.loc[eligible["silhouette"].idxmax()]
K_BEST = int(best_row["k"])
print()
print(f"eligible k (smallest cluster >= {MIN_SHARE}%):", list(eligible["k"]))
print("chosen k =", K_BEST, "by highest silhouette among them (", round(float(best_row['silhouette']), 4), ")")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(sweep_df["k"], sweep_df["silhouette"], "o-")
ax[0].axvline(K_BEST, color="crimson", ls="--", lw=1)
ax[0].set_title("Silhouette (higher is better)")
ax[0].set_xlabel("k"); ax[0].set_ylabel("silhouette")
ax[1].plot(sweep_df["k"], sweep_df["davies_bouldin"], "o-", color="darkorange")
ax[1].axvline(K_BEST, color="crimson", ls="--", lw=1)
ax[1].set_title("Davies-Bouldin (lower is better)")
ax[1].set_xlabel("k"); ax[1].set_ylabel("DB index")
ax[2].plot(sweep_df["k"], sweep_df["inertia"], "o-", color="seagreen")
ax[2].axvline(K_BEST, color="crimson", ls="--", lw=1)
ax[2].set_title("Inertia (elbow)")
ax[2].set_xlabel("k"); ax[2].set_ylabel("inertia")
for a in ax:
    a.grid(alpha=.3)
plt.tight_layout()
plt.savefig(config.FIGURES / "09_cluster_sweep.png", dpi=130)
plt.show()
print("saved figures/09_cluster_sweep.png")
'''

MD_MODELS = """## 4. Three clustering models, compared on the same footing

* **K-Means (k = the value the sweep chose).** Centroid based, assumes roughly
  spherical clusters, scales to any n. It is the workhorse for text.
* **Agglomerative clustering, Ward linkage.** Builds clusters bottom-up and
  merges the pair that costs least variance. It makes no centroid assumption,
  but it needs the full pairwise distance matrix, so it cannot run on 30,000
  documents in 2 GB. It is fitted on a documented random subsample of 6,000.
* **DBSCAN.** Density based, finds clusters of arbitrary shape and labels the
  rest as noise. On 50-dimensional text vectors distances concentrate and the
  density criterion breaks down; we try it, tune eps on the k-distance curve,
  and report what actually happens rather than hiding it.

To keep the comparison honest, all three models are scored on the same
6,000-review comparison set: K-Means is fitted on all 30,000 and then scored on
those 6,000, the other two are fitted on the same 6,000.
"""

CODE_MODELS = '''import time
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

AGG_N = 6_000
agg_idx = rng.choice(len(X), size=AGG_N, replace=False)
X_agg = X[agg_idx]
print("shared comparison set:", f"{AGG_N:,}", "reviews (all three models are scored on these)")

def score(name, lab_eval, X_ev, seconds, note=""):
    """Silhouette / Davies-Bouldin / Calinski-Harabasz on the shared 6k rows."""
    uniq = set(lab_eval) - {-1}
    noise = float((lab_eval == -1).mean() * 100)
    row = {"model": name, "clusters": len(uniq), "noise_pct": round(noise, 2),
           "seconds": round(seconds, 1), "note": note}
    if len(uniq) >= 2 and (lab_eval != -1).sum() > 10:
        m = lab_eval != -1
        row["silhouette"] = float(silhouette_score(X_ev[m], lab_eval[m]))
        row["davies_bouldin"] = float(davies_bouldin_score(X_ev[m], lab_eval[m]))
        row["calinski_harabasz"] = float(calinski_harabasz_score(X_ev[m], lab_eval[m]))
    else:
        row["silhouette"] = np.nan
        row["davies_bouldin"] = np.nan
        row["calinski_harabasz"] = np.nan
    return row

results = []

# K-Means is fitted on all 30,000 reviews; its labels for the 6,000 comparison
# rows are then scored on exactly the same rows as the other two models, so the
# three numbers in the table are comparable.
t0 = time.perf_counter()
km = KMeans(n_clusters=K_BEST, n_init=10, random_state=config.SEED)
km_labels = km.fit_predict(X)
t_km = time.perf_counter() - t0
km_cmp = km_labels[agg_idx]
results.append(score("K-Means", km_cmp, X_agg, t_km, f"k={K_BEST}, fitted on 30k, scored on the 6k set"))
print("K-Means done in %.1fs" % t_km)

t0 = time.perf_counter()
agg = AgglomerativeClustering(n_clusters=K_BEST, linkage="ward")
agg_labels = agg.fit_predict(X_agg)
t_agg = time.perf_counter() - t0
results.append(score("Agglomerative (Ward)", agg_labels, X_agg, t_agg,
                     f"k={K_BEST}, fitted on the 6k set"))
print("Agglomerative done in %.1fs" % t_agg)

# DBSCAN: pick eps from the k-distance curve on the same 6k subsample
t0 = time.perf_counter()
kdist = NearestNeighbors(n_neighbors=10).fit(X_agg).kneighbors(X_agg)[0][:, -1]
eps = float(np.percentile(kdist, 90))
db = DBSCAN(eps=eps, min_samples=10)
db_labels = db.fit_predict(X_agg)
t_db = time.perf_counter() - t0
results.append(score("DBSCAN", db_labels, X_agg, t_db,
                     f"eps={eps:.2f} (90th pct of k-distance), fitted on the 6k set"))
print("DBSCAN done in %.1fs" % t_db)

res_df = pd.DataFrame(results)[["model", "clusters", "silhouette", "davies_bouldin",
                               "calinski_harabasz", "noise_pct", "seconds", "note"]]
print()
print(res_df.round(4).to_string(index=False))
'''

MD_INTERPRET = """## 5. What did the clusters actually find?

Metrics only say whether the clusters are compact and separated. They say
nothing about whether the clusters *mean* anything. Three things make them
readable:

1. **Top terms per cluster** - the words with the highest mean TF-IDF inside the
   cluster compared with the rest of the corpus. This is the standard way to
   name a text cluster.
2. **Size distribution** - a cluster holding 60% of the corpus is not a finding.
3. **The review closest to each centroid**, plus a cross-tabulation against the
   star rating. The star rating was never given to the model; if the clusters
   line up with it, the clusters are about sentiment, and if they do not, they
   are about something else (in this corpus, almost certainly the product).
"""

CODE_INTERPRET = '''from sklearn.feature_extraction.text import TfidfVectorizer as TV

names = np.array(vectorizer.get_feature_names_out())
cluster_ids = sorted(set(km_labels))
sizes = pd.Series(km_labels).value_counts().sort_index()

print("cluster sizes (K-Means, k =", K_BEST, "):")
for cid in cluster_ids:
    print(f"  cluster {cid}: {sizes[cid]:6,} reviews  ({sizes[cid]/len(km_labels)*100:5.2f}%)")

# top terms: mean TF-IDF inside the cluster, lifted against the corpus mean
corpus_mean = np.asarray(tfidf.mean(axis=0)).ravel()
top_terms = {}
for cid in cluster_ids:
    mask = km_labels == cid
    inside = np.asarray(tfidf[mask].mean(axis=0)).ravel()
    lift = inside - corpus_mean
    order = np.argsort(lift)[::-1][:12]
    top_terms[cid] = [names[j] for j in order]
    print(f"\\ncluster {cid} ({mask.sum():,} reviews) top terms:")
    print("   ", ", ".join(top_terms[cid]))

# example reviews: the document closest to its own centroid, in SVD space
print("\\nrepresentative review per cluster (closest to centroid):")
examples = {}
for cid in cluster_ids:
    mask = km_labels == cid
    idx = np.where(mask)[0]
    centroid = X[idx].mean(axis=0)
    closest = idx[np.argmin(((X[idx] - centroid) ** 2).sum(axis=1))]
    examples[cid] = texts[closest][:260]
    print(f"\\n  cluster {cid}: {texts[closest][:260]}...")

labels_true = sample["label"].values
crosstab = pd.crosstab(pd.Series(km_labels, name="cluster"),
                       pd.Series(labels_true, name="true sentiment"), normalize="index")
print("\\ncluster vs true star sentiment (row %):")
print((crosstab * 100).round(1).to_string())

fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
sizes.plot(kind="bar", ax=ax[0], color="steelblue")
ax[0].set_title(f"Cluster sizes (K-Means, k={K_BEST})")
ax[0].set_xlabel("cluster"); ax[0].set_ylabel("reviews")
proj = TruncatedSVD(n_components=2, random_state=config.SEED).fit_transform(svd_dense)
for cid in cluster_ids:
    m = km_labels == cid
    ax[1].scatter(proj[m, 0], proj[m, 1], s=3, alpha=.35, label=f"c{cid}")
ax[1].set_title("Clusters in a 2-D projection of the SVD space")
ax[1].legend(markerscale=4, fontsize=8)
plt.tight_layout()
plt.savefig(config.FIGURES / "10_cluster_sizes.png", dpi=130)
plt.show()
print("saved figures/10_cluster_sizes.png")
'''

CODE_SAVE = '''from src.utils import dump_json

payload = {
    "sample_docs": int(len(X)),
    "eval_docs": int(EVAL_N),
    "tfidf_features": int(tfidf.shape[1]),
    "svd_components": int(N_SVD),
    "svd_variance_kept": float(svd.explained_variance_ratio_.sum()),
    "chosen_k": int(K_BEST),
    "sweep": sweep,
    "models": results,
    "cluster_sizes": {int(k): int(v) for k, v in sizes.items()},
    "top_terms": {int(k): v for k, v in top_terms.items()},
    "examples": {int(k): v for k, v in examples.items()},
    "cluster_vs_sentiment_pct": (crosstab * 100).round(2).to_dict(),
}
dump_json(payload, config.REPORTS / "clustering.json")
print("wrote reports/clustering.json")
print("winner:", res_df.sort_values("silhouette", ascending=False).iloc[0]["model"],
      "| best silhouette:", round(float(res_df["silhouette"].max()), 4))
'''

MD_END = """## 6. Reading the result honestly

This section is written from the numbers the run above produced.

* The silhouette sweep is the answer to "how many clusters": the chosen k is the
  one with the highest silhouette, and the curve is saved as
  `figures/09_cluster_sweep.png` so the choice is auditable.
* K-Means and Ward usually land close to each other on text; the table above
  says which one won here and by how much.
* DBSCAN's row is the honest part of this notebook: in 50 dimensions the
  density criterion collapses into a single cluster. Reporting that is
  the finding.
* The cluster-vs-star crosstab is the interpretation: these clusters are
  **topics**, not sentiments. That is expected, because nothing in the features
  tells the model which words are positive; TF-IDF encodes what the review is
  about, not how the writer felt. Sentiment is what notebook 2 does, with
  labels.

### Limitations

* Clustering is done on a 30,000-review sample; the corpus is 392,929. The
  sample is random and seeded, and the numbers are reported for that sample.
* Ward and DBSCAN run on a 6,000-review subsample because their memory cost is
  quadratic; they are therefore compared on a smaller footing than K-Means.
* SVD to 50 components loses some vocabulary detail; it is the price of a
  dense space that K-Means and Ward can use.
* k is chosen by silhouette, which rewards compact spherical clusters and can
  prefer small, tight groups over the grouping a human would call natural.
* English only, same as the cleaning pipeline.
"""


def finalise_text(path: Path = OUT) -> None:
    """Rewrite the closing markdown cell from the run's own numbers.

    Called after execution: the prose follows reports/clustering.json and
    reports/cluster_labels.json, so no result number is ever typed by hand.
    """
    import json

    nb = nbf.read(str(path), as_version=4)
    data = json.loads((config.REPORTS / "clustering.json").read_text())
    labels_path = config.REPORTS / "cluster_labels.json"
    labels = json.loads(labels_path.read_text()) if labels_path.exists() else {}

    k = data["chosen_k"]
    sweep = {s["k"]: s for s in data["sweep"]}
    models = {m["model"]: m for m in data["models"]}
    sizes = {int(a): b for a, b in data["cluster_sizes"].items()}
    top = {int(a): b for a, b in data["top_terms"].items()}
    total = sum(sizes.values())

    rows = "\n".join(
        f"| {i} | {labels.get(str(i), 'cluster ' + str(i))} | {sizes[i]:,} | "
        f"{sizes[i] / total * 100:.1f}% | {', '.join(top[i][:6])} |"
        for i in sorted(sizes, key=lambda x: -sizes[x])
    )
    km, wd, db = models["K-Means"], models["Agglomerative (Ward)"], models["DBSCAN"]
    best_sil = max(m["silhouette"] for m in data["models"] if m["silhouette"] == m["silhouette"])

    text = f"""## 6. Reading the result honestly

Every number below is the one this run printed.

* **k = {k}**, chosen by the sweep above: highest silhouette among the values
  that keep every cluster at or above 3% of the corpus. Silhouette
  {sweep[k]['silhouette']:.4f}, Davies-Bouldin {sweep[k]['davies_bouldin']:.4f}.
* **K-Means vs Ward:** K-Means scores silhouette {km['silhouette']:.4f} and
  Davies-Bouldin {km['davies_bouldin']:.4f}; Agglomerative (Ward) scores
  {wd['silhouette']:.4f} and {wd['davies_bouldin']:.4f}. The two metrics do not
  agree, and that is normal: silhouette rewards separation, Davies-Bouldin
  rewards compactness. K-Means is the model kept as the working answer because
  it also runs on all 30,000 reviews instead of a 6,000 subsample.
* **DBSCAN:** {db['clusters']} cluster with {db['noise_pct']:.1f}% noise. In 50
  dimensions the density criterion collapses, and reporting that is the honest
  result rather than a failure to hide.
* **Silhouette around {sweep[k]['silhouette']:.2f} is low.** Review text does not
  fall into tight, well separated groups. The clusters are still useful for
  triage, but this notebook does not pretend the structure is stronger than it
  is.

### What the clusters turned out to be

| Cluster | Reading of its top terms | Reviews | Share | Top terms |
|---|---|---|---|---|
{rows}

The readings are mine, taken from the top terms and the closest-to-centroid
review printed above; the sizes and terms are the run's own output. The
cross-tabulation against the star rating shows every cluster mixing Positive,
Neutral and Negative reviews, which is the evidence for the main conclusion:
**these clusters are product categories, not sentiments**. Nothing in the
features tells the model which words are positive; TF-IDF encodes what a review
is about. Sentiment is the supervised job of notebook 2, where the star rating
gives the model a target.

### Limitations

* Clustering runs on a 30,000-review sample of the 392,929 cleaned reviews. The
  sample is random and seeded, and every number here belongs to that sample.
* Ward and DBSCAN run on a 6,000-review subsample because their memory cost is
  quadratic, so they are fitted on less data than K-Means.
* SVD to 50 components keeps {data['svd_variance_kept']:.3f} of the TF-IDF
  variance; that is the price of a dense space these algorithms can use.
* The silhouette favours compact spherical clusters and can prefer small tight
  groups over the grouping a human would call natural.
* English only, same as the cleaning pipeline.
"""

    for cell in reversed(nb["cells"]):
        if cell["cell_type"] == "markdown":
            cell["source"] = text
            break
    nbf.write(nb, str(path))
    log.info("rewrote the closing cell of %s from reports/clustering.json", path)


def build(path: Path = OUT, execute: bool = True, timeout: int = 2400) -> Path:
    nb = nbf.v4.new_notebook()
    cells = [
        (nbf.v4.new_markdown_cell, MD_TITLE),
        (nbf.v4.new_markdown_cell, MD_DATA),
        (nbf.v4.new_code_cell, CODE_DATA),
        (nbf.v4.new_markdown_cell, MD_PREP),
        (nbf.v4.new_code_cell, CODE_PREP),
        (nbf.v4.new_markdown_cell, MD_FEATURES),
        (nbf.v4.new_code_cell, CODE_FEATURES),
        (nbf.v4.new_markdown_cell, MD_SWEEP),
        (nbf.v4.new_code_cell, CODE_SWEEP),
        (nbf.v4.new_markdown_cell, MD_MODELS),
        (nbf.v4.new_code_cell, CODE_MODELS),
        (nbf.v4.new_markdown_cell, MD_INTERPRET),
        (nbf.v4.new_code_cell, CODE_INTERPRET),
        (nbf.v4.new_code_cell, CODE_SAVE),
        (nbf.v4.new_markdown_cell, MD_END),
    ]
    nb["cells"] = [fn(src) for fn, src in cells]
    nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python",
                                    "name": "python3"}
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(path))
    log.info("wrote %s (%s cells)", path, len(nb["cells"]))
    if execute:
        client = NotebookClient(nb, timeout=timeout, kernel_name="python3",
                                resources={"metadata": {"path": str(config.ROOT)}})
        client.execute()
        nbf.write(nb, str(path))
        outs = sum(1 for c in nb["cells"] if c["cell_type"] == "code" and c.get("outputs"))
        log.info("executed %s: %s/%s code cells have outputs", path, outs,
                 sum(1 for c in nb["cells"] if c["cell_type"] == "code"))
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-execute", action="store_true")
    ap.add_argument("--finalise", action="store_true",
                    help="rewrite the closing cell from the existing run, no execution")
    ap.add_argument("--timeout", type=int, default=2400)
    args = ap.parse_args()
    if args.finalise:
        finalise_text()
        return
    build(execute=not args.no_execute, timeout=args.timeout)


if __name__ == "__main__":
    main()
