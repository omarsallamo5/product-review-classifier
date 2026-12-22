"""Inject the clustering results section into README.md (between the markers).

Every number comes from reports/clustering.json, which the executed notebook
wrote; the cluster readings come from reports/cluster_labels.json.

    python -m src.build_readme_clustering
"""
from __future__ import annotations

import json

from src import config
from src.utils import get_logger, load_json

log = get_logger("build_readme_clustering")
START, END = "<!--CLUSTERING-->", "<!--/CLUSTERING-->"


def main() -> None:
    data = load_json(config.REPORTS / "clustering.json")
    labels_path = config.REPORTS / "cluster_labels.json"
    labels = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.exists() else {}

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

    block = f"""{START}
## 13. Notebook 1: clustering (the other graded notebook)

The course cover sheet asks for **two notebooks**: a clustering one and a
classification one. The file names follow the order the work was done, so read
them against the cover sheet like this:

| Cover sheet | File | Content |
|---|---|---|
| Notebook 1, Clustering | `notebooks/02_product_review_clustering.ipynb` | this section |
| Notebook 2, Regression or Classification | `notebooks/01_product_review_classifier.ipynb` | the model comparison above |

Both are executed with real outputs saved. The clustering notebook runs on the
same cleaned corpus, with the same cleaning decisions and the same numbers.

* **Preprocessing:** the same cleaning pipeline, and the notebook prints the
  missing-value counts, the three encodings in use and the class imbalance
  explicitly. Missing values: none to fix, and the counts are shown rather than
  asserted.
* **Features:** TF-IDF (1-2 grams, `min_df=10`, `max_df=0.30`, 15,000 features,
  English stop words removed **except the negations**) compressed with
  TruncatedSVD to 50 components and L2-normalised per document, plus the 7 style
  features standardized and weighted 0.15.
* **Choosing k:** a sweep from 2 to 10 with the same estimator used later, scored
  on Silhouette and Davies-Bouldin, with one guard fixed in advance: a k is only
  eligible if every cluster holds at least 3% of the corpus. Chosen
  **k = {k}** (Silhouette {sweep[k]['silhouette']:.4f}, Davies-Bouldin {sweep[k]['davies_bouldin']:.4f}).
* **Models compared** (all three scored on the same 6,000-review set):
  K-Means Silhouette **{km['silhouette']:.4f}** / DB {km['davies_bouldin']:.4f};
  Agglomerative (Ward) Silhouette {wd['silhouette']:.4f} / DB {wd['davies_bouldin']:.4f};
  DBSCAN collapses to a single cluster with {db['noise_pct']:.1f}% noise, which is the
  honest result at this dimensionality.
* **What the clusters are:** product categories, not sentiment.

| Cluster | Reading of the top terms | Reviews | Share | Top terms |
|---|---|---|---|---|
{rows}

Silhouette around {sweep[k]['silhouette']:.2f} is low, and that is the finding worth stating out
loud: review text does not fall into tight, well separated groups. The clusters
are still useful (a product team can read {k} groups instead of 30,000 reviews), but
the notebook does not pretend the structure is stronger than it is. Sentiment is
the supervised job of notebook 2, where the star rating gives the model a target.

Files: `src/build_clustering_notebook.py` (builds and executes the notebook),
`src/report_ar_clustering.py` (the Arabic discussion PDF),
`reports/clustering.json` (every number above),
`reports/Clustering-Arabic-Discussion.pdf`.
{END}"""

    readme = config.ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        text = head + block + tail
    else:
        raise SystemExit("README is missing the clustering markers")
    readme.write_text(text, encoding="utf-8")
    log.info("README clustering section updated (k=%s)", k)


if __name__ == "__main__":
    main()
