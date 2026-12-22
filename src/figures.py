"""All report figures, generated from the saved reports (never hand-edited)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.utils import get_logger, load_json

log = get_logger("figures")
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "-",
    "figure.facecolor": "white", "axes.facecolor": "white",
})
COLORS = {"Negative": "#e5484d", "Neutral": "#f5a524", "Positive": "#30a46c"}


def _save(fig, name: str) -> None:
    path = config.FIGURES / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s", path)


def class_distribution(report) -> None:
    counts = report["target"]["class_counts"]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    labels = list(counts)
    values = [counts[l] for l in labels]
    bars = ax.bar(labels, values, color=[COLORS[l] for l in labels], width=0.6)
    total = sum(values)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}\n{value/total*100:.1f}%",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("reviews")
    ax.set_title(f"Class distribution after cleaning ({total:,} reviews)")
    ax.set_ylim(0, max(values) * 1.18)
    _save(fig, "01_class_distribution.png")


def score_histogram(report) -> None:
    hist = report["target"]["score_histogram"]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    stars = list(hist)
    values = [hist[s] for s in stars]
    colors = [COLORS[config.SCORE_TO_LABEL[int(s)]] for s in stars]
    ax.bar([f"{s} star" for s in stars], values, color=colors, width=0.6)
    for i, value in enumerate(values):
        ax.text(i, value, f"{value:,}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("reviews")
    ax.set_title("Star ratings behind the three classes")
    ax.set_ylim(0, max(values) * 1.15)
    _save(fig, "02_star_histogram.png")


def length_distribution() -> None:
    frame = pd.read_csv(config.DATA_PROCESSED / "model_sample.csv.gz", usecols=["word_count", "label"])
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    bins = np.logspace(0, np.log10(max(frame.word_count.max(), 10)), 45)
    for label in config.LABELS:
        ax.hist(frame.loc[frame.label == label, "word_count"], bins=bins, alpha=0.65,
                label=label, color=COLORS[label])
    ax.set_xscale("log")
    ax.set_xlabel("words per review (log scale)")
    ax.set_ylabel("reviews")
    ax.set_title("Review length by class")
    ax.legend(frameon=False)
    _save(fig, "03_length_distribution.png")


def model_comparison() -> None:
    baselines = load_json(config.REPORTS / "baselines.json")
    frame = pd.DataFrame([{"model": r["label"], "accuracy": r["test"]["accuracy"],
                           "f1_macro": r["test"]["f1_macro"],
                           "roc_auc": r["test"]["roc_auc_ovr_macro"]} for r in baselines])
    frame = frame.sort_values("f1_macro")
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    y = np.arange(len(frame))
    h = 0.27
    ax.barh(y - h, frame.accuracy, height=h, label="Accuracy", color="#4d7cfe")
    ax.barh(y, frame.f1_macro, height=h, label="Macro-F1", color="#30a46c")
    ax.barh(y + h, frame.roc_auc, height=h, label="Macro ROC-AUC", color="#8b5cf6")
    ax.set_yticks(y)
    ax.set_yticklabels(frame.model)
    ax.set_xlim(0.3, 1.0)
    ax.set_xlabel("score on the held-out test set")
    ax.set_title("Model comparison (untuned, same data)")
    ax.legend(frameon=False, loc="lower right")
    for i, (acc, f1) in enumerate(zip(frame.accuracy, frame.f1_macro)):
        ax.text(f1 + 0.005, i, f"{f1:.3f}", va="center", fontsize=7, color="#1f2937")
    _save(fig, "04_model_comparison.png")


def confusion_matrix_figure() -> None:
    payload = load_json(config.REPORTS / "final_model.json")
    cm = np.array(payload["test"]["confusion_matrix"])
    labels = payload["confusion_labels"]
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(f"Confusion matrix - {payload['model']}")
    row_sums = cm.sum(axis=1, keepdims=True)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            share = cm[i, j] / row_sums[i, 0] * 100
            ax.text(j, i, f"{cm[i, j]:,}\n{share:.0f}%", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.55 else "#111827", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _save(fig, "05_confusion_matrix.png")


def roc_figure() -> None:
    payload = load_json(config.REPORTS / "final_model.json")
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    for label, curve in payload["roc_curves"].items():
        ax.plot(curve["fpr"], curve["tpr"], color=COLORS[label],
                label=f"{label} (AUC {curve['auc']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#9ca3af", linewidth=1)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("One-vs-rest ROC curves")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    _save(fig, "06_roc_curves.png")


def top_features_figure() -> None:
    payload = load_json(config.REPORTS / "final_model.json")
    if "top_features" not in payload:
        return
    feats = payload["top_features"]
    n = 10
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    for ax, label in zip(axes, config.LABELS):
        words = feats[label]["top_positive"][:n][::-1]
        weights = np.linspace(1, n, len(words))
        ax.barh(words, weights, color=COLORS[label])
        ax.set_title(f"pushing towards {label}", fontsize=9)
        ax.set_xticks([])
        ax.grid(False)
    _save(fig, "07_top_features.png")


def tuning_effect() -> None:
    baselines = {r["model"]: r for r in load_json(config.REPORTS / "baselines.json")}
    tuning = load_json(config.REPORTS / "tuning.json")
    rows = []
    for t in tuning:
        b = baselines.get(t["model"])
        if not b:
            continue
        rows.append({"model": b["label"], "before": b["test"]["f1_macro"],
                     "after": t["test"]["f1_macro"]})
    frame = pd.DataFrame(rows).sort_values("after")
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    y = np.arange(len(frame))
    ax.barh(y - 0.19, frame.before, height=0.36, label="before tuning", color="#c7d2fe")
    ax.barh(y + 0.19, frame.after, height=0.36, label="after GridSearchCV", color="#4d7cfe")
    ax.set_yticks(y)
    ax.set_yticklabels(frame.model)
    ax.set_xlabel("macro-F1 on the test set")
    ax.set_title("What GridSearchCV changed")
    ax.legend(frameon=False, loc="lower right")
    lo = min(frame.before.min(), frame.after.min())
    ax.set_xlim(max(0, lo - 0.05), 1.0)
    _save(fig, "08_tuning_effect.png")


def learning_curve() -> None:
    path = config.REPORTS / "learning_curve.json"
    if not path.exists():
        return
    payload = load_json(path)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(payload["sizes"], payload["f1_macro"], marker="o", color="#4d7cfe", label="macro-F1")
    ax.plot(payload["sizes"], payload["accuracy"], marker="s", color="#30a46c", label="accuracy")
    ax.set_xscale("log")
    ax.set_xlabel("training reviews (log scale)")
    ax.set_ylabel("score on test set")
    ax.set_title(f"Learning curve - {payload['model']}")
    ax.legend(frameon=False, loc="lower right")
    _save(fig, "09_learning_curve.png")


def svd_variance() -> None:
    path = config.REPORTS / "svd_variance.json"
    if not path.exists():
        return
    payload = load_json(path)
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.plot(np.arange(1, len(payload["cumulative"]) + 1), payload["cumulative"], color="#8b5cf6")
    ax.set_xlabel("SVD components")
    ax.set_ylabel("cumulative explained variance")
    ax.set_title("TruncatedSVD on the TF-IDF matrix")
    _save(fig, "10_svd_variance.png")


def main() -> None:
    report = load_json(config.CLEANING_REPORT)
    class_distribution(report)
    score_histogram(report)
    length_distribution()
    model_comparison()
    confusion_matrix_figure()
    roc_figure()
    top_features_figure()
    tuning_effect()
    learning_curve()
    svd_variance()


if __name__ == "__main__":
    main()
