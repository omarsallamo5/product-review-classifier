"""The model zoo: every classifier studied in the course, on one interface.

Each entry says which feature view it needs:

``tfidf``  sparse TF-IDF + scaled numeric features (linear models)
``nb``     sparse TF-IDF only (Multinomial NB needs non-negative input)
``svd``    TF-IDF -> TruncatedSVD(200) -> StandardScaler (dense-space models)

Class imbalance is handled with ``class_weight="balanced"`` where the estimator
supports it, and with balanced sample weights for the estimators that do not
(Gradient Boosting).
"""
from __future__ import annotations

from sklearn import set_config
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from src import config

# Keep BLAS / pairwise-distance chunks small: this project must run on a
# 2 GB machine, and the default 1 GB working memory gets it OOM-killed.
set_config(working_memory=128)
from src.features import ToFrame, build_svd_preprocessor, build_text_preprocessor


class LabelEncoded(ClassifierMixin, BaseEstimator):
    """Fit an estimator on integer-encoded labels and decode its predictions.

    ``MLPClassifier`` in scikit-learn 1.7 calls ``np.isnan`` on its own
    predictions when it scores itself, which raises on string labels. Encoding
    the labels to integers keeps the estimator's internals numeric; the wrapper
    restores the original class names on the way out, so nothing downstream
    changes.
    """

    def __init__(self, base=None):
        self.base = base

    def fit(self, X, y):
        from sklearn.base import clone
        from sklearn.preprocessing import LabelEncoder

        self.encoder_ = LabelEncoder().fit(y)
        self.base_ = clone(self.base)
        self.base_.fit(X, self.encoder_.transform(y))
        self.classes_ = self.encoder_.classes_
        return self

    def predict(self, X):
        return self.encoder_.inverse_transform(self.base_.predict(X))

    def predict_proba(self, X):
        return self.base_.predict_proba(X)


class BalancedWeightClassifier(ClassifierMixin, BaseEstimator):
    """Wrap an estimator that has no ``class_weight`` and fit it with balanced weights."""

    def __init__(self, base=None):
        self.base = base

    def fit(self, X, y):
        self.classes_ = None
        weights = compute_sample_weight("balanced", y)
        self.base_ = self.base
        self.base_.fit(X, y, sample_weight=weights)
        self.classes_ = self.base_.classes_
        return self

    def predict(self, X):
        return self.base_.predict(X)

    def predict_proba(self, X):
        return self.base_.predict_proba(X)

    def decision_function(self, X):
        return self.base_.decision_function(X)


def _lr(**kw):
    return LogisticRegression(max_iter=2000, class_weight="balanced",
                              random_state=config.SEED, **kw)


MODEL_SPECS = {
    "Logistic Regression": dict(
        space="tfidf", label="Logistic Regression",
        build=lambda: _lr(C=1.0),
    ),
    "K-Nearest Neighbours": dict(
        space="svd", label="K-Nearest Neighbours",
        # Oversampling was tried here and made it worse (macro-F1 0.42 -> 0.39,
        # accuracy 0.80 -> 0.47): duplicating minority rows makes the minority
        # classes dominate every neighbourhood. KNN is therefore trained on the
        # natural distribution, and the experiment is reported.
        build=lambda: KNeighborsClassifier(n_neighbors=25, weights="distance", n_jobs=1),
    ),
    "Naive Bayes": dict(
        space="nb", label="Multinomial Naive Bayes",
        build=lambda: MultinomialNB(alpha=1.0),
        # no class_weight parameter: imbalance is handled by oversampling the
        # training folds inside the pipeline
        oversample=True,
    ),
    "Decision Tree": dict(
        space="svd", label="Decision Tree (CART)",
        build=lambda: DecisionTreeClassifier(max_depth=40, min_samples_leaf=5,
                                             class_weight="balanced",
                                             random_state=config.SEED),
    ),
    # ID3-style tree: entropy (information gain) instead of Gini. scikit-learn
    # only approximates ID3: the original algorithm splits on every categorical
    # attribute, handles no continuous features and does not prune. This is a
    # C4.5-style entropy tree over the SVD features, which is the closest thing
    # sklearn can build, and the report says so.
    "ID3": dict(
        space="svd", label="Decision Tree (ID3-style, entropy)",
        build=lambda: DecisionTreeClassifier(criterion="entropy", max_depth=40,
                                             min_samples_leaf=5,
                                             class_weight="balanced",
                                             random_state=config.SEED),
    ),
    "SVM": dict(
        space="tfidf", label="Support Vector Machine (linear)",
        build=lambda: LinearSVC(C=0.5, class_weight="balanced", random_state=config.SEED,
                                max_iter=5000),   # default 1000 did not converge on the search sample
    ),
    "Random Forest": dict(
        space="svd", label="Random Forest",
        build=lambda: RandomForestClassifier(n_estimators=150, min_samples_leaf=5,
                                             max_depth=40, max_features="sqrt",
                                             class_weight="balanced_subsample",
                                             n_jobs=1, random_state=config.SEED),
    ),
    "Gradient Boosting": dict(
        space="svd", label="Gradient Boosting (classic)",
        build=lambda: BalancedWeightClassifier(GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3, subsample=0.6,
            max_features="sqrt",
            random_state=config.SEED)),
    ),
    "Neural Network": dict(
        space="svd", label="Neural Network (MLP)",
        oversample=True,
        build=lambda: LabelEncoded(MLPClassifier(
            hidden_layer_sizes=(128,), alpha=1e-4, learning_rate_init=1e-3,
            batch_size=256, early_stopping=True, n_iter_no_change=5,
            max_iter=40, random_state=config.SEED)),
    ),
    # ---- bonus B1: newer variants of the studied families -------------------
    "HistGradientBoosting": dict(
        space="svd", label="HistGradientBoosting (bonus B1)",
        build=lambda: HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.1, max_leaf_nodes=31,
            early_stopping=True, validation_fraction=0.1,
            class_weight="balanced", random_state=config.SEED),
        bonus=True,
    ),
    "LightGBM": dict(
        space="svd", label="LightGBM (bonus B1)",
        build=lambda: _lightgbm(),
        bonus=True,
    ),
    "ExtraTrees": dict(
        space="svd", label="Extra Trees (bonus B1)",
        build=lambda: ExtraTreesClassifier(n_estimators=150, min_samples_leaf=5,
                                           max_depth=40, max_features="sqrt",
                                           class_weight="balanced",
                                           n_jobs=1, random_state=config.SEED),
        bonus=True,
    ),
}


class PipelineStep(BaseEstimator, TransformerMixin):
    """Wrap a Pipeline so it can be an intermediate step of an imblearn Pipeline.

    imblearn refuses a Pipeline as an intermediate step ("All intermediate steps
    of the chain should not be Pipelines"), which is exactly what the SVD
    preprocessor is. This thin wrapper delegates fit/transform to it and forwards
    ``set_params`` so grid paths such as ``pre__svd__n_components`` keep working
    unchanged.
    """

    def __init__(self, steps=None):
        self.steps = steps

    def fit(self, X, y=None):
        self.steps.fit(X, y)
        return self

    def transform(self, X):
        return self.steps.transform(X)

    def fit_transform(self, X, y=None):
        return self.steps.fit_transform(X, y)

    def get_params(self, deep=True):
        params = {"steps": self.steps}
        if deep and self.steps is not None:
            for key, value in self.steps.get_params(deep=True).items():
                params[f"steps__{key}"] = value
        return params

    def set_params(self, **params):
        if params:
            self.steps.set_params(**params)
        return self


def _lightgbm():
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=300, learning_rate=0.08, num_leaves=31,
                          min_child_samples=20, max_bin=127, class_weight="balanced",
                          force_col_wise=True, n_jobs=1,
                          random_state=config.SEED, verbose=-1)


def build_pipeline(name: str, **estimator_params) -> Pipeline:
    """Return an unfitted Pipeline for ``name`` (estimator params override defaults).

    Models flagged ``oversample`` get a RandomOverSampler step between the
    features and the classifier. It lives inside the pipeline on purpose: during
    cross-validation and GridSearchCV the sampler is fitted on the training fold
    only, so no oversampled row can ever reach a validation or test fold.
    """
    spec = MODEL_SPECS[name]
    est = spec["build"]()
    if estimator_params:
        est.set_params(**estimator_params)
    if spec["space"] == "tfidf":
        pre = build_text_preprocessor()
    elif spec["space"] == "nb":
        pre = build_text_preprocessor(with_numeric=False)
    else:
        pre = build_svd_preprocessor()
    steps = [("frame", ToFrame()), ("pre", pre)]
    if spec.get("oversample"):
        from imblearn.over_sampling import RandomOverSampler
        from imblearn.pipeline import Pipeline as ImbPipeline
        if isinstance(pre, Pipeline):
            steps[1] = ("pre", PipelineStep(pre))
        steps.append(("over", RandomOverSampler(random_state=config.SEED)))
        steps.append(("clf", est))
        return ImbPipeline(steps)
    steps.append(("clf", est))
    return Pipeline(steps)
