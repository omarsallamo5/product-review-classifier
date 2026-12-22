"""Feature engineering: TF-IDF text features + a small numeric block.

Two feature views are used, and the choice is deliberate:

* ``build_text_preprocessor``  -> sparse TF-IDF (word 1-2 grams) plus 7 scaled
  review-style statistics.  Used by the linear models (Logistic Regression,
  Linear SVM).  Multinomial Naive Bayes uses the TF-IDF block alone, because
  it requires non-negative inputs.
* ``build_svd_preprocessor``   -> the same features compressed with
  TruncatedSVD to 200 dense components and standardised.  Used by the models
  that need a dense, low-dimensional space (KNN, Decision Tree, Random Forest,
  Gradient Boosting, HistGradientBoosting, LightGBM, MLP).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src import config


class ToFrame(BaseEstimator, TransformerMixin):
    """First pipeline step: accept a Series, a list of strings or a DataFrame.

    It keeps the public API friendly (``model.predict(["some review"])``) while
    everything downstream works on a named DataFrame column.
    """

    def __init__(self, column: str = config.CLEAN_TEXT_COL):
        self.column = column

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X
        if isinstance(X, pd.Series):
            return X.to_frame(self.column)
        return pd.DataFrame({self.column: list(X)})


def numeric_frame(texts) -> pd.DataFrame:
    """Seven cheap style features computed from the cleaned review text."""
    s = pd.Series(texts) if not isinstance(texts, pd.Series) else texts
    s = s.fillna("")
    words = s.str.split()
    out = pd.DataFrame(index=s.index)
    out["char_len"] = s.str.len()
    out["word_count"] = words.str.len()
    out["avg_word_len"] = out["char_len"] / out["word_count"].clip(lower=1)
    out["exclamation_count"] = s.str.count("!")
    out["question_count"] = s.str.count(r"\?")
    letters = s.str.count(r"[A-Za-z]").clip(lower=1)
    out["upper_ratio"] = s.str.count(r"[A-Z]") / letters
    out["digit_ratio"] = s.str.count(r"[0-9]") / s.str.len().clip(lower=1)
    return out[config.NUMERIC_FEATURES].astype(float)


def build_vectorizer(**overrides) -> TfidfVectorizer:
    kwargs = {**config.TFIDF_KWARGS, **overrides}
    return TfidfVectorizer(**kwargs)


def build_text_preprocessor(text_col: str = config.CLEAN_TEXT_COL,
                            with_numeric: bool = True,
                            **tfidf_overrides) -> ColumnTransformer:
    blocks = [("tfidf", build_vectorizer(**tfidf_overrides), text_col)]
    if with_numeric:
        blocks.append((
            "numeric",
            Pipeline([
                ("extract", FunctionTransformer(numeric_frame, validate=False)),
                ("scale", StandardScaler()),
            ]),
            text_col,
        ))
    return ColumnTransformer(blocks, sparse_threshold=1.0)


def build_svd_preprocessor(n_components: int = config.SVD_COMPONENTS,
                           text_col: str = config.CLEAN_TEXT_COL,
                           **tfidf_overrides) -> Pipeline:
    return Pipeline([
        ("features", build_text_preprocessor(text_col=text_col, **tfidf_overrides)),
        ("svd", TruncatedSVD(n_components=n_components, random_state=config.SEED)),
        ("scale", StandardScaler()),
    ])


def top_features(vectorizer: TfidfVectorizer, model, class_names, n: int = 15):
    """Most positive/negative words per class for a linear model (for the report)."""
    names = vectorizer.get_feature_names_out()
    coefs = model.coef_
    out = {}
    for i, label in enumerate(class_names):
        row = coefs[i] if coefs.shape[0] > 1 else coefs[0]
        order = np.argsort(row)
        out[label] = {
            "top_positive": [names[j] for j in order[::-1][:n]],
            "top_negative": [names[j] for j in order[:n]],
        }
    return out
