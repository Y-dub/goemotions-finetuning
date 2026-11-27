"""TF-IDF + one-vs-rest logistic regression: the bar a transformer must clear."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

from . import metrics


def _sorted_csr(X):
    # hstack leaves unsorted indices, which breaks read-only memmaps in joblib workers
    return X.tocsr().sorted_indices()


def make_pipeline(C: float = 4.0) -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                 lowercase=True, max_features=200_000)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                                 sublinear_tf=True, max_features=200_000)),
    ])
    clf = OneVsRestClassifier(LogisticRegression(C=C, max_iter=2000, solver="liblinear"), n_jobs=-1)
    return Pipeline([("tfidf", features), ("csr", FunctionTransformer(_sorted_csr, accept_sparse=True)),
                     ("clf", clf)])


def fit_best(train_texts, y_train, dev_texts, y_dev, grid=(1.0, 4.0, 10.0)):
    """Choose C by dev macro-F1 (with dev-tuned thresholds); return (pipeline, log)."""
    best, best_f1, log = None, -1.0, []
    for C in grid:
        pipe = make_pipeline(C).fit(train_texts, y_train)
        probs = pipe.predict_proba(dev_texts)
        thr = metrics.tune_thresholds(y_dev, probs)
        f1 = metrics.scores(y_dev, metrics.predict_labels(probs, thr))["macro_f1"]
        log.append({"C": C, "dev_macro_f1": f1})
        if f1 > best_f1:
            best, best_f1 = pipe, f1
    return best, log


def predictor(pipe: Pipeline):
    return lambda texts: np.asarray(pipe.predict_proba(list(texts)))
