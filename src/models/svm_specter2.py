"""
Linear SVM on frozen SPECTER2 embeddings of "title [SEP] abstract".

Same embeddings and same lookup trick as rf_specter2.py (read its docstring):
the "title+abstract+affiliations+mesh" row is IDENTICAL to the
"title+abstract" row by construction. Ignore it.

Differences with the TF-IDF version:
- The embedding dimensions are standardized first (StandardScaler, fitted
  inside each training fold -> no leakage). An SVM is sensitive to scale.
- 768 features for only 160 training papers: the data is almost always
  linearly separable, so a small C (wide margin) is needed to avoid
  overfitting, hence smaller values of C in the grid.
- Like svm_tfidf, it outputs a score (distance to the boundary), not a
  probability: PR-AUC works directly with this score.

Two versions:
  - svm_specter2        : hyperparameters fixed by hand
  - svm_specter2_tuned  : best hyperparameters found by grid search

Run from the repo root:
    python -m src.models.svm_specter2                  (normal)
    python -m src.models.svm_specter2 --tuned          (tuned, maximizes PR-AUC)
    python -m src.models.svm_specter2 --tuned --metric f2
"""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.evaluation import run
from src.models.rf_specter2 import Specter2Embedder, prepare_cache


def make_model():
    return Pipeline([
        ("embed", Specter2Embedder(source="cache")),
        ("scale", StandardScaler()),
        ("clf", LinearSVC(C=0.001, max_iter=10000, class_weight="balanced")),
    ])


PARAM_GRID = {
    # small C = wider margin. PR-AUC is flat (~0.66) over this whole range and
    # below it (tested down to 1e-7): the embeddings are the limit, not C.
    "clf__C": [0.00001, 0.0001, 0.001, 0.01, 0.1],
    "clf__class_weight": [None, "balanced"],
}


if __name__ == "__main__":
    prepare_cache()
    run(make_model, PARAM_GRID, "svm_specter2")
