"""
Logistic Regression on frozen SPECTER2 embeddings of "title [SEP] abstract".

Same embeddings and same lookup trick as rf_specter2.py (read its docstring):
the "title+abstract+affiliations+mesh" row is IDENTICAL to the
"title+abstract" row by construction. Ignore it.

Differences with the TF-IDF version:
- The input is a dense 768-dim vector, not a sparse word count. The dimensions
  have very different scales, so they are standardized first (StandardScaler,
  fitted inside each training fold -> no leakage).
- 768 features for only 160 training papers: strong regularization is needed,
  hence smaller values of C in the grid.

Two versions:
  - logreg_specter2        : hyperparameters fixed by hand
  - logreg_specter2_tuned  : best hyperparameters found by grid search

Run from the repo root:
    python -m src.models.logreg_specter2                  (normal)
    python -m src.models.logreg_specter2 --tuned          (tuned, maximizes PR-AUC)
    python -m src.models.logreg_specter2 --tuned --metric f2
"""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation import run
from src.models.rf_specter2 import Specter2Embedder, prepare_cache


def make_model():
    return Pipeline([
        ("embed", Specter2Embedder(source="cache")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(C=0.01, max_iter=5000,
                                   class_weight="balanced")),
    ])


PARAM_GRID = {
    # small C = stronger regularization. PR-AUC is flat (~0.65) over this whole
    # range. Do NOT go below 1e-4: the search then picks C=1e-5 (PR-AUC does not
    # see the threshold) but the model predicts almost everything as eligible
    # (accuracy 0.51).
    "clf__C": [0.0001, 0.001, 0.01, 0.1, 1],
    "clf__class_weight": [None, "balanced"],
}


if __name__ == "__main__":
    prepare_cache()
    run(make_model, PARAM_GRID, "logreg_specter2")
