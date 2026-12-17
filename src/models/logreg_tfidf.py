"""
TF-IDF + Logistic Regression.

Two versions:
  - logreg_tfidf        : hyperparameters fixed by hand
  - logreg_tfidf_tuned  : best hyperparameters found by grid search

Run from the repo root:
    python -m src.models.logreg_tfidf                  (normal)
    python -m src.models.logreg_tfidf --tuned          (tuned, maximizes PR-AUC)
    python -m src.models.logreg_tfidf --tuned --metric f2

Input : the 397 development papers (data/labeled_500.csv + data/split_500.csv).
Output: results/logreg_tfidf.csv and results/logreg_tfidf_learning_curve.csv (normal run),
        results/logreg_tfidf_tuned.csv (--tuned).
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.evaluation import run


def make_model():
    # The pipeline re-fits TF-IDF inside each fold -> no leakage from the test fold
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                  stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


PARAM_GRID = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],   # unigrams / unigrams+bigrams
    "tfidf__min_df": [1, 2, 5],               # ignore words in < k papers
    "tfidf__max_features": [None, 5000],      # keep only the top-k words
    "clf__C": [0.1, 1, 10],                   # regularization (small C = simpler model)
    "clf__class_weight": [None, "balanced"],
}


if __name__ == "__main__":
    run(make_model, PARAM_GRID, "logreg_tfidf")