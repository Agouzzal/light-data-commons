"""
TF-IDF + Linear SVM (Support Vector Machine).

The SVM looks for the boundary that separates eligible from not-eligible
papers with the largest possible margin. Classic strong baseline for text.
It gives a score (distance to the boundary), not a probability: PR-AUC
works directly with this score.

Two versions:
  - svm_tfidf        : hyperparameters fixed by hand
  - svm_tfidf_tuned  : best hyperparameters found by grid search

Run from the repo root:
    python -m src.models.svm_tfidf                  (normal)
    python -m src.models.svm_tfidf --tuned          (tuned, maximizes PR-AUC)
    python -m src.models.svm_tfidf --tuned --metric f2

Input : the 397 development papers (data/labeled_500.csv + data/split_500.csv).
Output: results/svm_tfidf.csv and results/svm_tfidf_learning_curve.csv (normal run),
        results/svm_tfidf_tuned.csv (--tuned).
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.evaluation import run


def make_model():
    return Pipeline([
        # Same TF-IDF settings as the other models -> only the classifier changes
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                  stop_words="english")),
        ("clf", LinearSVC(C=1.0, class_weight="balanced")),
    ])


PARAM_GRID = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__min_df": [1, 2, 5],
    "tfidf__max_features": [None, 5000],
    "clf__C": [0.01, 0.1, 1, 10],             # small C = wider margin, simpler model
    "clf__class_weight": [None, "balanced"],
}


if __name__ == "__main__":
    run(make_model, PARAM_GRID, "svm_tfidf")