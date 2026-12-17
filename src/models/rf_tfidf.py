"""TF-IDF + Random Forest (300 trees).

Two versions:
  - rf_tfidf        : hyperparameters fixed by hand
  - rf_tfidf_tuned  : best hyperparameters found by grid search

Input : the 397 development papers (data/labeled_500.csv + data/split_500.csv).
Output: results/rf_tfidf.csv and results/rf_tfidf_learning_curve.csv (normal run),
        results/rf_tfidf_tuned.csv (--tuned).

Run from the repo root:
    python -m src.models.rf_tfidf                  (normal)
    python -m src.models.rf_tfidf --tuned          (tuned, maximizes PR-AUC)
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from src.evaluation import SEED, run

N_ESTIMATORS = 300  # fixed, kept out of the grid to control the cost


def make_model():
    """Returns a NEW untrained TF-IDF + Random Forest pipeline."""
    return Pipeline([
        # Same TF-IDF as logreg_tfidf / svm_tfidf / nb_tfidf
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                  sublinear_tf=True, stop_words="english")),
        # n_jobs=1: GridSearchCV already parallelizes (n_jobs=-1) in tuned()
        ("rf", RandomForestClassifier(n_estimators=N_ESTIMATORS,
                                      random_state=SEED, n_jobs=1)),
    ])


# 2 * 3 * 2 (TF-IDF, same ranges as logreg_tfidf) * 2 * 2 * 2 (RF) = 96 combinations
PARAM_GRID = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__min_df": [1, 2, 5],
    "tfidf__max_features": [None, 5000],
    "rf__class_weight": [None, "balanced"],
    "rf__max_features": ["sqrt", "log2"],
    "rf__min_samples_leaf": [1, 2],
}


if __name__ == "__main__":
    run(make_model, PARAM_GRID, "rf_tfidf")