"""
TF-IDF + Logistic Regression WITH hyperparameter search.

Nested cross-validation:
  - outer loop = the usual 5 folds of evaluation.py (to report the scores)
  - inner loop = 3 folds INSIDE the 160 training papers (to choose the
    hyperparameters). The 40 test papers are never used to choose them.

Run from the repo root:
    python -m src.models.logreg_tfidf_tuned
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.evaluation import (METRICS, SEED, build_text, evaluate,
                            evaluate_learning_curve, load_data)

PARAM_GRID = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],         # unigrams / unigrams+bigrams
    "tfidf__min_df": [1, 2, 5],                     # ignore words in < k papers
    "tfidf__max_features": [None, 5000],            # keep only the top-k words
    "clf__C": [0.1, 1, 10],                         # regularization (small C = simpler model)
    "clf__class_weight": [None, "balanced"],
}


def make_model():
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(sublinear_tf=True, stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    return GridSearchCV(pipe, PARAM_GRID, cv=inner_cv,
                        scoring=METRICS["f2"], n_jobs=-1)


if __name__ == "__main__":
    evaluate(make_model, "logreg_tfidf_tuned")
    evaluate_learning_curve(make_model, "logreg_tfidf_tuned")

    # Best hyperparameters when searching on all 200 papers (for the report)
    df, y = load_data()
    search = make_model().fit(build_text(df, with_extra=True), y)
    print("Best hyperparameters:", search.best_params_)