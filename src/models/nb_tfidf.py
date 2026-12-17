"""
TF-IDF + Multinomial Naive Bayes.

Naive Bayes looks at how often each word appears in eligible vs
not-eligible papers, and combines these word-by-word probabilities
(it "naively" assumes the words are independent). Very fast, classic
baseline for text.

Two versions:
  - nb_tfidf        : hyperparameters fixed by hand
  - nb_tfidf_tuned  : best hyperparameters found by grid search

Run from the repo root:
    python -m src.models.nb_tfidf                  (normal)
    python -m src.models.nb_tfidf --tuned          (tuned, maximizes PR-AUC)
    python -m src.models.nb_tfidf --tuned --metric f2

Input : the 397 development papers (data/labeled_500.csv + data/split_500.csv).
Output: results/nb_tfidf.csv and results/nb_tfidf_learning_curve.csv (normal run),
        results/nb_tfidf_tuned.csv (--tuned).
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.evaluation import run


def make_model():
    return Pipeline([
        # Same TF-IDF settings as logreg_tfidf.py -> only the classifier changes
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                  stop_words="english")),
        ("clf", MultinomialNB(alpha=1.0)),  # alpha = smoothing for unseen words
    ])


PARAM_GRID = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__min_df": [1, 2, 5],
    "tfidf__max_features": [None, 5000],
    "clf__alpha": [0.01, 0.1, 0.5, 1.0],      # less / more smoothing
}


if __name__ == "__main__":
    run(make_model, PARAM_GRID, "nb_tfidf")