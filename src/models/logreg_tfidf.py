"""
Baseline: TF-IDF + Logistic Regression.

Run from the repo root:
    python -m src.models.logreg_tfidf
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.evaluation import evaluate, evaluate_learning_curve


def make_model():
    # The pipeline re-fits TF-IDF inside each fold -> no leakage from the test fold
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                        stop_words="english"),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )


if __name__ == "__main__":
    evaluate(make_model, "logreg_tfidf")
    evaluate_learning_curve(make_model, "logreg_tfidf")