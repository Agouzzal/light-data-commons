"""
TF-IDF + Linear SVM + handcrafted features (ablation of svm_tfidf.py).

The handcrafted features are the ones of the V2 Logistic Regression
(src/features.py, copied unchanged): 20 binary hints about geography (LMIC /
high-income countries), data origin (original collection vs existing named
databases) and study type, computed by fixed regex rules on title + abstract
(+ PubMed publication types). Nothing is fitted -> no leakage across folds.

Four variants, everything else IDENTICAL to svm_tfidf.make_model()
(same TF-IDF settings, LinearSVC(C=1, class_weight="balanced")):
  - tfidf            : TF-IDF on title+abstract                (= svm_tfidf)
  - tfidf_extra      : TF-IDF on title+abstract+affiliations+MeSH (= svm_tfidf)
  - tfidf_hand       : tfidf       + handcrafted features
  - tfidf_extra_hand : tfidf_extra + handcrafted features
The handcrafted features are always computed on title + abstract (+ pub
types), never on affiliations: the LMIC criterion is about where the data were
collected, not where the authors work.

As in V2, the binary features are appended as raw 0/1 columns next to the
TF-IDF vector; the SVM learns their weights (none is an exclusion rule).

Input: a DataFrame from model_input(df, with_extra) with columns
text / title / abstract / pub_types. Evaluated by src/ablation_svm_features.py.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from src.evaluation import build_text
from src.features import handcrafted_feature_names, handcrafted_features

HAND_COLUMNS = ["title", "abstract", "pub_types"]


def model_input(df, with_extra):
    """DataFrame input shared by all variants (same row order as df)."""
    return pd.DataFrame({
        "text": build_text(df, with_extra),
        "title": df["title"].fillna(""),
        "abstract": df["abstract"].fillna(""),
        "pub_types": df["pub_types"].fillna(""),
    }, index=df.index)


def make_model(hand):
    """SVM pipeline; hand=True appends the handcrafted features."""
    parts = [("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                       sublinear_tf=True, stop_words="english"),
              "text")]
    if hand:
        parts.append(("hand", FunctionTransformer(
            handcrafted_features, feature_names_out=handcrafted_feature_names),
            HAND_COLUMNS))
    return Pipeline([
        ("features", ColumnTransformer(parts)),
        ("clf", LinearSVC(C=1.0, class_weight="balanced")),
    ])


# Same grid as svm_tfidf.PARAM_GRID, re-prefixed for the ColumnTransformer
PARAM_GRID = {
    "features__tfidf__ngram_range": [(1, 1), (1, 2)],
    "features__tfidf__min_df": [1, 2, 5],
    "features__tfidf__max_features": [None, 5000],
    "clf__C": [0.01, 0.1, 1, 10],
    "clf__class_weight": [None, "balanced"],
}

# name -> (with_extra, hand)
VARIANTS = {
    "tfidf": (False, False),
    "tfidf_extra": (True, False),
    "tfidf_hand": (False, True),
    "tfidf_extra_hand": (True, True),
}
