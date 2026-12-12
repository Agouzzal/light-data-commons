"""
Logistic Regression V2 = TF-IDF + handcrafted features, ported unchanged from
the V2 project (p2/lmic/modeling_v2.py: make_pipeline_v2, PARAM_GRID_V2).

- TF-IDF on "title. abstract": no stop-word removal (keeps negations),
  accents stripped, sublinear tf.
- Handcrafted features: src/features.py (same file as V2).
- Always tuned (that is how V2 is defined): 48 combinations, selected on
  PR-AUC by inner CV.

Differences with the original V2 evaluation (on purpose, for a fair comparison
with the models of THIS repository):
- labels: data/labeled.csv (4 labels corrected after a second review),
- outer folds: src/evaluation.CV (seed 0), inner CV: the 3-fold CV of
  evaluation.tuned(), recall thresholds: src/recall_targets.py.
So the numbers differ from p2/outputs/v2_v3/comparison_table.csv.

Input: model_input(df) DataFrame (text / title / abstract / pub_types).
Evaluated by src/ablation_svm_features.py.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import handcrafted_feature_names, handcrafted_features

RANDOM_STATE = 42   # as in V2


def model_input(df):
    """V2 text = "title. abstract" (p2/lmic/modeling.build_text)."""
    title, abstract = df["title"].fillna(""), df["abstract"].fillna("")
    return pd.DataFrame({
        "text": (title + ". " + abstract).str.strip(),
        "title": title, "abstract": abstract,
        "pub_types": df["pub_types"].fillna(""),
    }, index=df.index)


def make_model():
    features = ColumnTransformer([
        ("tfidf", TfidfVectorizer(lowercase=True, strip_accents="unicode",
                                  stop_words=None, sublinear_tf=True), "text"),
        ("hand", FunctionTransformer(handcrafted_features,
                                     feature_names_out=handcrafted_feature_names),
         ["title", "abstract", "pub_types"]),
    ])
    return Pipeline([("features", features),
                     ("clf", LogisticRegression(max_iter=5000,
                                                random_state=RANDOM_STATE))])


# 2 x 2 x 2 x 3 x 2 = 48 combinations (PARAM_GRID_V2)
PARAM_GRID = {
    "features__tfidf__ngram_range": [(1, 1), (1, 2)],
    "features__tfidf__min_df": [1, 2],
    "features__tfidf__max_features": [None, 5000],
    "clf__C": [0.1, 1.0, 10.0],
    "clf__class_weight": [None, "balanced"],
}
