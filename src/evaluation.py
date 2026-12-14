"""
Shared evaluation code, used by every model in src/models/.

- Loads the 397 development papers (data/labeled_500.csv, role "dev" in
  data/split_500.csv); the 100 final-test papers are never loaded
- Builds the input text (with or without affiliations + MeSH)
- Same 5-fold stratified CV for every model -> fair comparison
- Prints and saves the results table to results/<model_name>.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, fbeta_score, make_scorer
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_validate,
                                     learning_curve)

DATA = "data/labeled_500.csv"
SPLIT = "data/split_500.csv"
SEED = 0
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
# Metrics computed on each test fold (then mean ± std over the 5 folds)
METRICS = {
    "recall": "recall",
    "precision": "precision",
    "f1": "f1",
    "f2": make_scorer(fbeta_score, beta=2),   # like F1 but recall counts 2x more
    "pr_auc": "average_precision",
    "accuracy": "accuracy",
}


def read_dev():
    """Development papers only, with a 0..n-1 index."""
    split = pd.read_csv(SPLIT)
    dev = set(split.loc[split["role"] == "dev", "pmid"])
    df = pd.read_csv(DATA)
    return df[df["pmid"].isin(dev)].reset_index(drop=True)


def load_data():
    df = read_dev()
    y = df["label"].values
    print(f"{len(df)} papers: {y.sum()} eligible / {len(y) - y.sum()} not eligible\n")
    return df, y


def build_text(df, with_extra):
    """Concatenate the text fields given to the model."""
    cols = ["title", "abstract"]
    if with_extra:
        cols += ["affiliations", "mesh"]
    return df[cols].fillna("").agg(" ".join, axis=1)


def evaluate(make_model, model_name):
    """Runs 5-fold CV on both text versions, prints and saves the table.

    make_model: a function that returns a NEW untrained sklearn model/pipeline.
    """
    df, y = load_data()
    rows = []
    for with_extra in [False, True]:
        X = build_text(df, with_extra)
        name = "title+abstract" + ("+affiliations+mesh" if with_extra else "")
        res = cross_validate(make_model(), X, y, cv=CV, scoring=METRICS)
        row = {"input": name}
        for m in METRICS:
            s = res[f"test_{m}"]
            row[m] = f"{s.mean():.2f} ± {s.std():.2f}"
        rows.append(row)

        # Out-of-fold predictions: each paper is predicted by the model
        # that did NOT see it during training -> one honest confusion matrix
        y_pred = cross_val_predict(make_model(), X, y, cv=CV)
        tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
        print(f"Confusion matrix ({name})")
        print(f"                 predicted 0   predicted 1")
        print(f"  true 0 (not)   {tn:>11}   {fp:>11}")
        print(f"  true 1 (elig.) {fn:>11}   {tp:>11}\n")

    table = pd.DataFrame(rows)
    print(f"{model_name} (5-fold CV)")
    print(table.to_string(index=False))
    os.makedirs("results", exist_ok=True)
    path = f"results/{model_name}.csv"
    table.to_csv(path, index=False)
    print(f"\nSaved to {path}")

    # For tuned models: show the hyperparameters chosen on all dev papers
    model = make_model()
    if isinstance(model, GridSearchCV):
        model.fit(build_text(df, with_extra=True), y)
        print("Best hyperparameters:", model.best_params_)
    print()
    return table


def tuned(make_model, param_grid, metric="pr_auc"):
    """Wraps a model in a hyperparameter search (nested cross-validation).

    Inside each of the 5 training parts (~318 papers), GridSearchCV tries every
    combination of param_grid with 3 inner folds and keeps the best one
    (by PR-AUC by default). The ~79 test papers are never used to choose.
    Returns a new make_model function, usable with evaluate().
    """
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

    def make_tuned_model():
        return GridSearchCV(make_model(), param_grid, cv=inner_cv,
                            scoring=METRICS[metric], n_jobs=-1)
    return make_tuned_model


def evaluate_learning_curve(make_model, model_name, with_extra=True,
                            sizes=(50, 100, 150), metric="f2"):
    """Does the model improve with more training data?

    Same 5 folds as above. In each fold, the model is trained on only the
    first 50, 100 or 150 papers of the training part (max ~317), and always
    tested on the same ~79 test papers.
    If the score still goes up at 150 -> annotating more papers would help.
    If it is flat -> more annotation is not worth it.
    """
    df, y = load_data()
    X = build_text(df, with_extra)
    sizes_used, _, test_scores = learning_curve(
        make_model(), X, y, cv=CV, train_sizes=list(sizes),
        scoring=METRICS[metric], shuffle=True, random_state=SEED)

    table = pd.DataFrame({
        "train_size": sizes_used,
        metric: [f"{s.mean():.2f} ± {s.std():.2f}" for s in test_scores],
    })
    print(f"Learning curve - {model_name} ({metric}, 5-fold CV)")
    print(table.to_string(index=False))
    os.makedirs("results", exist_ok=True)
    path = f"results/{model_name}_learning_curve.csv"
    table.to_csv(path, index=False)
    print(f"\nSaved to {path}")
    return table


def run(make_model, param_grid, model_name):
    """Entry point used by every model file.

    python -m src.models.<file>                    -> normal version + learning curve
    python -m src.models.<file> --tuned            -> tuned version only
    python -m src.models.<file> --tuned --metric f2 -> tuned, maximizing F2
    """
    p = argparse.ArgumentParser()
    p.add_argument("--tuned", action="store_true",
                   help="run the hyperparameter search instead of the normal model")
    p.add_argument("--metric", default="pr_auc", choices=list(METRICS),
                   help="metric maximized by the search (default: pr_auc)")
    args = p.parse_args()

    if args.tuned:
        evaluate(tuned(make_model, param_grid, args.metric), f"{model_name}_tuned")
    else:
        evaluate(make_model, model_name)
        evaluate_learning_curve(make_model, model_name)