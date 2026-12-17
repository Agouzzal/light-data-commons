"""
Precision at fixed Recall targets (90 %, 95 %, 98 %), with NO leakage.

Why: in a screening tool, missing an eligible paper is costly. The question is
"if we want to find at least 95 % of the eligible papers, how many of the
papers we flag are really eligible (precision), and how many must be read
(flagged fraction)?"

Protocol (same outer folds as evaluation.py):
  for each outer fold (about 318 train / 79 test papers on the 397 dev papers):
    1. Inner out-of-fold scores on the training papers (3 inner folds,
       same inner CV as evaluation.tuned()): every training paper is scored
       by a model that did not see it.
    2. For each target R, the threshold is the HIGHEST score that still gives
       recall >= R on those inner out-of-fold scores. Only training data used.
    3. A model fitted on the training papers scores the test papers; the
       threshold is applied and precision / recall / flagged fraction are
       measured on the test papers.
  Report mean ± std over the 5 folds, and "pooled" values (all out-of-fold
  predictions put together), which are less noisy than the per-fold values.

Note: the recall reached on the test folds can be BELOW the target. That is
the honest answer to "does the threshold chosen on training data transfer?".
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.evaluation import CV, SEED

TARGETS = (0.90, 0.95, 0.98)
# Same inner CV as evaluation.tuned()
INNER_CV = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)


def model_scores(model, X):
    """Continuous score of a fitted sklearn model (higher = more eligible)."""
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def threshold_for_recall(scores, y, target):
    """Highest threshold t such that recall(scores >= t) >= target."""
    scores, y = np.asarray(scores), np.asarray(y)
    pos = np.sort(scores[y == 1])
    # k = number of eligible papers we are allowed to miss
    k = int(np.floor((1 - target) * len(pos) + 1e-9))
    return pos[k]


def at_threshold(scores, y, thr):
    """(precision, recall, flagged fraction, n_flagged) at a given threshold."""
    scores, y = np.asarray(scores), np.asarray(y)
    pred = scores >= thr
    tp = int((pred & (y == 1)).sum())
    n_flag = int(pred.sum())
    precision = tp / n_flag if n_flag else np.nan
    recall = tp / int((y == 1).sum())
    return precision, recall, n_flag / len(y), n_flag


def summarize(folds, y):
    """Aggregates per-fold results into one table.

    folds: list of dicts with keys test_idx, test_scores, thresholds
           (thresholds = {target: threshold chosen on inner training data}).
    """
    y = np.asarray(y)
    rows = []
    for t in TARGETS:
        per_fold = [at_threshold(f["test_scores"], y[f["test_idx"]],
                                 f["thresholds"][t]) for f in folds]
        p, r, fl, _ = map(np.array, zip(*per_fold))
        # Pooled: every paper predicted once, with its own fold's threshold
        tp = sum(((f["test_scores"] >= f["thresholds"][t])
                  & (y[f["test_idx"]] == 1)).sum() for f in folds)
        n_flag = sum((f["test_scores"] >= f["thresholds"][t]).sum()
                     for f in folds)
        rows.append({
            "recall_target": f"{t:.2f}",
            "precision": f"{np.nanmean(p):.2f} ± {np.nanstd(p):.2f}",
            "recall": f"{r.mean():.2f} ± {r.std():.2f}",
            "flagged": f"{fl.mean():.2f} ± {fl.std():.2f}",
            "eliminated": f"{1 - fl.mean():.2f} ± {fl.std():.2f}",
            "pooled_precision": f"{tp / n_flag:.2f}",
            "pooled_recall": f"{tp / (y == 1).sum():.2f}",
            "pooled_flagged": f"{n_flag / len(y):.2f}",
            "pooled_eliminated": f"{1 - n_flag / len(y):.2f}",
            "pooled_missed": int((y == 1).sum() - tp),
        })
    return pd.DataFrame(rows)


def sklearn_recall_folds(make_model, X, y):
    """Per-fold data of the protocol above for any sklearn model.

    Returns (folds, oof): folds = list of dicts (test_idx, test_scores,
    thresholds) as expected by summarize(); oof = out-of-fold test scores.
    """
    y = np.asarray(y)
    folds, oof = [], np.empty(len(y))
    for train_idx, test_idx in CV.split(X, y):
        X_tr, y_tr = X.iloc[train_idx], y[train_idx]
        model = make_model()
        method = ("decision_function" if hasattr(model, "decision_function")
                  else "predict_proba")
        inner = cross_val_predict(make_model(), X_tr, y_tr, cv=INNER_CV,
                                  method=method)
        if method == "predict_proba":
            inner = inner[:, 1]
        model.fit(X_tr, y_tr)
        test_scores = model_scores(model, X.iloc[test_idx])
        oof[test_idx] = test_scores
        folds.append({"test_idx": test_idx, "test_scores": test_scores,
                      "thresholds": {t: threshold_for_recall(inner, y_tr, t)
                                     for t in TARGETS}})
    return folds, oof


def sklearn_recall_targets(make_model, X, y):
    """Runs the protocol above for any sklearn model of the repository.

    Returns (summary table, out-of-fold test scores for all papers).
    """
    folds, oof = sklearn_recall_folds(make_model, X, y)
    return summarize(folds, y), oof
