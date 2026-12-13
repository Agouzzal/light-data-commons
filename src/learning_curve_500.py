"""
Does annotating more papers improve the best linear SVM?
(TF-IDF on title+abstract+affiliations+MeSH + handcrafted features,
src/models/svm_tfidf_hand.py, variant tfidf_extra_hand, fixed hyperparameters.)

Data: data/labeled_500.csv + data/split_500.csv (src/build_dataset_500.py).
Only the DEVELOPMENT papers (role == "dev", 397 papers) are used here.
The 100 final-test papers are never loaded by this script.

Learning curve
  - 5-fold stratified CV on the dev papers, repeated with SEEDS (10 seeds).
  - In each outer fold, training subsets of size 50, 100, ..., 300 and the
    full training fold (~317 papers, the "320" point) are drawn stratified
    and NESTED (50 ⊂ 100 ⊂ ... ⊂ full, same random order), so that the
    differences between sizes are paired and not polluted by the choice of
    another random subset.
  - The test fold (~80 papers, ~40 eligible) is the same for every size.
  - Architecture and hyperparameters are identical for every size.
  - Thresholds for the recall targets: inner 3-fold out-of-fold scores on the
    training subset only (same rule as src/recall_targets.py).

Variability and "does it plateau?"
  - Per size: mean and std over the 50 runs (seed × fold), std of the 10
    per-seed CV means, and a 95 % interval of the mean with the
    Nadeau-Bengio correction (runs share training data, so the naive std
    of the mean is too optimistic): var = (1/J + n_test/n_train) * s².
  - Paired differences between sizes (same seed, fold and test papers), with
    the same correction, and the fraction of runs where the bigger training
    set is better.

The original SVM (trained on the 200 original papers) is also fitted, saved
to results/models/ with its training-data thresholds, and scored on the 197
NEW dev papers, which it has never seen (the final-test papers stay unused).

Usage:  python -m src.learning_curve_500
"""
import os

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.metrics import average_precision_score, fbeta_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.models.svm_tfidf_hand import make_model as make_svm, model_input
from src.recall_targets import INNER_CV, TARGETS, threshold_for_recall

SEEDS = range(10)
SIZES = [50, 100, 150, 200, 250, 300, "full"]
N_SPLITS = 5
OUT = "results"
METRICS = (["pr_auc", "precision", "recall", "f2"]
           + [f"{m}_r{int(t * 100)}" for t in TARGETS
              for m in ("precision", "recall", "eliminated")])
# Metrics where the stagnation tests are reported
KEY_METRICS = ["pr_auc", "f2", "eliminated_r90", "eliminated_r95", "eliminated_r98",
               "precision_r95"]


def make_model():
    return make_svm(hand=True)


def load_dev():
    data = pd.read_csv("data/labeled_500.csv")
    split = pd.read_csv("data/split_500.csv")
    dev_pmids = set(split.loc[split["role"] == "dev", "pmid"])
    dev = data[data["pmid"].isin(dev_pmids)].reset_index(drop=True)
    assert len(dev) == len(dev_pmids)
    return dev


def train_and_score(X_tr, y_tr, X_te, y_te):
    """Fixed-hyperparameter SVM: metrics on the test papers."""
    inner = cross_val_predict(make_model(), X_tr, y_tr, cv=INNER_CV,
                              method="decision_function")
    model = make_model().fit(X_tr, y_tr)
    s = model.decision_function(X_te)
    pred = (s >= 0).astype(int)
    row = {
        "pr_auc": average_precision_score(y_te, s),
        "precision": precision_score(y_te, pred, zero_division=0),
        "recall": recall_score(y_te, pred),
        "f2": fbeta_score(y_te, pred, beta=2),
    }
    for t in TARGETS:
        flag = s >= threshold_for_recall(inner, y_tr, t)
        k = int(t * 100)
        row[f"precision_r{k}"] = y_te[flag].mean() if flag.any() else np.nan
        row[f"recall_r{k}"] = y_te[flag].sum() / y_te.sum()
        row[f"eliminated_r{k}"] = 1 - flag.mean()
        row[f"missed_r{k}"] = int(y_te.sum() - y_te[flag].sum())
    return row, model


def nested_order(y_tr, rng):
    """Random order of a training fold such that every prefix is stratified."""
    pos = rng.permutation(np.flatnonzero(y_tr == 1))
    neg = rng.permutation(np.flatnonzero(y_tr == 0))
    frac = len(pos) / len(y_tr)
    return pos, neg, frac


def run_fold(X, y, seed, fold, train_idx, test_idx):
    rng = np.random.default_rng(1000 * seed + fold)
    y_tr_all = y[train_idx]
    pos, neg, frac = nested_order(y_tr_all, rng)
    rows = []
    for size in SIZES:
        if size == "full":
            sub = np.arange(len(train_idx))
        else:
            n_pos = int(round(size * frac))
            sub = np.concatenate([pos[:n_pos], neg[:size - n_pos]])
        tr = train_idx[sub]
        row, _ = train_and_score(X.iloc[tr], y[tr], X.iloc[test_idx], y[test_idx])
        rows.append({"seed": seed, "fold": fold, "size": str(size),
                     "n_train": len(tr), "n_test": len(test_idx),
                     "n_test_eligible": int(y[test_idx].sum()), **row})
    return rows


def corrected_interval(values, n_train, n_test, n_runs):
    """Nadeau-Bengio corrected 95 % interval of the mean of repeated-CV runs."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    mean, var = values.mean(), values.var(ddof=1)
    se = np.sqrt((1 / n_runs + n_test / n_train) * var)
    t = stats.t.ppf(0.975, n_runs - 1)
    p = 2 * stats.t.sf(abs(mean) / se, n_runs - 1) if se > 0 else np.nan
    return mean, mean - t * se, mean + t * se, p


def summarize(runs):
    rows = []
    for size, g in runs.groupby("size", sort=False):
        n_train, n_test = g["n_train"].mean(), g["n_test"].mean()
        for m in METRICS + [f"missed_r{int(t * 100)}" for t in TARGETS]:
            seed_means = g.groupby("seed")[m].mean()
            mean, lo, hi, _ = corrected_interval(g[m], n_train, n_test, len(g))
            rows.append({"size": size, "n_train": round(n_train, 1), "metric": m,
                         "mean": mean, "std_runs": g[m].std(),
                         "std_seed_means": seed_means.std(),
                         "ci95_low": lo, "ci95_high": hi})
    return pd.DataFrame(rows)


def increments(runs):
    """Paired differences between training sizes (same seed / fold / test)."""
    wide = runs.set_index(["seed", "fold", "size"])
    pairs = [(a, b) for a, b in zip(SIZES[:-1], SIZES[1:])]
    pairs += [(200, "full"), (250, "full"), (100, "full"), (50, "full")]
    n_test = runs["n_test"].mean()
    rows = []
    for a, b in pairs:
        A = wide.xs(str(a), level="size")
        B = wide.xs(str(b), level="size")
        n_train = A["n_train"].mean()  # the smaller training set
        for m in KEY_METRICS + ["precision", "recall", "recall_r95"]:
            d = (B[m] - A[m]).dropna()
            mean, lo, hi, p = corrected_interval(d, n_train, n_test, len(d))
            rows.append({"from": str(a), "to": str(b),
                         "n_from": round(A["n_train"].mean(), 1),
                         "n_to": round(B["n_train"].mean(), 1), "metric": m,
                         "delta_mean": mean, "ci95_low": lo, "ci95_high": hi,
                         "p_corrected": p, "frac_runs_better": (d > 0).mean(),
                         "frac_runs_worse": (d < 0).mean()})
    return pd.DataFrame(rows)


def original_svm(dev):
    """SVM trained on the 200 original papers: saved, scored on the new dev papers."""
    orig = dev[dev["batch"] == "original"].reset_index(drop=True)
    new = dev[dev["batch"] == "new"].reset_index(drop=True)
    X_o, y_o = model_input(orig, True), orig["label"].values
    X_n, y_n = model_input(new, True), new["label"].values

    row, model = train_and_score(X_o, y_o, X_n, y_n)
    inner = cross_val_predict(make_model(), X_o, y_o, cv=INNER_CV,
                              method="decision_function")
    thresholds = {t: threshold_for_recall(inner, y_o, t) for t in TARGETS}
    os.makedirs(f"{OUT}/models", exist_ok=True)
    path = f"{OUT}/models/svm_tfidf_extra_hand_original200.joblib"
    joblib.dump({"model": model, "thresholds": thresholds,
                 "trained_on": "200 original papers (data/labeled.csv)",
                 "input": "src.models.svm_tfidf_hand.model_input(df, with_extra=True)"},
                path)

    # Bootstrap over the new dev papers for an uncertainty interval
    s = model.decision_function(X_n)
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(2000):
        i = rng.integers(0, len(y_n), len(y_n))
        if 0 < y_n[i].sum() < len(i):
            boot.append(average_precision_score(y_n[i], s[i]))
    row["pr_auc_boot_ci95"] = f"[{np.percentile(boot, 2.5):.3f}, {np.percentile(boot, 97.5):.3f}]"
    row["n_eval"] = len(y_n)
    row["n_eval_eligible"] = int(y_n.sum())
    print(f"Original SVM saved to {path}")
    return pd.DataFrame([row])


def main():
    dev = load_dev()
    X, y = model_input(dev, True), dev["label"].values
    print(f"{len(dev)} dev papers ({y.sum()} eligible); final-test papers not loaded")

    jobs = []
    for seed in SEEDS:
        cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(cv.split(X, y)):
            jobs.append((seed, fold, tr, te))
    out = Parallel(n_jobs=-1, verbose=5)(
        delayed(run_fold)(X, y, *job) for job in jobs)
    runs = pd.DataFrame([r for rows in out for r in rows])

    os.makedirs(OUT, exist_ok=True)
    runs.to_csv(f"{OUT}/lc500_runs.csv", index=False)
    summ = summarize(runs)
    summ.to_csv(f"{OUT}/lc500_summary.csv", index=False)
    inc = increments(runs)
    inc.to_csv(f"{OUT}/lc500_increments.csv", index=False)
    orig = original_svm(dev)
    orig.to_csv(f"{OUT}/lc500_original_svm_on_new_dev.csv", index=False)

    pd.set_option("display.width", 200)
    table = summ.assign(v=lambda d: d["mean"].map("{:.3f}".format) + " ± "
                        + d["std_runs"].map("{:.3f}".format))
    print("\nLearning curve (mean ± std over seed × fold runs)")
    print(table.pivot(index="size", columns="metric", values="v")
          .loc[[str(s) for s in SIZES], METRICS].T.to_string())
    print("\nPaired increments")
    print(inc[inc["metric"].isin(KEY_METRICS)].round(3).to_string(index=False))
    print("\nOriginal SVM (200 original papers) on the 197 new dev papers")
    print(orig.round(3).T.to_string())


if __name__ == "__main__":
    main()
