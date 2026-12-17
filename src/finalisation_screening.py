"""
Finalisation of the screening model: is the recall drop of the original SVM on
new papers due to the CLASSIFIER or to the DECISION THRESHOLD?

Model everywhere: linear SVM, TF-IDF on title+abstract+affiliations+MeSH +
handcrafted features (src/models/svm_tfidf_hand.py, tfidf_extra_hand), fixed
hyperparameters. No new feature, no new architecture.

Configurations, evaluated on the 197 NEW development papers
  A  original SVM (trained on the 200 original papers, saved in
     results/models/svm_tfidf_extra_hand_original200.joblib) with its saved
     thresholds (inner 3-fold OOF scores on the 200 original papers).
  B  same original SVM (scores unchanged), thresholds recomputed on the
     scores of the NEW papers of the training folds only.
  C  SVM retrained on the 200 original papers + the new papers of the
     training folds; thresholds from inner 3-fold OOF scores on that whole
     training set (same rule as src/recall_targets.py).
  Cn (diagnostic variant) same model as C, thresholds from the inner OOF
     scores of the NEW training papers only (tests whether the original papers
     bias the calibration). Same features, same hyperparameters.

Diagnostic "oracle" (classifier vs threshold): for each seed, share eliminated
at the threshold that gives exactly the target recall on the pooled
VALIDATION scores. It uses the validation labels, so it is never used to pick
anything: it only measures the ranking quality at equal recall.

Protocol: 5-fold stratified CV on the 197 new papers, repeated with 10 seeds.
A, B and C are scored on the SAME validation folds; validation papers are
never used to choose a threshold or to fit a model. Threshold rule: highest
score that keeps recall >= target on the calibration scores
(src/recall_targets.threshold_for_recall).

The 100 final-test papers are dropped as soon as the data are read and are
never scored.

Outputs: results/finalisation_screening/ (CSV tables, config.json, figures).
Usage:   python -m src.finalisation_screening
"""
import json
import os

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, fbeta_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.models.svm_tfidf_hand import make_model as make_svm, model_input
from src.recall_targets import INNER_CV, TARGETS, threshold_for_recall

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = "results/finalisation_screening"
ORIGINAL_MODEL = "results/models/svm_tfidf_extra_hand_original200.joblib"
SEEDS = list(range(10))
N_SPLITS = 5
CONFIGS = ["A", "B", "C", "Cn"]
MAIN = ["A", "B", "C"]
CONFIG_NAMES = {"A": "A: original SVM, original thresholds",
                "B": "B: original SVM, recalibrated thresholds",
                "C": "C: retrained SVM (397 dev), internal thresholds",
                "Cn": "C\u2032: retrained SVM, thresholds on new papers only"}
# Nominal targets explored for the choice of the final operating point
# (the three official targets are a subset).
NOMINAL = [0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99]
# Reference palette, categorical slots 1-3 (validated all-pairs, light mode)
COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "Cn": "#f2a600"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"


def make_model():
    return make_svm(hand=True)


def load_dev():
    """Development papers only: final-test rows are dropped immediately."""
    split = pd.read_csv("data/split_500.csv")
    dev_pmids = set(split.loc[split["role"] == "dev", "pmid"])
    data = pd.read_csv("data/labeled_500.csv")
    data = data[data["pmid"].isin(dev_pmids)].reset_index(drop=True)
    assert len(data) == len(dev_pmids) == 397
    orig = data[data["batch"] == "original"].reset_index(drop=True)
    new = data[data["batch"] == "new"].reset_index(drop=True)
    return orig, new


def k(t):
    return int(round(t * 100))


def fold_metrics(y, s, thresholds):
    """Metrics on one validation fold. thresholds: {target: threshold}."""
    pred = (s >= 0).astype(int)
    row = {"pr_auc": average_precision_score(y, s),
           "precision": precision_score(y, pred, zero_division=0),
           "recall": recall_score(y, pred),
           "f2": fbeta_score(y, pred, beta=2)}
    for t in TARGETS:
        flag = s >= thresholds[t]
        row[f"recall_r{k(t)}"] = y[flag].sum() / y.sum()
        row[f"precision_r{k(t)}"] = y[flag].mean() if flag.any() else np.nan
        row[f"eliminated_r{k(t)}"] = 1 - flag.mean()
        row[f"missed_r{k(t)}"] = int(y.sum() - y[flag].sum())
    return row


def run(orig, new):
    bundle = joblib.load(ORIGINAL_MODEL)
    model_a, thr_a = bundle["model"], bundle["thresholds"]
    X_o, y_o = model_input(orig, True), orig["label"].values
    X_n, y_n = model_input(new, True), new["label"].values
    s_a = model_a.decision_function(X_n)  # A and B share these scores

    fold_rows, pooled_rows, oracle_rows = [], [], []
    for seed in SEEDS:
        cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        # validation scores and per-fold thresholds, for pooled per-seed values
        val = {c: np.empty(len(y_n)) for c in CONFIGS}
        thr_val = {c: {t: np.empty(len(y_n)) for t in NOMINAL} for c in CONFIGS}
        for fold, (tr, va) in enumerate(cv.split(X_n, y_n)):
            # A: nothing changes
            thr = {"A": {t: thr_a[t] for t in TARGETS}}
            # B: recalibrated on the new training-fold papers (out-of-sample
            # for the original model, so its scores are honest)
            thr["B"] = {t: threshold_for_recall(s_a[tr], y_n[tr], t) for t in NOMINAL}
            # C: retrained on original + new training-fold papers
            X_c = pd.concat([X_o, X_n.iloc[tr]], ignore_index=True)
            y_c = np.concatenate([y_o, y_n[tr]])
            inner = cross_val_predict(make_model(), X_c, y_c, cv=INNER_CV,
                                      method="decision_function")
            thr["C"] = {t: threshold_for_recall(inner, y_c, t) for t in NOMINAL}
            is_new = np.arange(len(y_c)) >= len(y_o)
            thr["Cn"] = {t: threshold_for_recall(inner[is_new], y_c[is_new], t)
                         for t in NOMINAL}
            s_c = make_model().fit(X_c, y_c).decision_function(X_n.iloc[va])
            scores = {"A": s_a[va], "B": s_a[va], "C": s_c, "Cn": s_c}
            # A has saved thresholds only for the three official targets
            thr["A"].update({t: np.nan for t in NOMINAL if t not in TARGETS})

            # Oracle diagnostic at fold level (one model per score vector)
            for t in TARGETS:
                for c in ["A", "C"]:
                    th = threshold_for_recall(scores[c], y_n[va], t)
                    oracle_rows.append({"seed": seed, "fold": fold, "level": "fold",
                                        "scores": "original SVM (A/B)" if c == "A"
                                        else "retrained SVM (C/C')", "target": t,
                                        "eliminated": 1 - (scores[c] >= th).mean(),
                                        "pr_auc": average_precision_score(y_n[va], scores[c])})
            for c in CONFIGS:
                fold_rows.append({"seed": seed, "fold": fold, "config": c,
                                  "n_train_new": len(tr), "n_val": len(va),
                                  "n_val_eligible": int(y_n[va].sum()),
                                  **fold_metrics(y_n[va], scores[c], thr[c])})
                val[c][va] = scores[c]
                for t in NOMINAL:
                    thr_val[c][t][va] = thr[c][t]

        # Oracle diagnostic: threshold chosen ON the pooled validation scores
        for c in ["A", "C"]:
            for t in TARGETS:
                th = threshold_for_recall(val[c], y_n, t)
                flag = val[c] >= th
                oracle_rows.append({"seed": seed, "fold": np.nan, "level": "pooled",
                                    "scores": "original SVM (A/B)"
                                    if c == "A" else "retrained SVM (C/C')",
                                    "target": t, "eliminated": 1 - flag.mean(),
                                    "pr_auc": average_precision_score(y_n, val[c])})
        # Pooled over the 5 validation folds of this seed (each new paper once)
        for c in CONFIGS:
            for t in NOMINAL:
                if np.isnan(thr_val[c][t]).any():
                    continue
                flag = val[c] >= thr_val[c][t]
                tp = int(y_n[flag].sum())
                pooled_rows.append({
                    "seed": seed, "config": c, "target": t,
                    "official_target": t in TARGETS,
                    "recall": tp / y_n.sum(),
                    "precision": tp / flag.sum() if flag.any() else np.nan,
                    "eliminated": 1 - flag.mean(),
                    "missed": int(y_n.sum() - tp),
                    "n_eliminated": int((~flag).sum()),
                    "n_eliminated_eligible": int(y_n[~flag].sum()),
                    "meets_target": tp / y_n.sum() >= t})
    return pd.DataFrame(fold_rows), pd.DataFrame(pooled_rows), pd.DataFrame(oracle_rows)


def corrected_interval(d, n_train, n_test):
    """Nadeau-Bengio corrected 95 % CI and p-value of a mean over CV runs."""
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    n = len(d)
    mean, var = d.mean(), d.var(ddof=1)
    se = np.sqrt((1 / n + n_test / n_train) * var)
    if se == 0:
        return mean, mean, mean, np.nan
    q = stats.t.ppf(0.975, n - 1)
    return mean, mean - q * se, mean + q * se, 2 * stats.t.sf(abs(mean) / se, n - 1)


def fold_summary(folds):
    metrics = [c for c in folds.columns if c not in
               ("seed", "fold", "config", "n_train_new", "n_val", "n_val_eligible")]
    rows = []
    for c, g in folds.groupby("config"):
        for m in metrics:
            rows.append({"config": c, "metric": m, "mean": g[m].mean(),
                         "std_runs": g[m].std(),
                         "std_seed_means": g.groupby("seed")[m].mean().std()})
    return pd.DataFrame(rows)


def pooled_summary(pooled):
    return (pooled.groupby(["config", "target"])
            .agg(recall_mean=("recall", "mean"), recall_std=("recall", "std"),
                 recall_min=("recall", "min"),
                 eliminated_mean=("eliminated", "mean"),
                 eliminated_std=("eliminated", "std"),
                 precision_mean=("precision", "mean"),
                 missed_mean=("missed", "mean"), missed_min=("missed", "min"),
                 missed_max=("missed", "max"),
                 n_eliminated_mean=("n_eliminated", "mean"),
                 frac_seeds_meeting_target=("meets_target", "mean"))
            .reset_index())


def paired(folds, pooled):
    """Paired differences B-A, C-B, C-A: fold level (50 runs, corrected CI)
    and pooled-per-seed level (10 seeds)."""
    n_train = folds["n_train_new"].mean()
    n_test = folds["n_val"].mean()
    w = folds.set_index(["seed", "fold", "config"])
    pw = pooled.set_index(["seed", "target", "config"])
    metrics = (["pr_auc", "precision", "recall", "f2"]
               + [f"{m}_r{k(t)}" for t in TARGETS
                  for m in ("recall", "eliminated", "precision", "missed")])
    rows = []
    for a, b in [("A", "B"), ("B", "C"), ("A", "C"), ("C", "Cn"), ("B", "Cn")]:
        A, B = w.xs(a, level="config"), w.xs(b, level="config")
        for m in metrics:
            d = (B[m] - A[m]).dropna()
            mean, lo, hi, p = corrected_interval(d, n_train, n_test)
            rows.append({"comparison": f"{b}-{a}", "level": "fold (50 runs)",
                         "metric": m, "delta_mean": mean, "ci95_low": lo,
                         "ci95_high": hi, "p_corrected": p,
                         "frac_better": (d > 0).mean(), "frac_worse": (d < 0).mean()})
        for t in TARGETS:
            for m in ("recall", "eliminated", "missed", "precision"):
                d = (pw.xs((t, b), level=("target", "config"))[m]
                     - pw.xs((t, a), level=("target", "config"))[m])
                rows.append({"comparison": f"{b}-{a}", "level": "pooled per seed (10)",
                             "metric": f"{m}_r{k(t)}", "delta_mean": d.mean(),
                             "ci95_low": d.min(), "ci95_high": d.max(),
                             "p_corrected": np.nan,
                             "frac_better": (d > 0).mean(), "frac_worse": (d < 0).mean()})
    out = pd.DataFrame(rows)
    # for the pooled level the "interval" columns are the min / max over seeds
    return out


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def figure_targets(pooled):
    """Recall reached and share eliminated at the 3 official targets."""
    off = pooled[pooled["official_target"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    offsets = {"A": -0.22, "B": 0.0, "C": 0.22}
    rng = np.random.default_rng(0)
    for ax, m, title in [(axes[0], "recall", "Recall reached on the new papers"),
                         (axes[1], "eliminated", "Share of papers eliminated")]:
        for i, t in enumerate(TARGETS):
            for c in MAIN:
                v = off[(off["target"] == t) & (off["config"] == c)][m].values
                x = i + offsets[c]
                ax.scatter(x + rng.uniform(-0.05, 0.05, len(v)), v, s=14,
                           color=COLORS[c], alpha=0.45, linewidths=0)
                ax.plot([x - 0.08, x + 0.08], [v.mean()] * 2, color=COLORS[c], lw=2)
            if m == "recall":
                ax.plot([i - 0.38, i + 0.38], [t, t], color=TEXT2, lw=1, ls="--")
        ax.set_xticks(range(len(TARGETS)))
        ax.set_xticklabels([f"target {k(t)} %" for t in TARGETS], color=TEXT)
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        style(ax)
    axes[0].text(2.4, 0.98, "dashed = target", color=TEXT2, fontsize=8, ha="right",
                 va="bottom")
    handles = [plt.Line2D([], [], color=COLORS[c], marker="o", lw=2, label=CONFIG_NAMES[c])
               for c in MAIN]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9,
               labelcolor=TEXT)
    fig.text(0.01, 0.005, "Dots: one seed (5 validation folds pooled, 197 new papers). "
             "Bars: mean over 10 seeds.", color=TEXT2, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(f"{OUT}/fig_targets.png", dpi=150)
    plt.close(fig)


def figure_tradeoff(pooled):
    """Operating curves: recall reached vs share eliminated, nominal targets."""
    fig, ax = plt.subplots(figsize=(7, 4.6))
    s = pooled_summary(pooled)
    for c in ["B", "C", "Cn"]:
        g = s[s["config"] == c].sort_values("target")
        ax.plot(g["eliminated_mean"], g["recall_mean"], color=COLORS[c], lw=2,
                marker="o", ms=5, label=CONFIG_NAMES[c])
        for _, r in g.iterrows():
            if r["target"] in (0.90, 0.95, 0.98):
                ax.annotate(f"{k(r['target'])}", (r["eliminated_mean"], r["recall_mean"]),
                            textcoords="offset points", xytext={"B": (6, -12), "C": (8, 4), "Cn": (-20, -12)}[c],
                            fontsize=8, color=TEXT2)
    g = s[s["config"] == "A"]
    ax.scatter(g["eliminated_mean"], g["recall_mean"], color=COLORS["A"], s=40,
               zorder=3, label=CONFIG_NAMES["A"])
    for _, r in g.iterrows():
        ax.annotate(f"A{k(r['target'])}", (r["eliminated_mean"], r["recall_mean"]),
                    textcoords="offset points", xytext=(-8, 8), fontsize=8,
                    color=TEXT2, ha="right")
    ax.set_xlabel("Share of papers eliminated (mean over 10 seeds)", color=TEXT, fontsize=9)
    ax.set_ylabel("Recall reached (mean over 10 seeds)", color=TEXT, fontsize=9)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_title("Operating points (labels = nominal recall target, %)", color=TEXT,
                 fontsize=11, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="lower left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_operating_points.png", dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    orig, new = load_dev()
    print(f"{len(orig)} original + {len(new)} new dev papers "
          f"({new['label'].sum()} eligible new); final-test papers dropped")
    folds, pooled, oracle = run(orig, new)
    oracle.to_csv(f"{OUT}/oracle_diagnostic.csv", index=False)
    osum = oracle.groupby(["level", "scores", "target"]).agg(
        eliminated_mean=("eliminated", "mean"), eliminated_std=("eliminated", "std"),
        pr_auc_mean=("pr_auc", "mean")).reset_index()
    # paired C - A difference of the share eliminated at equal recall
    key = ["level", "seed", "fold", "target"]
    w = oracle.fillna({"fold": -1}).pivot_table(index=key, columns="scores",
                                                 values="eliminated")
    d = (w["retrained SVM (C/C')"] - w["original SVM (A/B)"]).rename("d").reset_index()
    dsum = d.groupby(["level", "target"])["d"].agg(
        delta_mean="mean", delta_std="std",
        frac_C_better=lambda x: (x > 0).mean(), frac_C_worse=lambda x: (x < 0).mean())
    osum = osum.merge(dsum.reset_index(), on=["level", "target"])
    osum.to_csv(f"{OUT}/oracle_summary.csv", index=False)
    print(osum.round(3))

    folds.to_csv(f"{OUT}/fold_runs.csv", index=False)
    pooled.to_csv(f"{OUT}/pooled_per_seed.csv", index=False)
    fs, ps, pd_ = fold_summary(folds), pooled_summary(pooled), paired(folds, pooled)
    fs.to_csv(f"{OUT}/summary_folds.csv", index=False)
    ps.to_csv(f"{OUT}/summary_pooled.csv", index=False)
    pd_.to_csv(f"{OUT}/paired_differences.csv", index=False)
    with open(f"{OUT}/config.json", "w", encoding="utf-8") as f:
        json.dump({"model": "src.models.svm_tfidf_hand.make_model(hand=True), "
                            "input model_input(df, with_extra=True)",
                   "original_model": ORIGINAL_MODEL,
                   "data": ["data/labeled_500.csv", "data/split_500.csv (role == dev)"],
                   "seeds": SEEDS, "n_splits": N_SPLITS,
                   "inner_cv": "StratifiedKFold(3, shuffle=True, random_state=0)",
                   "targets": list(TARGETS), "nominal_targets_explored": NOMINAL,
                   "threshold_rule": "highest score keeping recall >= target on "
                                     "calibration scores (src.recall_targets)",
                   "default_threshold": "decision_function >= 0",
                   "final_test_used": False}, f, indent=2)
    figure_targets(pooled)
    figure_tradeoff(pooled)

    pd.set_option("display.width", 220)
    print(fs.pivot(index="metric", columns="config", values="mean").round(3))
    print(ps.round(3).to_string(index=False))
    print(pd_.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
