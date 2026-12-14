"""
Three per-criterion SVMs that explain WHY a paper is rejected.

One binary model per inclusion criterion (health, lmic, newdata). The positive
class is "criterion NOT met".

Data
  - Labels: data/labels_reasons.csv (1 = met, 0 = not met, blank = unknown).
  - The 397 development papers only; the 100 final-test papers are never used.
  - Each model is trained only on the papers where its criterion is known.

Model
  Same pipeline and input as configuration B of the screening SVM: TF-IDF on
  title + abstract + affiliations + MeSH, plus the handcrafted features
  (src/models/svm_tfidf_hand.py). Two versions are evaluated:
  - fixed : the hyperparameters of configuration B;
  - tuned : nested search, same grid and method as the other SVM scripts
            (src.evaluation.tuned, 3 inner folds, PR-AUC). This one is saved.

Evaluation
  5-fold StratifiedKFold, SEED = 0, out-of-fold (OOF) predictions, decision
  threshold 0. A paper whose criterion is unknown is never in the training set
  of that criterion: its score is the mean of the 5 fold models.

How to read the results
  A rejected paper only has the criteria named by the annotator; the others are
  blank. So nearly every "met" label comes from an ELIGIBLE paper, and a model
  can score well by recognising rejected papers in general. Two checks:
  - criteria flagged per rejected paper (flagging all 3 always "finds" the
    right one);
  - roc_auc_among_rejected: does the score separate the papers rejected for
    this criterion from the papers rejected for another one? 0.5 = no.
    This is a lower bound: an unnamed criterion may fail too.

The LLM answers are read from the cached files; no API call is made. As in
src/llm_screening_eval.py, "no" and "uncertain" both count as not met.

Usage (from the repo root): python -m src.criterion_models
Writes results/criteria/*.csv and results/models/criterion_<name>.joblib
"""
import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from src.evaluation import CV, read_dev, tuned
from src.llm_screening_eval import load_llm
from src.models.svm_tfidf_hand import PARAM_GRID, make_model, model_input

REASONS = "data/labels_reasons.csv"
OUT = "results/criteria"
MODELS = "results/models"
# criterion -> (name used in the rejection reasons, column of the LLM answers)
CRITERIA = {"health": ("Santé humaine", "hh"),
            "lmic": ("Pays LMIC", "lmic"),
            "newdata": ("Nouveau dataset", "nd")}
VERSIONS = {"fixed": lambda: make_model(hand=True),
            "tuned": tuned(lambda: make_model(hand=True), PARAM_GRID)}
MAIN = "tuned"
# Below this number of "not met" papers (about 10 per test fold), the metrics
# are reported as unreliable. Rule of thumb, not a statistical test.
MIN_NOT_MET = 50


# ---------------------------------------------------------------- reason text
def reason_from_predictions(not_met, scores=None):
    """Rejection reason of one rejected paper, in the annotation format.

    not_met: dict criterion -> True if the model predicts "not met".
    scores:  optional dict criterion -> score (higher = more likely not met).
             If no criterion is flagged, the highest one is given as "Incertain".

    {"health": 0, "lmic": 1, "newdata": 1}
        -> "Pays LMIC : Non + Nouveau dataset : Non"
    """
    failed = [name for c, (name, _) in CRITERIA.items() if not_met[c]]
    if failed:
        return " + ".join(f"{name} : Non" for name in failed)
    if scores is not None:
        closest = max(CRITERIA, key=lambda c: scores[c])
        return f"{CRITERIA[closest][0]} : Incertain"
    return "Motif non identifié"


def explain(df):
    """Reasons for a DataFrame of rejected papers, with the saved models.

    df needs the columns title, abstract, affiliations, mesh, pub_types.
    """
    X = model_input(df, with_extra=True)
    scores = {}
    for c in CRITERIA:
        bundle = joblib.load(f"{MODELS}/criterion_{c}.joblib")
        scores[c] = bundle["model"].decision_function(X) - bundle["threshold"]
    return pd.DataFrame(scores, index=df.index).apply(
        lambda s: reason_from_predictions(s >= 0, s), axis=1)


# ---------------------------------------------------------------- data, scores
def load_data():
    reasons = pd.read_csv(REASONS)[["pmid", *CRITERIA]]
    df = read_dev().merge(reasons, on="pmid", how="left", validate="one_to_one")
    assert len(df) == 397
    return df


def fold_scores(make, X, known, y):
    """OOF scores of the known papers, mean fold-model score of the others."""
    scores = np.zeros(len(X))
    folds = np.full(len(X), -1)
    ids, unknown = np.flatnonzero(known), np.flatnonzero(~known)
    for k, (tr, te) in enumerate(CV.split(ids, y[ids])):
        model = make().fit(X.iloc[ids[tr]], y[ids[tr]])
        scores[ids[te]] = model.decision_function(X.iloc[ids[te]])
        folds[ids[te]] = k
        scores[unknown] += model.decision_function(X.iloc[unknown]) / CV.n_splits
    return scores, folds


def metrics(y, s, folds):
    pred = s >= 0
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    per_fold = [average_precision_score(y[folds == k], s[folds == k])
                for k in range(CV.n_splits)]
    return {"known": len(y), "not_met": int(y.sum()),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "pr_auc_mean_folds": np.mean(per_fold), "pr_auc_std_folds": np.std(per_fold),
            "pr_auc_oof": average_precision_score(y, s), "pr_auc_chance": y.mean(),
            "tp": tp, "fn": fn, "fp": fp, "tn": tn}


# ---------------------------------------------------------------- SVM vs LLM
def detection(df, flags, reference="llm"):
    """Share of the failing criteria that each method finds, on the same papers."""
    rejected, rows = df["label"] == 0, []
    for c in CRITERIA:
        fail, elig = rejected & (df[c] == 0), df["label"] == 1
        ref = flags[reference].loc[fail, c]
        for method, f in flags.items():
            hit = f.loc[fail, c]
            ci = binomtest(int(hit.sum()), len(hit)).proportion_ci(method="wilson")
            only, only_ref = int((hit & ~ref).sum()), int((~hit & ref).sum())
            rows.append({
                "criterion": c, "method": method, "failing_papers": len(hit),
                "found": int(hit.sum()), "found_rate": hit.mean(),
                "ci95_low": ci.low, "ci95_high": ci.high,
                "false_alarms_on_eligible": int(f.loc[elig, c].sum()),
                "false_alarm_rate": f.loc[elig, c].mean(),
                f"found_only_by_{reference}": only_ref, "found_only_by_method": only,
                "p_mcnemar": binomtest(only, only + only_ref).pvalue
                if only + only_ref else 1.0})
    return pd.DataFrame(rows)


def per_paper(df, flags):
    """All rejected papers: are the criteria named by the annotator found?"""
    rejected = df["label"] == 0
    named = df.loc[rejected, list(CRITERIA)] == 0
    assert named.any(axis=1).all()
    rows = []
    for method, f in flags.items():
        f = f.loc[rejected, list(CRITERIA)]
        rows.append({"method": method, "rejected_papers": len(f),
                     "all_named_criteria_found": (f | ~named).all(axis=1).mean(),
                     "exactly_the_named_criteria": (f == named).all(axis=1).mean(),
                     "no_criterion_flagged": (~f.any(axis=1)).mean(),
                     "criteria_flagged_per_paper": f.sum(axis=1).mean(),
                     "criteria_named_per_paper": named.sum(axis=1).mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    df = load_data()
    X = model_input(df, with_extra=True)
    rejected = (df["label"] == 0).values
    scores = {v: pd.DataFrame(index=df.index) for v in VERSIONS}
    results, hyperparameters = [], []

    for c in CRITERIA:
        known = df[c].notna().values
        y = (df[c] == 0).astype(int).values           # 1 = criterion NOT met
        for version, make in VERSIONS.items():
            s, folds = fold_scores(make, X, known, y)
            scores[version][c] = s
            results.append({"criterion": c, "version": version,
                            **metrics(y[known], s[known], folds[known]),
                            "roc_auc_among_rejected": roc_auc_score(y[rejected], s[rejected])})
            print(f"{c} / {version} done", flush=True)
        if y.sum() < MIN_NOT_MET:
            print(f"WARNING: only {y.sum()} 'not met' papers for {c}: unreliable")

        search = VERSIONS[MAIN]().fit(X[known], y[known])
        hyperparameters.append({"criterion": c, **search.best_params_})
        joblib.dump({
            "model": search.best_estimator_, "threshold": 0.0, "criterion": c,
            "positive_class": "criterion not met",
            "trained_on": f"{known.sum()} development papers where {c} is known",
            "input": "src.models.svm_tfidf_hand.model_input(df, with_extra=True)",
        }, f"{MODELS}/criterion_{c}.joblib")

    results = pd.DataFrame(results)
    results["reliable"] = results["not_met"] >= MIN_NOT_MET

    llm = load_llm(df[["pmid"]].copy()).set_index("pmid").loc[df["pmid"]].reset_index()
    assert llm["parse_ok"].all()
    answers = pd.DataFrame({c: llm[col] for c, (_, col) in CRITERIA.items()})
    flags = {"llm": answers.ne("yes"), "llm_strict_no": answers.eq("no"),
             **{f"svm_{v}": scores[v] >= 0 for v in VERSIONS}}
    found, papers = detection(df, flags), per_paper(df, flags)

    main_scores = scores[MAIN]
    oof = df[["pmid", "label", *CRITERIA]].join(main_scores.add_prefix("svm_score_not_met_"))
    oof = oof.join(answers.add_prefix("llm_answer_"))
    oof["svm_reason"] = [
        reason_from_predictions(s >= 0, s) if r else ""
        for r, (_, s) in zip(rejected, main_scores.iterrows())]

    results.to_csv(f"{OUT}/oof_metrics.csv", index=False)
    pd.DataFrame(hyperparameters).to_csv(f"{OUT}/hyperparameters.csv", index=False)
    found.to_csv(f"{OUT}/svm_vs_llm_by_criterion.csv", index=False)
    papers.to_csv(f"{OUT}/svm_vs_llm_by_paper.csv", index=False)
    oof.to_csv(f"{OUT}/oof_predictions.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", None)
    for table in (results, pd.DataFrame(hyperparameters), found, papers):
        print("\n" + table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
