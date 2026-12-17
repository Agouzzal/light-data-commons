"""
Final model (configuration B) and single evaluation on the 100 final-test papers.

Step 1 - freeze (no test data involved)
  Model: the original SVM trained on the 200 original papers
  (results/models/svm_tfidf_extra_hand_original200.joblib), unchanged.
  Thresholds: recomputed on its scores of the 197 NEW development papers
  (rule of src/recall_targets.threshold_for_recall).
  Main operating point: recall target 98 %; alternative: 95 %.
  The bundle is written to results/models/svm_final_B.joblib (+ JSON) and is
  NEVER recomputed: if it exists, it is loaded as is.

Step 2 - evaluate (once)
  Configurations A (original thresholds) and B (recalibrated thresholds) on
  the 100 final-test papers. 95 % confidence intervals: percentile bootstrap
  over the test papers (5000 resamples), plus paired B - A differences.

Inputs : data/labeled_500.csv, data/split_500.csv (role == test),
         results/models/svm_tfidf_extra_hand_original200.joblib
Outputs: results/models/svm_final_B.joblib + .json (only if absent),
         results/final_test/final_test_results.csv, final_test_paired_B_minus_A.csv,
         final_test_scores.csv, config.json

Usage: python -m src.final_test
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, fbeta_score,
                             precision_score, recall_score)

from src.models.svm_tfidf_hand import model_input
from src.recall_targets import threshold_for_recall

ORIGINAL = "results/models/svm_tfidf_extra_hand_original200.joblib"
FINAL = "results/models/svm_final_B.joblib"
OUT = "results/final_test"
MAIN, ALT = 0.98, 0.95
N_BOOT, BOOT_SEED = 5000, 0


def load(role):
    split = pd.read_csv("data/split_500.csv")
    pmids = set(split.loc[split["role"] == role, "pmid"])
    data = pd.read_csv("data/labeled_500.csv")
    return data[data["pmid"].isin(pmids)].reset_index(drop=True)


def freeze():
    """Final bundle, built from development data only."""
    if os.path.exists(FINAL):
        print(f"{FINAL} exists: loaded unchanged")
        return joblib.load(FINAL)
    original = joblib.load(ORIGINAL)
    dev = load("dev")
    new = dev[dev["batch"] == "new"].reset_index(drop=True)
    assert len(new) == 197
    s = original["model"].decision_function(model_input(new, True))
    y = new["label"].values
    thresholds = {t: float(threshold_for_recall(s, y, t)) for t in (MAIN, ALT)}
    bundle = {
        "model": original["model"],
        "thresholds": thresholds,
        "main_target": MAIN, "alternative_target": ALT,
        "configuration": "B: original SVM (200 original papers), thresholds "
                         "recalibrated on the 197 new development papers",
        "input": "src.models.svm_tfidf_hand.model_input(df, with_extra=True)",
        "decision": "eligible if decision_function(x) >= thresholds[target]",
        "original_thresholds_A": {float(t): float(v)
                                  for t, v in original["thresholds"].items()},
    }
    joblib.dump(bundle, FINAL)
    with open(FINAL.replace(".joblib", ".json"), "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in bundle.items() if k != "model"}, f, indent=2,
                  default=str)
    print(f"Final bundle frozen: {FINAL}  thresholds={thresholds}")
    return bundle


def metrics(y, s, thr):
    pred = (s >= thr).astype(int)
    return {"pr_auc": average_precision_score(y, s),
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred),
            "f2": fbeta_score(y, pred, beta=2),
            "eliminated": 1 - pred.mean(),
            "false_negatives": int(((pred == 0) & (y == 1)).sum()),
            "false_positives": int(((pred == 1) & (y == 0)).sum())}


def evaluate(bundle):
    test = load("test")
    assert len(test) == 100
    y = test["label"].values
    s = bundle["model"].decision_function(model_input(test, True))
    thr_a, thr_b = bundle["original_thresholds_A"], bundle["thresholds"]
    configs = [("B", MAIN, thr_b[MAIN]), ("B", ALT, thr_b[ALT]),
               ("A", MAIN, thr_a[MAIN]), ("A", ALT, thr_a[ALT])]

    rng = np.random.default_rng(BOOT_SEED)
    boots = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
    boots = [i for i in boots if 0 < y[i].sum() < len(i)]

    rows = []
    for c, t, thr in configs:
        point = metrics(y, s, thr)
        bs = pd.DataFrame([metrics(y[i], s[i], thr) for i in boots])
        row = {"config": c, "target": t, "threshold": thr, "n_test": len(y),
               "n_eligible": int(y.sum())}
        for m, v in point.items():
            row[m] = v
            row[f"{m}_ci_low"] = bs[m].quantile(0.025)
            row[f"{m}_ci_high"] = bs[m].quantile(0.975)
        rows.append(row)
    res = pd.DataFrame(rows)

    # Paired B - A differences (same papers, same bootstrap resamples)
    diff = []
    for t in (MAIN, ALT):
        da = [(metrics(y[i], s[i], thr_b[t])[m] - metrics(y[i], s[i], thr_a[t])[m])
              for i in boots for m in ("recall", "eliminated", "false_negatives")]
        da = np.array(da).reshape(len(boots), 3)
        pa, pb = metrics(y, s, thr_a[t]), metrics(y, s, thr_b[t])
        for j, m in enumerate(("recall", "eliminated", "false_negatives")):
            diff.append({"target": t, "metric": m, "delta_B_minus_A": pb[m] - pa[m],
                         "ci_low": np.quantile(da[:, j], 0.025),
                         "ci_high": np.quantile(da[:, j], 0.975)})
    diff = pd.DataFrame(diff)

    os.makedirs(OUT, exist_ok=True)
    res.to_csv(f"{OUT}/final_test_results.csv", index=False)
    diff.to_csv(f"{OUT}/final_test_paired_B_minus_A.csv", index=False)
    pd.DataFrame({"pmid": test["pmid"], "label": y, "score": s}).to_csv(
        f"{OUT}/final_test_scores.csv", index=False)
    with open(f"{OUT}/config.json", "w", encoding="utf-8") as f:
        json.dump({"bundle": FINAL, "test": "data/split_500.csv role == test",
                   "bootstrap": {"n": len(boots), "seed": BOOT_SEED,
                                 "method": "percentile, resampling test papers"},
                   "test_set_uses": "used twice: SVM (A/B), then LLM; recomputed once after a "
                                    "label correction, same models and thresholds"}, f, indent=2)

    pd.set_option("display.width", 250)
    print(res.round(3).T.to_string())
    print(diff.round(3).to_string(index=False))


if __name__ == "__main__":
    bundle = freeze()
    evaluate(bundle)
