"""
LLM screening (Claude Haiku 5.5, zero-shot): frozen thresholds and single
evaluation on the 100 final-test papers, next to the final SVM (config B).

Stage freeze (development data only, no API call)
  Thresholds on the LLM eligibility score of the 397 dev papers (cached
  answers, src/recall_targets rule): main target 98 %, alternative 95 %
  (same choice as the final SVM). Written once to
  results/llm_screening/frozen_thresholds.json, never overwritten.

Stage evaluate (no API call: the test answers must be cached first with
  `python -m src.llm_screening run --yes --target test`)
  LLM with its frozen thresholds and the final SVM B with its frozen
  thresholds (results/models/svm_final_B.json, test scores from
  results/final_test/final_test_scores.csv) on the same 100 papers.
  95 % CIs: percentile bootstrap over the test papers (5000 resamples) and
  exact Clopper-Pearson intervals for recall / false negatives; paired
  bootstrap differences LLM - SVM. Nothing is changed after this evaluation.

Inputs : results/llm_screening/raw_test/*.json (cached answers),
         results/final_test/final_test_scores.csv, results/models/svm_final_B.json
Outputs: results/llm_screening/frozen_thresholds.json (freeze, written once),
         results/llm_screening/final_test/{results,paired_llm_minus_svm,per_paper}.csv
         and config.json (evaluate)

Usage: python -m src.llm_final_test freeze
       python -m src.llm_final_test evaluate
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             fbeta_score, precision_score, recall_score)

from src.llm_screening import FROZEN, MODEL, OUT, load_dev, load_test
from src.llm_screening_eval import load_llm
from src.recall_targets import threshold_for_recall

MAIN, ALT = 0.98, 0.95
N_BOOT, BOOT_SEED = 5000, 0
RESULTS = f"{OUT}/final_test"


def freeze():
    if os.path.exists(FROZEN):
        print(f"{FROZEN} exists: kept unchanged")
        print(open(FROZEN, encoding="utf-8").read())
        return
    dev = load_llm(load_dev())
    assert dev["latency_s"].notna().all(), "missing dev answers"
    y, s = dev["label"].values, dev["llm_score"].values
    frozen = {"model": MODEL, "score": "eligibility_score (clipped to [0, 1]; failed "
                                       "answers scored 1.0)",
              "calibration": "397 development papers, first pass (results/llm_screening/raw)",
              "rule": "highest score keeping recall >= target (src.recall_targets)",
              "main_target": MAIN, "alternative_target": ALT,
              "thresholds": {str(t): float(threshold_for_recall(s, y, t))
                             for t in (0.90, ALT, MAIN)},
              "frozen_at": pd.Timestamp.now().isoformat(timespec="seconds")}
    with open(FROZEN, "w", encoding="utf-8") as f:
        json.dump(frozen, f, indent=2)
    print(json.dumps(frozen, indent=2))


def metrics(y, s, thr):
    pred = (s >= thr).astype(int)
    return {"pr_auc": average_precision_score(y, s), "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred, zero_division=0),
            "f2": fbeta_score(y, pred, beta=2, zero_division=0),
            "eliminated": 1 - pred.mean(),
            "wss": (1 - pred.mean()) - (1 - recall_score(y, pred)),
            "false_negatives": int(((pred == 0) & (y == 1)).sum()),
            "false_positives": int(((pred == 1) & (y == 0)).sum())}


def evaluate():
    frozen = json.load(open(FROZEN, encoding="utf-8"))
    test = load_llm(load_test(), raw=f"{OUT}/raw_test")
    if test["latency_s"].isna().any():
        raise SystemExit("missing test answers: run the LLM on the test papers first")
    svm = pd.read_csv("results/final_test/final_test_scores.csv")
    svm_thr = json.load(open("results/models/svm_final_B.json", encoding="utf-8"))["thresholds"]
    df = test.merge(svm.rename(columns={"score": "svm_score"})[["pmid", "svm_score"]],
                    on="pmid")
    assert len(df) == 100
    y = df["label"].values
    s_llm, s_svm = df["llm_score"].values, df["svm_score"].values

    configs = [("LLM", MAIN, s_llm, frozen["thresholds"][str(MAIN)]),
               ("LLM", ALT, s_llm, frozen["thresholds"][str(ALT)]),
               ("SVM B", MAIN, s_svm, svm_thr[str(MAIN)]),
               ("SVM B", ALT, s_svm, svm_thr[str(ALT)])]
    rng = np.random.default_rng(BOOT_SEED)
    boots = [i for i in (rng.integers(0, len(y), len(y)) for _ in range(N_BOOT))
             if 0 < y[i].sum() < len(i)]

    rows = []
    for name, t, s, thr in configs:
        point = metrics(y, s, thr)
        bs = pd.DataFrame([metrics(y[i], s[i], thr) for i in boots])
        row = {"model": name, "target": t, "threshold": thr}
        for m, v in point.items():
            row[m] = v
            row[f"{m}_ci_low"] = bs[m].quantile(0.025)
            row[f"{m}_ci_high"] = bs[m].quantile(0.975)
        tp = int(round(point["recall"] * y.sum()))
        ci = binomtest(tp, int(y.sum())).proportion_ci(method="exact")
        row["recall_exact_ci_low"], row["recall_exact_ci_high"] = ci.low, ci.high
        row["fn_exact_ci_low"] = (1 - ci.high) * y.sum()
        row["fn_exact_ci_high"] = (1 - ci.low) * y.sum()
        rows.append(row)
    # LLM binary decision, for reference
    point = metrics(y, df["llm_eligible"].astype(float).values, 0.5)
    rows.append({"model": "LLM eligible field", "target": np.nan, "threshold": np.nan,
                 **{m: v for m, v in point.items() if m != "pr_auc"}})
    res = pd.DataFrame(rows)

    diffs = []
    for t in (MAIN, ALT):
        tl, ts = frozen["thresholds"][str(t)], svm_thr[str(t)]
        names = ("recall", "eliminated", "false_negatives", "precision", "wss")
        d = np.array([[metrics(y[i], s_llm[i], tl)[m] - metrics(y[i], s_svm[i], ts)[m]
                       for m in names] for i in boots])
        pl, ps = metrics(y, s_llm, tl), metrics(y, s_svm, ts)
        for j, m in enumerate(names):
            diffs.append({"target": t, "metric": m, "llm_minus_svm": pl[m] - ps[m],
                          "ci_low": np.quantile(d[:, j], 0.025),
                          "ci_high": np.quantile(d[:, j], 0.975)})
    d = np.array([average_precision_score(y[i], s_llm[i]) - average_precision_score(y[i], s_svm[i])
                  for i in boots])
    diffs.append({"target": np.nan, "metric": "pr_auc",
                  "llm_minus_svm": average_precision_score(y, s_llm) - average_precision_score(y, s_svm),
                  "ci_low": np.quantile(d, 0.025), "ci_high": np.quantile(d, 0.975)})
    diffs = pd.DataFrame(diffs)

    os.makedirs(RESULTS, exist_ok=True)
    res.to_csv(f"{RESULTS}/results.csv", index=False)
    diffs.to_csv(f"{RESULTS}/paired_llm_minus_svm.csv", index=False)
    cols = ["pmid", "label", "llm_eligible", "llm_score", "hh", "lmic", "nd",
            "lmic_countries", "hh_why", "lmic_why", "nd_why", "svm_score"]
    df[cols].to_csv(f"{RESULTS}/per_paper.csv", index=False)
    cost = (df["input_tokens"].sum() * 0.10 + df["output_tokens"].sum() * 0.50) / 1e6
    with open(f"{RESULTS}/config.json", "w", encoding="utf-8") as f:
        json.dump({"frozen_thresholds": FROZEN, "svm": "results/models/svm_final_B.json",
                   "bootstrap": {"n": len(boots), "seed": BOOT_SEED},
                   "test_cost_usd": cost, "test_set_uses": "used twice: SVM (A/B), then LLM; recomputed once after a "
                                    "label correction, same models and thresholds"}, f, indent=2)
    pd.set_option("display.width", 250)
    print(res.round(3).T.to_string())
    print(diffs.round(3).to_string(index=False))
    print(f"test inference cost: ${cost:.4f}")


if __name__ == "__main__":
    {"freeze": freeze, "evaluate": evaluate}[sys.argv[1]]()
