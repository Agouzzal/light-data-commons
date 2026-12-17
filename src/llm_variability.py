"""
Run-to-run variability of the zero-shot LLM: the same 397 dev papers were
asked twice with an identical request (results/llm_screening/raw and
raw_rep2). NO API call.

Reports: agreement of the global decision and of each criterion (raw and
Cohen's kappa), score stability, decision flips at the frozen thresholds, and
the CV comparison with the SVM (same protocol as src/llm_screening_eval.py)
recomputed with the second-pass scores.

Inputs : results/llm_screening/raw/ and raw_rep2/ (cached answers),
         results/llm_screening/summary.csv, frozen_thresholds.json
Outputs: results/llm_screening/variability_agreement.csv, variability_scores.csv,
         variability_cv_pass1_vs_pass2.csv

Usage: python -m src.llm_variability
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

from src.llm_screening import FROZEN, OUT, load_dev
from src.llm_screening_eval import compare, load_llm, summarize


def main():
    dev = load_dev()
    a, b = load_llm(dev), load_llm(dev, raw=f"{OUT}/raw_rep2")
    assert a["latency_s"].notna().all() and b["latency_s"].notna().all()
    assert (a["pmid"].values == b["pmid"].values).all()
    rows = []
    for name, col in [("eligible (global)", "llm_eligible"), ("human_health", "hh"),
                      ("lmic", "lmic"), ("new_dataset", "nd")]:
        rows.append({"item": name, "agreement": (a[col] == b[col]).mean(),
                     "cohen_kappa": cohen_kappa_score(a[col].astype(str), b[col].astype(str)),
                     "n_changed": int((a[col] != b[col]).sum())})
    sa, sb = a["llm_score"].values, b["llm_score"].values
    frozen = json.load(open(FROZEN, encoding="utf-8"))["thresholds"]
    for t, thr in frozen.items():
        fa, fb = sa >= thr, sb >= thr
        rows.append({"item": f"flag at frozen threshold {t} (score >= {thr})",
                     "agreement": (fa == fb).mean(),
                     "cohen_kappa": cohen_kappa_score(fa, fb),
                     "n_changed": int((fa != fb).sum()),
                     "n_changed_eligible": int(((fa != fb) & (a["label"] == 1)).sum())})
    agree = pd.DataFrame(rows)
    score = pd.DataFrame([{"spearman": spearmanr(sa, sb).statistic,
                           "identical_scores": (sa == sb).mean(),
                           "mean_abs_diff": np.abs(sa - sb).mean(),
                           "max_abs_diff": np.abs(sa - sb).max(),
                           "frac_abs_diff_ge_0.2": (np.abs(sa - sb) >= 0.2).mean()}])

    cv2, _ = compare(b)
    s1 = pd.read_csv(f"{OUT}/summary.csv", header=[0, 1], index_col=0)["mean"]
    s2 = summarize(cv2)["mean"]
    keys = ["pr_auc", "recall", "precision", "f2"] + [f"{m}_r{k}" for k in (90, 95, 98)
                                                      for m in ("recall", "eliminated", "fn")]
    cvcmp = pd.DataFrame({"llm_pass1": s1.loc["llm", keys], "llm_pass2": s2.loc["llm", keys],
                          "svm": s2.loc["svm", keys]})

    agree.to_csv(f"{OUT}/variability_agreement.csv", index=False)
    score.to_csv(f"{OUT}/variability_scores.csv", index=False)
    cvcmp.to_csv(f"{OUT}/variability_cv_pass1_vs_pass2.csv")
    pd.set_option("display.width", 220)
    print(agree.round(3).to_string(index=False))
    print(score.round(3).to_string(index=False))
    print(cvcmp.round(3).to_string())


if __name__ == "__main__":
    main()
