"""
Evaluation of the zero-shot LLM screening (src/llm_screening.py) against the
SVM, on the 397 development papers. NO API call: reads the cached raw responses.

Comparison protocol (no in-sample SVM prediction, no threshold chosen on
evaluation data)
  - 5-fold stratified CV on the 397 dev papers, repeated with 10 seeds.
  - SVM (tfidf_extra_hand, fixed hyperparameters) trained on the 4 training
    folds; its recall-target thresholds come from inner 3-fold OOF scores on
    those training folds (src/recall_targets rule).
  - LLM: zero-shot, nothing is trained; its recall-target thresholds are
    chosen on its eligibility scores of the training (calibration) folds.
  - Both are evaluated on the same evaluation fold; values pooled per seed.
  Default decisions: SVM decision_function >= 0; LLM "eligible" field.

The declared eligibility_score is NOT assumed calibrated: a reliability table
(observed eligible rate per score bin) and the Brier score are reported.

Per criterion: eligible papers meet all three criteria; for not-eligible papers
data/labels_reasons.csv says which criteria fail (0 = not met or uncertain).

Inputs : results/llm_screening/raw/*.json, data/labeled_500.csv, data/split_500.csv,
         data/labels_reasons.csv
Outputs: results/llm_screening/{cv_per_seed,summary,paired_llm_minus_svm,calibration,
         criteria,error_overlap_seed0,cost,per_paper}.csv

Usage: python -m src.llm_screening_eval
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, fbeta_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.llm_screening import (BATCH_DISCOUNT, MODEL, N_FILTER_B, OUT, PRICE_IN,
                               PRICE_OUT, RAW, WORKERS, load_dev)
from src.models.svm_tfidf_hand import make_model as make_svm, model_input
from src.recall_targets import INNER_CV, TARGETS, threshold_for_recall

SEEDS = range(10)
# column of data/labels_reasons.csv -> criterion of the LLM answer
CRITERIA = {"health": "human_health", "lmic": "lmic", "newdata": "new_dataset"}


def k(t):
    return int(round(t * 100))


# ---------------------------------------------------------------- parse
def load_llm(dev, raw=RAW):
    rows = []
    for path in glob.glob(f"{raw}/*.json"):
        rec = json.load(open(path, encoding="utf-8"))
        resp = rec["response"]
        usage = resp.get("usage", {})
        row = {"pmid": rec["pmid"], "latency_s": rec["latency_s"],
               "stop_reason": resp.get("stop_reason"),
               "input_tokens": usage.get("input_tokens", 0),
               "output_tokens": usage.get("output_tokens", 0),
               "cache_read_tokens": usage.get("cache_read_input_tokens") or 0,
               "parse_ok": False}
        text = next((b["text"] for b in resp.get("content", []) if b.get("type") == "text"), None)
        try:
            out = json.loads(text)
            row.update({"llm_eligible": bool(out["eligible"]),
                        "llm_score_raw": float(out["eligibility_score"]),
                        "hh": out["human_health"]["decision"],
                        "lmic": out["lmic"]["decision"],
                        "nd": out["new_dataset"]["decision"],
                        "lmic_countries": out["lmic"]["countries_of_data_collection"],
                        "hh_why": out["human_health"]["justification"],
                        "lmic_why": out["lmic"]["justification"],
                        "nd_why": out["new_dataset"]["justification"],
                        "parse_ok": True})
        except (TypeError, KeyError, ValueError, json.JSONDecodeError):
            pass
        rows.append(row)
    llm = pd.DataFrame(rows)
    df = dev.merge(llm, on="pmid", how="left")
    df["parse_ok"] = df["parse_ok"].fillna(False).astype(bool)
    # Failed / missing answers are scored as eligible (conservative for recall)
    df["llm_score"] = df["llm_score_raw"].clip(0, 1).where(df["parse_ok"], 1.0)
    df["llm_eligible"] = df["llm_eligible"].where(df["parse_ok"], True).astype(bool)
    df["all_three_yes"] = (df["hh"].eq("yes") & df["lmic"].eq("yes") & df["nd"].eq("yes"))
    return df


def failed_criteria(dev):
    reasons = pd.read_csv("data/labels_reasons.csv")
    out = {r["pmid"]: {crit for col, crit in CRITERIA.items() if r[col] == 0}
           for _, r in reasons.iterrows()}
    return dev["pmid"].map(lambda p: out.get(p, set()))


# ---------------------------------------------------------------- CV
def at_threshold(y, s, thr):
    flag = s >= thr
    tp = int(y[flag].sum())
    n_pos = int(y.sum())
    recall = tp / n_pos
    eliminated = 1 - flag.mean()
    return {"recall": recall, "precision": tp / flag.sum() if flag.any() else np.nan,
            "eliminated": eliminated, "wss": eliminated - (1 - recall),
            "fn": n_pos - tp}


def compare(df):
    X, y = model_input(df, True), df["label"].values
    s_llm = df["llm_score"].values
    rows, oof_seed0 = [], {}
    for seed in SEEDS:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        s_svm = np.empty(len(y))
        thr = {m: {t: np.empty(len(y)) for t in TARGETS} for m in ("svm", "llm")}
        for tr, te in cv.split(X, y):
            inner = cross_val_predict(make_svm(hand=True), X.iloc[tr], y[tr], cv=INNER_CV,
                                      method="decision_function")
            s_svm[te] = make_svm(hand=True).fit(X.iloc[tr], y[tr]).decision_function(X.iloc[te])
            for t in TARGETS:
                thr["svm"][t][te] = threshold_for_recall(inner, y[tr], t)
                thr["llm"][t][te] = threshold_for_recall(s_llm[tr], y[tr], t)
        if seed == 0:
            oof_seed0 = {"svm_score": s_svm.copy(), **{f"svm_thr_r{k(t)}": thr["svm"][t].copy()
                                                       for t in TARGETS},
                         **{f"llm_thr_r{k(t)}": thr["llm"][t].copy() for t in TARGETS}}
        for model, s, pred in [("svm", s_svm, (s_svm >= 0).astype(int)),
                               ("llm", s_llm, df["llm_eligible"].astype(int).values)]:
            row = {"seed": seed, "model": model,
                   "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
                   "recall": recall_score(y, pred), "f1": f1_score(y, pred),
                   "f2": fbeta_score(y, pred, beta=2), "fn": int(((pred == 0) & (y == 1)).sum()),
                   "pr_auc": average_precision_score(y, s)}
            for t in TARGETS:
                for m, v in at_threshold(y, s, thr[model][t]).items():
                    row[f"{m}_r{k(t)}"] = v
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(oof_seed0, index=df.index)


def summarize(cv):
    num = [c for c in cv.columns if c not in ("seed", "model")]
    g = cv.groupby("model")[num]
    return pd.concat({"mean": g.mean(), "std_seeds": g.std(), "min": g.min(),
                      "max": g.max()}, axis=1)


def paired(cv):
    a = cv[cv["model"] == "llm"].set_index("seed")
    b = cv[cv["model"] == "svm"].set_index("seed")
    num = [c for c in cv.columns if c not in ("seed", "model")]
    d = a[num] - b[num]
    return pd.DataFrame({"llm_minus_svm_mean": d.mean(), "min": d.min(), "max": d.max(),
                         "frac_llm_better": (d > 0).mean(), "frac_llm_worse": (d < 0).mean()})


# ---------------------------------------------------------------- analyses
def calibration(df):
    bins = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001]
    g = df.assign(bin=pd.cut(df["llm_score"], bins, right=False)).groupby("bin", observed=True)
    tab = g.agg(n=("label", "size"), observed_rate=("label", "mean"),
                mean_score=("llm_score", "mean")).reset_index()
    tab["bin"] = tab["bin"].astype(str)
    return tab, brier_score_loss(df["label"], df["llm_score"]), df["llm_score"].nunique()


def criteria_analysis(df):
    failed = failed_criteria(df)
    rows = []
    for crit, col in [("human_health", "hh"), ("lmic", "lmic"), ("new_dataset", "nd")]:
        elig = df["label"] == 1
        neg_fail = failed.map(lambda s: crit in s) & ~elig
        rows.append({
            "criterion": crit,
            "eligible_papers": int(elig.sum()),
            "llm_says_not_yes_on_eligible": int((elig & df[col].ne("yes")).sum()),
            "rate_not_yes_on_eligible": (elig & df[col].ne("yes")).sum() / elig.sum(),
            "papers_failing_this_criterion": int(neg_fail.sum()),
            "llm_says_no_or_uncertain_on_failing": int((neg_fail & df[col].ne("yes")).sum()),
            "detection_rate_on_failing": ((neg_fail & df[col].ne("yes")).sum() / neg_fail.sum()
                                          if neg_fail.any() else np.nan)})
    return pd.DataFrame(rows), failed


def error_overlap(df, oof):
    y = df["label"].values
    out = []
    for name, svm_pred, llm_pred in [
        ("default", oof["svm_score"] >= 0, df["llm_eligible"].values),
        *[(f"recall_target_{k(t)}", oof["svm_score"] >= oof[f"svm_thr_r{k(t)}"],
           df["llm_score"].values >= oof[f"llm_thr_r{k(t)}"]) for t in TARGETS]]:
        svm_pred, llm_pred = np.asarray(svm_pred), np.asarray(llm_pred)
        fn_s, fn_l = (y == 1) & ~svm_pred, (y == 1) & ~llm_pred
        fp_s, fp_l = (y == 0) & svm_pred, (y == 0) & llm_pred
        out.append({"operating_point": name,
                    "fn_svm": int(fn_s.sum()), "fn_llm": int(fn_l.sum()),
                    "fn_both": int((fn_s & fn_l).sum()),
                    "fp_svm": int(fp_s.sum()), "fp_llm": int(fp_l.sum()),
                    "fp_both": int((fp_s & fp_l).sum()),
                    # hybrid upper bounds (not a model): OR keeps a paper if either
                    # flags it, AND only if both do
                    "or_fn": int(((y == 1) & ~(svm_pred | llm_pred)).sum()),
                    "or_eliminated": float(1 - (svm_pred | llm_pred).mean()),
                    "and_fn": int(((y == 1) & ~(svm_pred & llm_pred)).sum()),
                    "and_eliminated": float(1 - (svm_pred & llm_pred).mean())})
    return pd.DataFrame(out)


def costs(df):
    ok = df.dropna(subset=["input_tokens"])
    n = len(ok)
    tin, tout = ok["input_tokens"].sum(), ok["output_tokens"].sum()
    cost = (tin * PRICE_IN + tout * PRICE_OUT) / 1e6
    per = cost / n
    logs = [json.load(open(p, encoding="utf-8")) for p in glob.glob(f"{OUT}/run_log_2*.json")]
    req = sum(l["n_requested"] for l in logs)
    wall = sum(l["wall_clock_s"] for l in logs)
    thr_per_s = req / wall if wall else np.nan
    return pd.DataFrame([{
        "model": MODEL, "papers": n,
        "input_tokens_total": int(tin), "output_tokens_total": int(tout),
        "input_tokens_mean": tin / n, "output_tokens_mean": tout / n,
        "output_tokens_p95": ok["output_tokens"].quantile(0.95),
        "cost_total_usd": cost, "cost_per_paper_usd": per,
        "latency_mean_s": ok["latency_s"].mean(), "latency_p95_s": ok["latency_s"].quantile(0.95),
        "throughput_papers_per_s": thr_per_s, "workers": WORKERS,
        "filter_b_cost_usd": per * N_FILTER_B,
        "filter_b_cost_batch_usd": per * N_FILTER_B * BATCH_DISCOUNT,
        "filter_b_hours_at_measured_throughput": N_FILTER_B / thr_per_s / 3600
        if thr_per_s == thr_per_s else np.nan,
        "non_end_turn": int((ok["stop_reason"] != "end_turn").sum()),
        "parse_failures": int((~df["parse_ok"]).sum())}])


def main():
    dev = load_dev()
    df = load_llm(dev)
    missing = df["latency_s"].isna().sum()
    if missing:
        raise SystemExit(f"{missing} dev papers have no cached LLM answer: run "
                         "`python -m src.llm_screening run --yes` first.")
    cv, oof = compare(df)
    summ, pdiff = summarize(cv), paired(cv)
    calib, brier, n_unique = calibration(df)
    crit, failed = criteria_analysis(df)
    overlap = error_overlap(df, oof)
    cost = costs(df)

    cv.to_csv(f"{OUT}/cv_per_seed.csv", index=False)
    summ.to_csv(f"{OUT}/summary.csv")
    pdiff.to_csv(f"{OUT}/paired_llm_minus_svm.csv")
    calib.assign(brier=brier, n_unique_scores=n_unique).to_csv(f"{OUT}/calibration.csv",
                                                                index=False)
    crit.to_csv(f"{OUT}/criteria.csv", index=False)
    overlap.to_csv(f"{OUT}/error_overlap_seed0.csv", index=False)
    cost.to_csv(f"{OUT}/cost.csv", index=False)
    cols = ["pmid", "label", "batch", "title", "llm_eligible", "llm_score", "hh", "lmic", "nd",
            "lmic_countries", "hh_why", "lmic_why", "nd_why"]
    per_paper = df[cols].assign(svm_score_oof_seed0=oof["svm_score"].values,
                                annotator_failed=failed.map(lambda s: ";".join(sorted(s))))
    per_paper.to_csv(f"{OUT}/per_paper.csv", index=False)

    pd.set_option("display.width", 250)
    print(summ["mean"].T.round(3).to_string())
    print(pdiff.round(3).to_string())
    print(calib.round(3).to_string(index=False), f"\nBrier {brier:.3f}, {n_unique} distinct scores")
    print(crit.round(3).to_string(index=False))
    print(overlap.round(3).to_string(index=False))
    print(cost.round(5).T.to_string())


if __name__ == "__main__":
    main()
