"""
End-to-end run of the whole pipeline on the annotated papers, compared with
our labels. No LLM call: the cached screening answers are reused.

Stage 1 (screening)
  LLM eligibility_score >= frozen threshold -> predicted eligible.
  Main threshold 0.05 (recall target 98 %), 0.20 (95 %) for comparison,
  both read from results/llm_screening/frozen_thresholds.json.
  Reported on dev (397), test (100) and all (497). The 3 "extra" papers have
  no cached LLM answer and are left out. Nothing is tuned here: the test
  papers are only described, no choice is made on them.
  For predicted non-eligible papers, a rejection reason is built from the
  LLM answers ("no" -> "Non"; if no "no", "uncertain" -> "Incertain") and
  compared with data/labels_reasons.csv.

Stage 2 (data availability), papers predicted eligible at the main threshold
  Full text: the bulk method (src/fetch_availability_bulk.py: NCBI PMC efetch
  by batches of 20, then Europe PMC for papers without a body), then
  extract_statement (src/fetch_availability.py) and the rules of
  src/availability_rules.py. Funnel, category distribution, agreement with
  data/availability_annotation.csv, and how stage-1 errors propagate.

Downloaded XML files are cached outside the repository (--cache, default: the
system temp folder), so they are never committed by mistake.

Usage (from the repo root): python -m src.end_to_end_500
Writes results/end_to_end_500/*.csv and config.json
"""
import argparse
import gzip
import json
import os
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from scipy.stats import binomtest

from src import fetch_availability_bulk as bulk
from src import llm_screening as L
from src.availability_rules import classify
from src.fetch_availability import extract_statement
from src.llm_screening_eval import load_llm

OUT = "results/end_to_end_500"
MAIN, ALT = "0.98", "0.95"
CRITERIA = {"health": ("Santé humaine", "hh"),
            "lmic": ("Pays LMIC", "lmic"),
            "newdata": ("Nouveau dataset", "nd")}
# categories that say something about access to the data
INFORMATIVE = {"open", "in_paper", "on_request", "restricted", "not_available",
               "not_applicable"}


# ---------------------------------------------------------------- data
def load_papers():
    split = pd.read_csv("data/split_500.csv")[["pmid", "role"]]
    data = pd.read_csv("data/labeled_500.csv")
    # our criterion labels, renamed so they never clash with the LLM answer columns
    reasons = pd.read_csv("data/labels_reasons.csv")[["pmid", *CRITERIA, "reason"]]
    reasons = reasons.rename(columns={c: f"ours_{c}" for c in CRITERIA})
    df = data.merge(split, on="pmid", validate="one_to_one")
    df = df.merge(reasons, on="pmid", how="left", validate="one_to_one")
    extra = df[df["role"] == "extra"]
    df = df[df["role"] != "extra"].reset_index(drop=True)
    parts = []
    for role, raw in (("dev", L.RAW), ("test", f"{L.OUT}/raw_test")):
        part = load_llm(df[df["role"] == role], raw=raw)
        if part["latency_s"].isna().any() or not part["parse_ok"].all():
            raise SystemExit(f"{role}: missing or unreadable cached LLM answers")
        parts.append(part)
    return pd.concat(parts, ignore_index=True), extra


# ---------------------------------------------------------------- stage 1
def stage1_metrics(df, thresholds):
    rows = []
    for subset, d in (("dev", df[df["role"] == "dev"]), ("test", df[df["role"] == "test"]),
                      ("all", df)):
        y = d["label"].values == 1
        for target, thr in thresholds.items():
            kept = d["llm_score"].values >= thr
            tp = int((kept & y).sum())
            ci = binomtest(tp, int(y.sum())).proportion_ci(method="exact")
            rows.append({"subset": subset, "target": float(target), "threshold": thr,
                         "papers": len(d), "eligible": int(y.sum()),
                         "predicted_eligible": int(kept.sum()),
                         "recall": tp / y.sum(), "recall_ci_low": ci.low,
                         "recall_ci_high": ci.high,
                         "precision": tp / kept.sum() if kept.any() else float("nan"),
                         "eligible_missed": int((~kept & y).sum()),
                         "non_eligible_kept": int((kept & ~y).sum()),
                         "eliminated": 1 - kept.mean()})
    return pd.DataFrame(rows)


def llm_reason(row):
    """Rejection reason in our format, from the LLM answers of one paper."""
    no = [name for name, col in CRITERIA.values() if row[col] == "no"]
    if no:
        return " + ".join(f"{n} : Non" for n in no)
    unsure = [name for name, col in CRITERIA.values() if row[col] == "uncertain"]
    if unsure:
        return " + ".join(f"{n} : Incertain" for n in unsure)
    return "Motif non identifié"


def reason_comparison(df, thresholds):
    """Rejected by the LLM AND not eligible: are our failing criteria found?"""
    rows = []
    for target, thr in thresholds.items():
        d = df[(df["llm_score"] < thr) & (df["label"] == 0)]
        named = pd.DataFrame({c: d[f"ours_{c}"] == 0 for c in CRITERIA})
        for answers, flags in (("no", ["no"]), ("no_or_uncertain", ["no", "uncertain"])):
            llm = pd.DataFrame({c: d[col].isin(flags) for c, (_, col) in CRITERIA.items()})
            row = {"target": float(target), "llm_answers_counted": answers,
                   "rejected_non_eligible": len(d),
                   "all_named_criteria_found": (llm | ~named).all(axis=1).mean(),
                   "at_least_one_named_found": (llm & named).any(axis=1).mean(),
                   "exactly_the_named_criteria": (llm == named).all(axis=1).mean(),
                   "no_criterion_given": (~llm.any(axis=1)).mean(),
                   "criteria_given_per_paper": llm.sum(axis=1).mean(),
                   "criteria_named_per_paper": named.sum(axis=1).mean()}
            for c in CRITERIA:
                n = int(named[c].sum())
                row[f"{c}_named"] = n
                row[f"{c}_found"] = (llm[c] & named[c]).sum() / n if n else float("nan")
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- stage 2
def from_cache(pmcid):
    path = f"{bulk.RAW}/{pmcid}.xml.gz"
    if not os.path.exists(path):
        return None
    with gzip.open(path) as f:
        root = ET.fromstring(f.read())
    source, statement = extract_statement(root)
    return {"pmcid": pmcid, "status": "fulltext", "api": "cache",
            "source": source, "statement": statement}


def retrieve(pmcids):
    """Bulk method: NCBI efetch by batches, then Europe PMC for papers without
    a body. An error after retries stays "error" (unknown), never "no full text"."""
    res = {}
    for p in pmcids:
        cached = from_cache(p)
        if cached:
            res[p] = cached
    todo = [p for p in pmcids if p not in res]
    t0 = time.time()
    for attempt in range(2):
        batches = [todo[i:i + bulk.BATCH] for i in range(0, len(todo), bulk.BATCH)]
        with ThreadPoolExecutor(bulk.WORKERS) as ex:
            for out in ex.map(bulk.fetch_batch, batches):
                res.update({d["pmcid"]: d for d in out})
        todo = [p for p in todo if res[p]["status"] == "error"]
        if not todo:
            break
    second = [p for p in pmcids if res[p]["status"] in ("no_body", "not_returned")]
    with ThreadPoolExecutor(bulk.WORKERS) as ex:
        for d in ex.map(bulk.europepmc_one, second):
            if d["status"] != "error":
                res[d["pmcid"]] = d
    print(f"Full texts: {len(pmcids)} PMCIDs in {time.time() - t0:.0f} s "
          f"({len(second)} tried on Europe PMC)", flush=True)
    return res


def stage2(df, kept):
    d = df[kept].copy()
    d["pmcid"] = d["pmcid"].fillna("").astype(str).str.strip()
    pmcids = sorted({bulk.norm(p) for p in d["pmcid"] if p})
    res = retrieve(pmcids)
    status, source, statement = [], [], []
    for p in d["pmcid"]:
        r = res.get(bulk.norm(p)) if p else None
        if r is None:
            status.append("no_pmcid")
        else:
            status.append(r["status"])
        ok = r is not None and r["status"] == "fulltext"
        source.append(r["source"] if ok else ("error" if r is not None and
                                              r["status"] == "error" else "no-fulltext"))
        statement.append(r["statement"] if ok else "")
    d["fulltext_status"], d["source"], d["statement"] = status, source, statement
    d["fulltext_api"] = [res[bulk.norm(p)]["api"] if p and bulk.norm(p) in res else ""
                         for p in d["pmcid"]]
    d["category"] = [("error" if s == "error" else classify(t, s))
                     for s, t in zip(d["source"], d["statement"])]
    return d


def funnel(d):
    groups = (("all predicted eligible", d), ("truly eligible", d[d["label"] == 1]),
              ("not eligible (stage-1 error)", d[d["label"] == 0]))
    rows = []
    for name, g in groups:
        ft = g["fulltext_status"] == "fulltext"
        rows.append({"group": name, "predicted_eligible": len(g),
                     "with_pmcid": int((g["fulltext_status"] != "no_pmcid").sum()),
                     "full_text": int(ft.sum()),
                     "download_error": int((g["fulltext_status"] == "error").sum()),
                     "statement_found": int((ft & (g["source"] != "none")).sum()),
                     "statement_in_section": int((g["source"] == "section").sum()),
                     "informative_category": int(g["category"].isin(INFORMATIVE).sum())})
    return pd.DataFrame(rows)


def categories(d):
    tab = pd.crosstab(d["category"], d["label"].map({1: "truly_eligible",
                                                     0: "not_eligible"}))
    tab["all"] = tab.sum(axis=1)
    tab["share_all"] = tab["all"] / tab["all"].sum()
    return tab.sort_values("all", ascending=False).reset_index()


def agreement(d):
    """Pipeline category vs manual availability label."""
    manual = pd.read_csv("data/availability_annotation.csv")[["pmid", "group", "availability"]]
    m = manual.merge(d[["pmid", "category", "source", "statement"]], on="pmid", how="left")
    m["in_stage2"] = m["category"].notna()
    m["agree"] = m["category"] == m["availability"]
    rows = []
    for group, g in [("all", m), *m.groupby("group")]:
        s = g[g["in_stage2"]]
        rows.append({"manual_group": group, "manual_labels": len(g),
                     "lost_at_stage1": int((~g["in_stage2"]).sum()),
                     "compared": len(s), "agree": int(s["agree"].sum()),
                     "agreement": s["agree"].mean() if len(s) else float("nan")})
    conf = pd.crosstab(m.loc[m["in_stage2"], "availability"],
                       m.loc[m["in_stage2"], "category"], margins=True)
    return pd.DataFrame(rows), conf, m


def old_method_check(d):
    """Same papers through the per-paper method (data/availability_statements.csv)."""
    old = pd.read_csv("data/availability_statements.csv")[["pmid", "fulltext", "source",
                                                            "statement"]]
    old = old.rename(columns={c: f"{c}_old" for c in ("fulltext", "source", "statement")})
    m = d[["pmid", "fulltext_status", "source", "statement"]].rename(
        columns={"source": "source_bulk", "statement": "statement_bulk"}).merge(old, on="pmid")
    m["fulltext_bulk"] = (m["fulltext_status"] == "fulltext").map({True: "yes", False: "no"})
    same_text = m["statement_bulk"].fillna("") == m["statement_old"].fillna("")
    return pd.DataFrame([{
        "papers_in_both": len(m),
        "fulltext_yes_bulk": int((m["fulltext_bulk"] == "yes").sum()),
        "fulltext_yes_old": int((m["fulltext_old"] == "yes").sum()),
        "fulltext_same": int((m["fulltext_bulk"] == m["fulltext_old"]).sum()),
        "same_statement_when_both_have_text": int(
            (same_text & (m["fulltext_bulk"] == "yes") & (m["fulltext_old"] == "yes")).sum()),
        "both_have_text": int(((m["fulltext_bulk"] == "yes") & (m["fulltext_old"] == "yes")).sum()),
    }])


def propagation(df, d, thresholds):
    """Stage-1 errors and what they become at stage 2 (main threshold)."""
    thr = thresholds[MAIN]
    lost = df[(df["llm_score"] < thr) & (df["label"] == 1)]
    manual = pd.read_csv("data/availability_annotation.csv")
    fp = d[d["label"] == 0]
    elig = d[d["label"] == 1]
    rows = [
        ("truly eligible papers", int((df["label"] == 1).sum())),
        ("eligible lost at stage 1", len(lost)),
        ("  of which with a manual availability label", int(lost["pmid"].isin(manual["pmid"]).sum())),
        ("non-eligible papers kept at stage 1", len(fp)),
        ("  of which with a full text", int((fp["fulltext_status"] == "fulltext").sum())),
        ("  of which with a statement found", int(((fp["fulltext_status"] == "fulltext")
                                                   & (fp["source"] != "none")).sum())),
        ("  of which with an informative category", int(fp["category"].isin(INFORMATIVE).sum())),
        ("truly eligible with an informative category (end to end)",
         int(elig["category"].isin(INFORMATIVE).sum())),
        ("share of stage-2 informative labels on non-eligible papers",
         round(fp["category"].isin(INFORMATIVE).sum()
               / max(1, d["category"].isin(INFORMATIVE).sum()), 3)),
    ]
    detail = lost[["pmid", "role", "llm_score", "hh", "lmic", "nd", "hh_why", "lmic_why",
                   "nd_why"]].merge(manual[["pmid", "availability"]], on="pmid", how="left")
    return pd.DataFrame(rows, columns=["item", "value"]), detail


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default=os.path.join(tempfile.gettempdir(),
                                                   "end_to_end_500_fulltext"),
                   help="folder for the downloaded XML (outside the repository)")
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(a.cache, exist_ok=True)
    bulk.RAW = a.cache

    frozen = json.load(open(L.FROZEN, encoding="utf-8"))
    thresholds = {t: float(frozen["thresholds"][t]) for t in (MAIN, ALT)}
    df, extra = load_papers()
    df["kept_098"] = df["llm_score"] >= thresholds[MAIN]
    df["kept_095"] = df["llm_score"] >= thresholds[ALT]
    df["llm_reason"] = [llm_reason(r) if not k else "" for (_, r), k
                        in zip(df.iterrows(), df["kept_098"])]

    s1 = stage1_metrics(df, thresholds)
    rc = reason_comparison(df, thresholds)
    d = stage2(df, df["kept_098"])
    fun = pd.concat([funnel(d).assign(threshold=thresholds[MAIN]),
                     funnel(d[d["kept_095"]]).assign(threshold=thresholds[ALT])])
    cat = categories(d)
    agr, conf, agr_rows = agreement(d)
    old = old_method_check(d)
    prop, lost = propagation(df, d, thresholds)

    cols = ["pmid", "role", "label", "llm_score", "kept_098", "kept_095", "hh", "lmic", "nd",
            "llm_reason", "reason"]
    per = df[cols].rename(columns={"reason": "our_reason"}).merge(
        d[["pmid", "pmcid", "fulltext_status", "fulltext_api", "source", "category",
           "statement"]], on="pmid", how="left")
    per = per.merge(agr_rows[["pmid", "availability"]].rename(
        columns={"availability": "manual_availability"}), on="pmid", how="left")

    s1.to_csv(f"{OUT}/stage1_metrics.csv", index=False)
    rc.to_csv(f"{OUT}/stage1_reasons_vs_ours.csv", index=False)
    fun.to_csv(f"{OUT}/stage2_funnel.csv", index=False)
    cat.to_csv(f"{OUT}/stage2_categories.csv", index=False)
    agr.to_csv(f"{OUT}/stage2_agreement_manual.csv", index=False)
    conf.to_csv(f"{OUT}/stage2_confusion_manual.csv")
    old.to_csv(f"{OUT}/stage2_bulk_vs_old_method.csv", index=False)
    prop.to_csv(f"{OUT}/error_propagation.csv", index=False)
    lost.to_csv(f"{OUT}/eligible_lost_at_stage1.csv", index=False)
    per.to_csv(f"{OUT}/per_paper.csv", index=False)
    with open(f"{OUT}/config.json", "w", encoding="utf-8") as f:
        json.dump({"thresholds": thresholds, "llm_model": frozen["model"],
                   "llm_answers": "cached (results/llm_screening/raw, raw_test); no new call",
                   "papers": len(df), "left_out_no_llm_answer": extra["pmid"].tolist(),
                   "fulltext": "src.fetch_availability_bulk (NCBI efetch batches of "
                               f"{bulk.BATCH}, then Europe PMC)",
                   "run_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, f, indent=2)

    pd.set_option("display.width", 250, "display.max_columns", None)
    for name, t in (("Stage 1", s1), ("Reasons", rc), ("Funnel", fun), ("Categories", cat),
                    ("Agreement", agr), ("Confusion", conf), ("Bulk vs old", old),
                    ("Propagation", prop)):
        print(f"\n== {name}\n{t.round(3).to_string()}")


if __name__ == "__main__":
    main()
