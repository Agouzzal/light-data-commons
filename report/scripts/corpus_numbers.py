"""Full-corpus numbers of the report, computed from data/filter_b/ (local files only).

No network, no API call. Run from the repository root with the project environment:
    .venv/Scripts/python.exe report/scripts/corpus_numbers.py

Inputs
  data/filter_b/export/screening_filter_b.csv, summary.json   screening of the 311,196 PMIDs
  data/filter_b/availability/availability_classified_filter_b.csv   stage 2 of the kept papers
  data/filter_b/ledger.jsonl                                    batch costs
  report/data/wb_income_fy2026.csv   official World Bank income groups (FY2026 column of the
                                     historical file OGHIST, https://ddh-openapi.worldbank.org/
                                     resources/DR0095334/download; FY2027 from CLASS.xlsx,
                                     .../DR0095333/download)
Outputs (results/corpus/)
  funnel.json                    every full-corpus number quoted in the report
  availability_categories.csv    stage-2 category and three-group decision of the kept papers
  rejection_reasons.csv          LLM "no" answers among papers excluded at 0.05
  features_vs_wb_fy2026.csv      country lists of src/features.py vs the official FY2026 list
  income_group_fy2026.csv        ethics metric per FY2026 income group
"""
import json
import os
import re
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.getcwd())
from src.availability_decision import DECISION     # noqa: E402
from src.catalogue.vocab import COUNTRIES   # noqa: E402

FB = "data/filter_b"
OUT = "results/corpus"
os.makedirs(OUT, exist_ok=True)
res = {}

# ------------------------------------------------------------------ screening
scr = pd.read_csv(f"{FB}/export/screening_filter_b.csv", dtype={"pmid": int}, low_memory=False)
summary = json.load(open(f"{FB}/export/summary.json", encoding="utf-8"))
res["records"] = len(scr)
res["unique_pmids"] = int(scr["pmid"].nunique())
res["status"] = scr["status"].value_counts().to_dict()
res["decision_0.05"] = scr["decision"].value_counts().to_dict()
res["decision_0.20"] = scr["decision_alt95"].value_counts().to_dict()
res["kept_0.05_incl_unscreened"] = int((scr["label"] == 1).sum())
res["summary_json"] = {k: summary[k] for k in ("n_pmids", "status", "decision", "decision_alt95",
                                               "spent_usd_batch_price", "input_tokens", "output_tokens")}

# batch costs from the ledger (fetched batches)
led = [json.loads(line) for line in open(f"{FB}/ledger.jsonl", encoding="utf-8") if line.strip()]
ev = Counter(e.get("event") for e in led)
res["ledger_events"] = dict(ev)
fetched = [e for e in led if e.get("event") == "fetched"]
res["ledger_fetched_batches"] = len(fetched)
for k in ("cost_usd", "usd", "spent_usd"):
    if fetched and k in fetched[0]:
        res["ledger_cost_usd"] = round(sum(e.get(k, 0) for e in fetched), 4)

# ------------------------------------------------------------------ stage 2
av = pd.read_csv(f"{FB}/availability/availability_classified_filter_b.csv",
                 dtype={"pmid": int, "pmcid": str}, low_memory=False)
res["stage2_rows"] = len(av)
res["stage2_rows_in_kept"] = int(av["pmid"].isin(scr.loc[scr["label"] == 1, "pmid"]).sum())
cat = av["rule_label"].copy()
nofull = av["fulltext"] == "no"
has_pmcid = av["pmcid"].fillna("").str.startswith("PMC")
cat_split = cat.where(~nofull, other=None)
cat_split[nofull & ~has_pmcid] = "no_fulltext: no PMCID"
cat_split[nofull & has_pmcid] = "no_fulltext: PMCID without body"
res["full_text"] = int((av["fulltext"] == "yes").sum())
res["statement_found"] = int(((av["fulltext"] == "yes") & (av["source"] != "none")).sum())
res["statement_source"] = av.loc[av["fulltext"] == "yes", "source"].value_counts().to_dict()
res["categories"] = cat_split.value_counts().to_dict()
dec = cat.map(DECISION)
res["decision_groups"] = dec.value_counts().to_dict()
res["decision_groups_pct"] = {k: round(100 * v / len(av), 2) for k, v in res["decision_groups"].items()}
res["datacards_on_request_plus_restricted"] = int(cat.isin(["on_request", "restricted"]).sum())
tab = pd.DataFrame({"category": cat_split, "decision": dec}).value_counts().rename("papers").reset_index()
tab["share_pct"] = 100 * tab["papers"] / len(av)
tab.sort_values("papers", ascending=False).to_csv(f"{OUT}/availability_categories.csv", index=False)

# ------------------------------------------------------------------ rejection reasons
exc = scr[scr["decision"] == "exclude"]
no = pd.DataFrame({"health": exc["human_health"].eq("no"),
                   "lmic": exc["lmic"].eq("no"),
                   "dataset": exc["new_dataset"].eq("no")})
name = {(1, 0, 0): "Health only", (0, 1, 0): "LMIC only", (0, 0, 1): "New dataset only",
        (1, 1, 0): "Health + LMIC", (1, 0, 1): "Health + new dataset",
        (0, 1, 1): "LMIC + new dataset", (1, 1, 1): "All three", (0, 0, 0): "No \"no\" answer"}
combo = no.astype(int).apply(tuple, axis=1).map(name)
rr = combo.value_counts().rename("papers").reset_index().rename(columns={"index": "combination"})
rr.columns = ["combination", "papers"]
rr["share_pct"] = 100 * rr["papers"] / len(exc)
rr["kind"] = "exclusive combination"
tot = pd.DataFrame({"combination": ["Total: health no", "Total: LMIC no", "Total: new dataset no"],
                    "papers": [int(no["health"].sum()), int(no["lmic"].sum()), int(no["dataset"].sum())]})
tot["share_pct"] = 100 * tot["papers"] / len(exc)
tot["kind"] = "per criterion (overlapping)"
pd.concat([rr, tot]).to_csv(f"{OUT}/rejection_reasons.csv", index=False)
res["excluded_0.05"] = len(exc)
res["answers_among_excluded"] = {c: exc[c].value_counts().to_dict()
                                 for c in ("human_health", "lmic", "new_dataset")}


# ------------------------------------------------------------------ income groups
sys.path.insert(0, "report/scripts")
from wb_income import LONG, NO_FY26 as no_fy26, group_of, income, norm   # noqa: E402

# features.py lists vs the official FY2026 list
src = open("src/features.py", encoding="utf-8").read()
blocks = {"Low": "", "Lower-middle": "", "Upper-middle": ""}
cur = None
for line in src.split("LMIC_TERMS = [", 1)[1].split("]", 1)[0].splitlines():
    s = line.strip()
    if s.startswith("#"):
        cur = {"# low income": "Low", "# lower-middle income": "Lower-middle",
               "# upper-middle income": "Upper-middle"}.get(s)
    elif cur:
        blocks[cur] += " " + s
blocks["High"] = src.split("HIC_TERMS = [", 1)[1].split("]", 1)[0]
terms = {g: {" ".join(norm(t)) for t in re.findall(r'"([^"]+)"', b)} for g, b in blocks.items()}
rows = []
for country, aliases in COUNTRIES.items():
    names = {" ".join(norm(a)) for a in [country, *aliases]}
    feat = [g for g, ts in terms.items() if names & ts]
    off = group_of(country)
    if country in no_fy26:
        off_txt = f"unclassified (FY2027: {LONG.get(no_fy26[country], 'none')})"
    else:
        off_txt = off or "not in list"
    if feat or off:
        f = "/".join(feat) or "absent"
        if f != off_txt:
            rows.append({"country": country, "features_py": f, "official_fy2026": off_txt})
pd.DataFrame(rows).to_csv(f"{OUT}/features_vs_wb_fy2026.csv", index=False)
res["features_vs_wb_differences"] = len(rows)


ok = scr[scr["status"] == "ok"].copy()
ok["income"] = ok["lmic_countries"].map(income)
ok = ok.merge(av[["pmid", "rule_label"]], on="pmid", how="left")
ok["decision3"] = ok["rule_label"].map(DECISION)
rows = []
for g in ["Low", "Lower-middle", "Upper-middle", "High", "Several groups", "Not stated", "All"]:
    x = ok if g == "All" else ok[ok["income"] == g]
    kept = x[x["decision"] == "keep"]
    rows.append({"income_group": g, "screened": len(x), "kept_0.05": len(kept),
                 "excluded_0.05": int((x["decision"] == "exclude").sum()),
                 "excluded_0.20": int((x["decision_alt95"] == "exclude").sum()),
                 "kept_open_full_text": int((kept["rule_label"].notna() & (kept["rule_label"] != "no_fulltext")).sum()),
                 "kept_unknown": int((kept["decision3"] == "unknown").sum()),
                 "kept_non_public": int((kept["decision3"] == "non_public").sum()),
                 "kept_public": int((kept["decision3"] == "public").sum())})
inc = pd.DataFrame(rows)
inc["excluded_share_0.05"] = inc["excluded_0.05"] / inc["screened"]
inc["excluded_share_0.20"] = inc["excluded_0.20"] / inc["screened"]
inc["open_full_text_share_kept"] = inc["kept_open_full_text"] / inc["kept_0.05"]
inc["unknown_share_kept"] = inc["kept_unknown"] / inc["kept_0.05"]
inc.to_csv(f"{OUT}/income_group_fy2026.csv", index=False)
res["countries_without_fy2026_group_used_fy2027"] = no_fy26
res["papers_with_letter_split_country"] = int(scr["lmic_countries"].fillna("").str.match(r"^.(; .)+$").sum())

with open(f"{OUT}/funnel.json", "w", encoding="utf-8") as f:
    json.dump(res, f, indent=1, ensure_ascii=False, default=int)
print(json.dumps(res, indent=1, ensure_ascii=False, default=int))
print(pd.concat([rr, tot]).to_string())
print(inc.to_string())
print(pd.read_csv(f"{OUT}/features_vs_wb_fy2026.csv").to_string())
