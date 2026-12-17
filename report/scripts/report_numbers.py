"""Numbers for the report that are not already stored in results/.

Everything is computed locally from files in this repository; nothing is
trained and no API is called. Outputs go to report/data/.

Run from the repository root with the project environment (needs openpyxl):
    .venv/Scripts/python.exe report/scripts/report_numbers.py

Outputs
  report/data/eda_500.json                  label counts, abstract length, years, countries
  report/data/stage2_test100.json           retrieval / step 2 / end-to-end / 3-group scores
  report/data/stage2_confusion_test100.csv  manual category x end-to-end category (100 papers)
  report/data/rules_blind70.json            rules applied to the 70 held-out statements
  report/data/ethics_income_group.csv       metric of the ethics section (497 papers)
"""
import json
import os
import re
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.getcwd())
from src.availability_decision import DECISION          # noqa: E402
from src.availability_rules import classify             # noqa: E402
from src.catalogue.vocab import countries_from          # noqa: E402

OUT = "report/data"
os.makedirs(OUT, exist_ok=True)


def dump(name, obj):
    with open(f"{OUT}/{name}", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    print(name, json.dumps(obj, ensure_ascii=False)[:400])


# ----------------------------------------------------------------- data section
lab = pd.read_csv("data/labeled_500.csv")
split = pd.read_csv("data/split_500.csv")[["pmid", "role"]]
m = lab.merge(split, on="pmid")
words = m["abstract"].fillna("").str.split().str.len()

# Country of data collection as answered by the LLM (dev + test, 497 papers),
# decoded with the catalogue's normaliser. Used for description only.
llm = pd.concat([
    pd.read_csv("results/llm_screening/per_paper.csv")[["pmid", "label", "lmic_countries"]],
    pd.read_csv("results/llm_screening/final_test/per_paper.csv")[["pmid", "label", "lmic_countries"]],
])
cc = Counter()
for raw in llm.loc[llm["label"] == 1, "lmic_countries"].fillna(""):
    for c in countries_from(raw)[0]:
        cc[c] += 1

dump("eda_500.json", {
    "papers": len(m),
    "by_role_label": {f"{r}_{l}": int(n) for (r, l), n in m.groupby(["role", "label"]).size().items()},
    "abstract_words_median": float(words.median()),
    "abstract_words_q1": float(words.quantile(.25)),
    "abstract_words_q3": float(words.quantile(.75)),
    "abstract_words_median_by_label": {int(k): float(v) for k, v in
                                       m.assign(w=words).groupby("label")["w"].median().items()},
    "year_min": int(m["year"].min()), "year_max": int(m["year"].max()),
    "year_median": float(m["year"].median()),
    "share_2021_or_later": float((m["year"] >= 2021).mean()),
    "with_pmcid": int(m["pmcid"].notna().sum()),
    "eligible_papers_with_llm_country": int((llm["label"] == 1).sum()),
    "top_countries_eligible": cc.most_common(8),
})

reasons = pd.read_csv("data/labels_reasons.csv")
ne = reasons[reasons["label"] == 0]
dump("criteria_500.json", {
    "non_eligible": len(ne),
    "fail_health": int((ne["health"] == 0).sum()),
    "fail_lmic": int((ne["lmic"] == 0).sum()),
    "fail_newdata": int((ne["newdata"] == 0).sum()),
    "criteria_failing_per_paper": {int(k): int(v) for k, v in
                                   ne[["health", "lmic", "newdata"]].eq(0).sum(axis=1)
                                   .value_counts().items()},
    "uncertain": int(reasons["uncertain"].sum()),
})

# ----------------------------------------------------------------- stage 2, 100 papers
xl = "data/annotation_partie2_resultats.xlsx"
ann = pd.read_excel(xl, "Annotation")
scr = pd.read_excel(xl, "Script")
truth = ann["categorie_manuelle"].fillna("").str.strip()
final = scr["categorie_script_finale"]
step2 = scr["categorie_script_sur_passage_manuel"]
grp = lambda s: s.map(lambda c: DECISION.get(c, "unknown"))
wrong = final != truth
res = {
    "papers": len(ann),
    "retrieval_same_passage": int((scr["recuperation_ok"] == "oui").sum()),
    "step2_rules_on_manual_passage": int((step2 == truth).sum()),
    "end_to_end_category": int((final == truth).sum()),
    "end_to_end_3_groups": int((grp(final) == grp(truth)).sum()),
    "end_to_end_errors_predicted_other": int((wrong & (final == "other")).sum()),
    "end_to_end_errors_other_category": int((wrong & (final != "other")).sum()),
    "manual_categories": truth.value_counts().to_dict(),
    "annotation_status": ann["verification"].fillna("").str.extract(r"^([^:(]+)")[0]
                         .str.strip().value_counts().to_dict(),
}
ncbi = pd.read_excel("data/annotation_partie2_resultats_ncbi.xlsx", "Script")
res["retrieval_same_passage_ncbi_file"] = int((ncbi["recuperation_ok"] == "oui").sum())
dump("stage2_test100.json", res)
pd.crosstab(truth, final).to_csv(f"{OUT}/stage2_confusion_test100.csv")

# ----------------------------------------------------------------- rules on 110 statements
av = pd.read_csv("data/availability_annotation.csv")
av["pred"] = [classify(s if isinstance(s, str) else "", src)
              for s, src in zip(av["statement"], av["source"])]
dump("rules_blind70.json", {g: {"n": len(x), "correct": int((x["pred"] == x["availability"]).sum())}
                            for g, x in av.groupby("group")})

# ----------------------------------------------------------------- ethics metric
# Income group: official World Bank FY2026 list (report/scripts/wb_income.py).
sys.path.insert(0, "report/scripts")
from wb_income import income                            # noqa: E402

e2e = pd.read_csv("results/end_to_end_500/per_paper.csv")
e2e = e2e.merge(llm[["pmid", "lmic_countries"]], on="pmid", how="left")
e2e["income"] = e2e["lmic_countries"].map(income)
elig = e2e[e2e["label"] == 1].copy()
# stage-2 decision of every truly eligible paper, whatever the stage-1 decision
elig["decision"] = elig["category"].map(lambda c: DECISION.get(c, "unknown") if isinstance(c, str) else None)
rows = []
order = ["Low", "Lower-middle", "Upper-middle", "High", "Several groups", "Not stated"]
for g in order + ["All"]:
    x = elig if g == "All" else elig[elig["income"] == g]
    if not len(x):
        continue
    kept = x[x["kept_098"] == True]                       # noqa: E712
    rows.append({
        "income_group": g, "eligible_papers": len(x),
        "missed_at_0.05": int((x["kept_098"] == False).sum()),   # noqa: E712
        "missed_at_0.20": int((x["kept_095"] == False).sum()),   # noqa: E712
        "kept_at_0.05": len(kept),
        "open_full_text": int((kept["fulltext_status"] == "fulltext").sum()),
        "unknown_availability": int((kept["decision"] == "unknown").sum()),
        "public": int((kept["decision"] == "public").sum()),
        "non_public": int((kept["decision"] == "non_public").sum()),
    })
eth = pd.DataFrame(rows)
eth["open_full_text_share"] = eth["open_full_text"] / eth["kept_at_0.05"]
eth["unknown_share"] = eth["unknown_availability"] / eth["kept_at_0.05"]
eth.to_csv(f"{OUT}/ethics_income_group.csv", index=False)
print(eth.to_string())
