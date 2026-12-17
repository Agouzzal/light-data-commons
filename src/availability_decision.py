"""Operational availability decision, recoverable candidates and audited estimates.

Local only: reads existing outputs, no network, no API, no annotation change.
Run from the repository root:
    python -m src.availability_decision

Inputs (data/filter_b/):
  availability/availability_classified_filter_b.csv   rule_label of each kept paper
  availability/availability_details_filter_b.csv      repositories, IDs, DOIs, supplements
  availability/supplementary_articles_classified.csv  supplement review priority
  availability/progress.jsonl                         no_body vs fulltext per PMCID
  export/screening_filter_b.csv                       screening decision and metadata
  data/annotation_partie2_verifiee.xlsx               verified stratified sample (read only)
  availability/audit_partage100/predictions.csv       strata sizes and weights of that sample
Outputs (data/filter_b/availability/):
  availability_final_filter_b.csv       one row per kept paper, detailed + operational columns
  recoverable_candidates_filter_b.csv   papers whose data could be obtained, with the route
  availability_summary.json             every count, with its denominator
"""
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

csv.field_size_limit(10**9)
BASE = Path("data/filter_b")
AV = BASE / "availability"

# Detailed category -> operational decision. Nothing is dropped: the detailed
# category stays in its own column.
DECISION = {
    "open": "public",            # statement points to a repository or public link
    "in_paper": "public",        # statement says the data are in the article/supplement
    "on_request": "non_public",
    "restricted": "non_public",
    "not_available": "non_public",
    "not_applicable": "unknown",  # "no dataset generated": contradicts the screening, to review
    "other": "unknown",           # statement found but no rule matched
    "not_mentioned": "unknown",   # full text without statement: absence is not unavailability
    "no_fulltext": "unknown",
}
PUBLIC_TYPE = {"open": "repository_or_link", "in_paper": "in_article_or_supplement"}

# Who controls access in a restricted statement (first match, descriptive only).
GATEKEEPERS = [
    ("ethics_committee", r"ethic\w* (committee|board)|\birb\b|institutional review board|research ethics"),
    ("data_access_committee", r"data access committee|access committee|steering committee|data management committee"),
    ("government", r"minist\w+|government|national (institute|bureau|office|statistics)|department of health|public health (agency|authority)"),
    ("dhs_program", r"\bdhs\b|demographic and health survey|measure dhs"),
    ("third_party_owner", r"third[- ]party|owned by|property of|sponsor|data owner"),
    ("institution", r"universit\w+|hospital|institute|institution"),
    ("agreement_only", r"agreement|licen[cs]e"),
]
GATE_RX = [(k, re.compile(v, re.I)) for k, v in GATEKEEPERS]
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def gatekeeper(text):
    return next((k for k, rx in GATE_RX if rx.search(text)), "unspecified")


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 3), round(c + h, 3)


def load(path, key="pmid"):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r[key]: r for r in csv.DictReader(f)}


def fulltext_status(progress):
    """PMCID -> fulltext / no_body / other (from the bulk retrieval log)."""
    st = {}
    with open(progress, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            st[r["pmcid"]] = r["status"]
    return st


def audit(classified):
    """Per-stratum agreement and weighted corpus estimates on the verified sample."""
    import openpyxl
    wb = openpyxl.load_workbook("data/annotation_partie2_verifiee.xlsx", read_only=True)
    ws = wb["Annotation"]
    rows = list(ws.iter_rows(min_row=2, values_only=True))
    manual = {str(r[0]): (r[3] or "").strip() for r in rows if r[0]}
    strata = load(AV / "audit_partage100" / "predictions.csv")
    assert set(strata) == set(manual), "sample and annotation differ"
    out = {"n": len(manual), "population": 0, "per_stratum": {}, "mismatch_with_corpus_label": 0}
    pops = {}
    for p, s in strata.items():
        pops[s["rule_label"]] = int(s["population"])
        if classified[p]["rule_label"] != s["rule_label"]:
            out["mismatch_with_corpus_label"] += 1
    out["population"] = sum(pops.values())
    est_cat, est_dec = Counter(), Counter()
    var_dec = Counter()
    dec_ok_w = 0.0
    for lab, pop in sorted(pops.items(), key=lambda x: -x[1]):
        items = [p for p, s in strata.items() if s["rule_label"] == lab]
        n = len(items)
        ok = sum(manual[p] == lab for p in items)
        dok = sum(DECISION.get(manual[p], "unknown") == DECISION[lab] for p in items)
        cats = Counter(manual[p] for p in items)
        decs = Counter(DECISION.get(manual[p], "unknown") for p in items)
        for c, k in cats.items():
            est_cat[c] += pop * k / n
        fpc = (pop - n) / pop if pop > 1 else 0
        for dname in ("public", "non_public", "unknown"):
            ph = decs[dname] / n
            est_dec[dname] += pop * ph
            var_dec[dname] += pop * pop * fpc * ph * (1 - ph) / max(n - 1, 1)
        dec_ok_w += pop * dok / n
        out["per_stratum"][lab] = {
            "population": pop, "sampled": n,
            "category_correct": ok, "category_precision": round(ok / n, 3),
            "category_ci95": wilson(ok, n),
            "decision_correct": dok, "decision_precision": round(dok / n, 3),
            "decision_ci95": wilson(dok, n),
            "manual_categories": dict(cats),
        }
    N = out["population"]
    out["weighted_decision_accuracy"] = round(dec_ok_w / N, 3)
    out["estimated_true_categories_fulltext"] = {k: round(v) for k, v in est_cat.most_common()}
    out["estimated_true_decision_fulltext"] = {
        k: {"n": round(est_dec[k]), "share": round(est_dec[k] / N, 3),
            "ci95_share": [round((est_dec[k] - 1.96 * math.sqrt(var_dec[k])) / N, 3),
                           round((est_dec[k] + 1.96 * math.sqrt(var_dec[k])) / N, 3)]}
        for k in ("public", "non_public", "unknown")}
    return out


def main():
    classified = load(AV / "availability_classified_filter_b.csv")
    details = load(AV / "availability_details_filter_b.csv")
    supp = load(AV / "supplementary_articles_classified.csv")
    screen = load(BASE / "export" / "screening_filter_b.csv")
    ftst = fulltext_status(AV / "progress.jsonl")
    assert set(classified) == set(details) == set(supp), "inputs do not cover the same papers"

    final_cols = ["pmid", "pmcid", "doi", "title", "year", "screening_decision", "screening_status",
                  "score", "lmic_countries", "fulltext_status", "has_statement", "statement_source",
                  "availability_category", "access_decision", "public_type",
                  "repositories_das", "repositories_fulltext_only", "dataset_ids", "dataset_ids_where",
                  "data_dois", "data_dois_where", "supplement_priority", "n_supplementary",
                  "recoverable_route", "statement"]
    cand_cols = ["pmid", "pmcid", "doi", "title", "year", "lmic_countries", "recoverable_route",
                 "availability_category", "gatekeeper", "contact_emails", "repositories_das",
                 "dataset_ids", "data_dois", "supplement_priority", "statement"]
    c = {k: Counter() for k in ("fulltext", "category", "decision", "public_type", "route",
                                "screening", "unknown_reason", "decision_x_screening")}
    gate = Counter()
    emails = 0
    with open(AV / "availability_final_filter_b.csv", "w", newline="", encoding="utf-8") as f1, \
         open(AV / "recoverable_candidates_filter_b.csv", "w", newline="", encoding="utf-8") as f2:
        w1 = csv.DictWriter(f1, final_cols)
        w2 = csv.DictWriter(f2, cand_cols)
        w1.writeheader()
        w2.writeheader()
        for pmid, r in classified.items():
            d, s, sc = details[pmid], supp[pmid], screen[pmid]
            cat = r["rule_label"]
            if not r["pmcid"]:
                fts = "no_pmcid"
            elif r["fulltext"] == "yes":
                fts = "fulltext"
            else:
                fts = ftst.get(r["pmcid"], "unknown")  # no_body expected
            dec = DECISION[cat]
            repos_das = d["repositories"] if d["repositories_where"] == "das" else ""
            repos_ft = d["repositories"] if d["repositories_where"] == "fulltext" else ""
            has_signal = bool(d["dataset_ids"] or d["data_dois"] or repos_ft)
            # Route to the data. A repository seen outside the statement is a lead to
            # check by hand, never a proof that the produced data are public.
            if cat == "on_request":
                route = "request_to_authors"
            elif cat == "restricted":
                route = "formal_application"
            elif cat == "open":
                route = "public_repository_to_verify"
            elif cat == "in_paper" and s["review_priority"] == "high":
                route = "supplement_data_files"
            elif cat == "other":
                route = "statement_to_review"
            elif cat == "not_mentioned" and (has_signal or s["review_priority"] == "high"):
                route = "fulltext_lead_to_verify"
            else:
                route = ""
            c["fulltext"][fts] += 1
            c["category"][cat] += 1
            c["decision"][dec] += 1
            c["screening"][sc["decision"]] += 1
            c["decision_x_screening"][f"{dec}|{sc['decision']}"] += 1
            if dec == "public":
                c["public_type"][PUBLIC_TYPE[cat]] += 1
            if dec == "unknown":
                c["unknown_reason"][cat if cat != "no_fulltext" else fts] += 1
            if route:
                c["route"][route] += 1
            row = {
                "pmid": pmid, "pmcid": r["pmcid"], "doi": sc["doi"], "title": sc["title"],
                "year": sc["year"], "screening_decision": sc["decision"],
                "screening_status": sc["status"], "score": sc["score"],
                "lmic_countries": sc["lmic_countries"], "fulltext_status": fts,
                "has_statement": "yes" if r["statement"].strip() else "no",
                "statement_source": r["source"], "availability_category": cat,
                "access_decision": dec, "public_type": PUBLIC_TYPE.get(cat, ""),
                "repositories_das": repos_das, "repositories_fulltext_only": repos_ft,
                "dataset_ids": d["dataset_ids"], "dataset_ids_where": d["dataset_ids_where"],
                "data_dois": d["data_dois"], "data_dois_where": d["data_dois_where"],
                "supplement_priority": s["review_priority"], "n_supplementary": s["n_supplementary"],
                "recoverable_route": route, "statement": r["statement"],
            }
            w1.writerow(row)
            if route:
                g = gatekeeper(r["statement"]) if cat == "restricted" else ""
                gate[g] += bool(g)
                mails = " | ".join(dict.fromkeys(EMAIL.findall(r["statement"])))
                emails += bool(mails) and cat == "on_request"
                w2.writerow({k: row.get(k, "") for k in cand_cols} | {
                    "gatekeeper": g, "contact_emails": mails})

    summary = {
        "denominator_kept_papers": len(classified),
        "screening_decision_of_kept": dict(c["screening"]),
        "fulltext_status": dict(c["fulltext"]),
        "availability_category": dict(c["category"].most_common()),
        "access_decision": dict(c["decision"].most_common()),
        "public_type": dict(c["public_type"]),
        "unknown_reason": dict(c["unknown_reason"].most_common()),
        "recoverable_route": dict(c["route"].most_common()),
        "restricted_gatekeeper": dict(gate.most_common()),
        "on_request_with_email_in_statement": emails,
        "decision_x_screening": dict(c["decision_x_screening"]),
        "audit_verified_sample": audit(classified),
    }
    (AV / "availability_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
