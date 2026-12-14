"""
Step 2: rule-based classification of a "Data availability" statement.

Categories (aligned with the Global Data Commons sharing pathways):
  open            data in a public repository or at a public link (Figshare, Zenodo,
                  GitHub, GenBank/SRA accession, Kaggle, institutional repository...)  -> V. Open data
  in_paper        data said to be inside the article / supplementary files           -> III. Aggregate data (often)
  on_request      available from the authors on (reasonable) request                  -> IV. Trusted community
  restricted      access needs approval by a third party / ethics committee /
                  institution, or a data use agreement                                -> IV. Trusted community (stricter)
  not_available   explicitly cannot be shared, no access route
  not_applicable  "No datasets were generated", "Not applicable"
Automatic (no statement):
  not_mentioned   open full text but no statement found
  no_fulltext     no open full text

The rules are checked in this order; the first match wins.

Usage:
  python src/availability_rules.py            (adds a column to data/availability_statements.csv)
"""
import argparse
import csv
import re

RULES = [
    ("not_applicable", r"no (data ?sets?|data) (were|was) (generated|analy[sz]ed)|^\s*not applicable"),
    ("restricted", r"ethic\w* committee|data (use|sharing|transfer)( and sharing)? agreement|third[- ]party|"
                   r"permission of|subject to (approval|the approval|restrictions)|restrictions apply|"
                   r"application process|research proposal|approval (by|of|from)|"
                   r"under license|confidential data|criteria for access|protocol submission"),
    ("open", r"figshare|zenodo|dryad|github|osf\.io|mendeley data|kaggle|genbank|gisaid|ddbj|"
             r"\bsra\b|sequence read archive|accession (number|code)|bioproject|"
             r"public(ly)?,? (open[- ]access )?(repository|repositories)|openly available|"
             r"online repositor|https?://(?!.*clinicaltrials)|pan\.baidu|to any researcher"),
    ("in_paper", r"within (the|this) (paper|manuscript|article)|supporting information|"
                 r"supplementa|supp\.|additional file|included (in|within) (the|this) (published )?"
                 r"(article|manuscript|paper)|contained within the manuscript|"
                 r"submitted alongside|available within the article"),
    ("on_request", r"request|corresponding author|without undue reservation|"
                   r"e-?mail|can be obtained from|available from the author"),
    ("not_available", r"cannot be shared|not (be )?(publicly )?available|not including publish"),
]
COMPILED = [(name, re.compile(p, re.IGNORECASE)) for name, p in RULES]


def classify(statement, source):
    """Returns the availability category for one paper."""
    if source == "no-fulltext":
        return "no_fulltext"
    if source == "none" or not statement.strip():
        return "not_mentioned"
    for name, rx in COMPILED:
        if rx.search(statement):
            return name
    return "other"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/availability_statements.csv")
    p.add_argument("--out", default="data/availability_statements.csv")
    args = p.parse_args()
    with open(args.data, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    counts = {}
    for r in rows:
        r["rule_label"] = classify(r.get("statement", ""), r.get("source", ""))
        counts[r["rule_label"]] = counts.get(r["rule_label"], 0) + 1
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("Counts:", counts)


if __name__ == "__main__":
    main()