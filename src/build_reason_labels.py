"""
Turns the annotation sheet into structured labels, one column per criterion,
so that we can train models that explain WHY a paper is rejected.

Input : a CSV export of the Google Sheet, 4 columns (no header needed):
        pmid, pubmed link, label (Adapté / Non adapté / mitigé), reason (free text)
        The reason is written as "Santé humaine : Non (...)", "Pays LMIC : Non (...)",
        "Nouveau dataset : Non (...)", several joined with "+", "Incertain" also possible.
Outputs:
  data/labels.csv          pmid, label (1 / 0), papers marked "mitigé" left out
                           -> input of fetch_pubmed.py (builds data/labeled.csv)
  data/labels_reasons.csv with
        pmid, label (1 eligible / 0 not / blank if mitigé),
        health, lmic, newdata   -> 1 criterion met, 0 not met, blank = not stated
        uncertain               -> 1 if the reason says "Incertain"
        needs_review            -> 1 if the reason could not be parsed automatically
        reason                  -> the original text

Rule: an eligible paper meets all 3 criteria. A rejected paper fails the criteria
named in its reason; the others are left blank (the annotator stopped at the first
failure, so we do not know them).

Usage: python src/build_reason_labels.py --sheet data/sheet_export.csv
"""
import argparse
import csv
import re

CRITERIA = {
    "health": r"Santé humaine",
    "lmic": r"Pays LMIC",
    "newdata": r"Nouveau dataset",
}
# Free-text reasons that the regex cannot read, decided by hand
MANUAL = {
    "35066315": {"newdata": 0},   # public York cardiac MRI dataset (33 subjects)
    "42472830": {"newdata": 0},   # nested in a larger hospital study, no new collection
    "42129818": {"newdata": 0},   # main data TCGA, small local validation (rule: main dataset)
    "38896142": {"newdata": 0},   # main data TCGA, small local validation (rule: main dataset)
}
LABELS = {"adapté": "1", "non adapté": "0", "mitigé": ""}


def parse(pmid, label, reason):
    row = {"pmid": pmid, "label": LABELS.get(label.strip().lower(), ""),
           "health": "", "lmic": "", "newdata": "",
           "uncertain": "0", "needs_review": "0", "reason": reason}
    if row["label"] == "1":
        row.update(health="1", lmic="1", newdata="1")
        return row
    if row["label"] == "":                     # "mitigé": undecided, keep criteria blank
        row["uncertain"] = "1"
        return row
    found = False
    for key, name in CRITERIA.items():
        m = re.search(name + r"\s*:\s*(Non|Incertain|Oui)", reason, re.IGNORECASE)
        if m:
            found = True
            value = m.group(1).lower()
            row[key] = "1" if value == "oui" else "0"   # "Incertain" counts as not met
            if value == "incertain":
                row["uncertain"] = "1"
    if pmid in MANUAL:
        for key, v in MANUAL[pmid].items():
            row[key] = str(v)
        found = True
    if row["label"] == "0" and not found:
        row["needs_review"] = "1"
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sheet", default="data/sheet_export.csv")
    p.add_argument("--out", default="data/labels_reasons.csv")
    p.add_argument("--labels-out", default="data/labels.csv")
    args = p.parse_args()

    rows = []
    with open(args.sheet, newline="", encoding="utf-8") as f:
        for r in csv.reader(f):
            if not r or not r[0].strip().isdigit():
                continue                       # skip header / empty lines
            r = r + [""] * (4 - len(r))
            rows.append(parse(r[0].strip(), r[2], r[3].strip()))

    cols = ["pmid", "label", "health", "lmic", "newdata", "uncertain", "needs_review", "reason"]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} papers written to {args.out}")

    kept = [r for r in rows if r["label"] in ("0", "1")]
    with open(args.labels_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pmid", "label"])
        w.writerows([r["pmid"], r["label"]] for r in kept)
    print(f"{len(kept)} labels written to {args.labels_out}")


if __name__ == "__main__":
    main()