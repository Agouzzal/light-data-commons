"""Evaluate the part-2 pipeline against a manually verified annotation workbook.

The workbook has an "Annotation" sheet (pmid, lien_pmc, passage_manuel,
categorie_manuelle, ...) and a "Script" sheet whose columns B-E are filled here:
  B passage_script                      statement extracted by fetch_availability
  C recuperation_ok                     "oui" if it is the same passage as ours
  D categorie_script_sur_passage_manuel rules applied to OUR passage (step 2 only)
  E categorie_script_finale             rules applied to the script's passage (end to end)
The "Scores" sheet formulas then compute the three scores in Excel.

Run from the repository root:
    python -m src.test_availability --xlsx data/annotation_partie2_verifiee.xlsx

Input : the verified workbook (--xlsx).
Output: a copy of it with the "Script" sheet filled (--out, default
        results/part2_test/annotation_partie2_resultats.xlsx; the tracked
        data/annotation_partie2_resultats.xlsx is never overwritten). Open and save it in Excel or
        LibreOffice to recompute the "Scores" formulas.
"""

import argparse
import os
import re
import xml.etree.ElementTree as ET

import openpyxl

from src.availability_rules import classify
from src.fetch_availability import extract_statement, fetch_xml

MATCH_THRESHOLD = 0.6  # share of our passage's words found in the script's passage


def words(text):
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def same_passage(manual, script):
    """True if the script found the passage we found (or both found nothing)."""
    m, s = words(manual), words(script)
    if not m:
        return not s
    if not s:
        return False
    return len(m & s) / len(m) >= MATCH_THRESHOLD


def run_script(pmcid):
    """Returns (source, statement) for one paper, like fetch_availability does."""
    xml = fetch_xml(pmcid) if pmcid else None
    if xml is None:
        return "no-fulltext", ""
    try:
        return extract_statement(ET.fromstring(xml))
    except ET.ParseError:
        return "parse-error", ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--xlsx", default="data/annotation_partie2_verifiee.xlsx")
    p.add_argument("--out", default="results/part2_test/annotation_partie2_resultats.xlsx")
    args = p.parse_args()

    wb = openpyxl.load_workbook(args.xlsx)
    ann, out = wb["Annotation"], wb["Script"]
    header = [c.value for c in ann[1]]
    col = {name: i for i, name in enumerate(header)}

    n = ok1 = ok2 = ok3 = 0
    for r, row in enumerate(ann.iter_rows(min_row=2, values_only=True), start=2):
        pmid = row[col["pmid"]]
        if not pmid:
            continue
        link = row[col["lien_pmc"]] or ""
        manual = row[col["passage_manuel"]] or ""
        truth = row[col["categorie_manuelle"]] or ""
        m = re.search(r"PMC\d+", link)
        pmcid = m.group(0) if m else ""

        source, statement = run_script(pmcid)
        found = same_passage(manual, statement)
        on_manual = classify(manual, "section" if manual.strip() else "none")
        final = classify(statement, source)

        out.cell(r, 2, statement)
        out.cell(r, 3, "oui" if found else "non")
        out.cell(r, 4, on_manual)
        out.cell(r, 5, final)

        n += 1
        ok1 += found
        ok2 += on_manual == truth
        ok3 += final == truth
        print(f"{n} {pmid} {source:13} manual={truth:14} script={final}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    wb.save(args.out)
    print(f"\nStep 1, same passage found : {ok1}/{n}")
    print(f"Step 2, rules on our passage: {ok2}/{n}")
    print(f"End to end                  : {ok3}/{n}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()