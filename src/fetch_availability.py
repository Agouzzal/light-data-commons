"""
Step 2, first look: fetch the open-access full text of papers from Europe PMC
and extract their "Data availability" statement.

For each paper with a PMCID, it calls the Europe PMC REST API
(https://www.ebi.ac.uk/europepmc/webservices/rest/<PMCID>/fullTextXML).
If Europe PMC fails (it often answers "500" for papers that are not open
access), it tries NCBI PMC E-utilities (efetch db=pmc). It saves the raw XML
in data/raw/fulltext/ (gitignored). An XML without a <body> (metadata only,
publisher does not allow full-text download) counts as no full text.
Then it looks for:
  1. a section or note tagged / titled "Data availability" (or similar),
  2. a "Data Availability" custom-meta field,
  3. a paragraph starting with an inline header ("Data Sharing Statement: ..."),
  4. otherwise, single sentences that look like a statement
     ("available from the corresponding author on reasonable request"...).

Usage (from the repo root):
    python src/fetch_availability.py                 (eligible papers only)
    python src/fetch_availability.py --all           (all labeled papers)

Output: data/availability_statements.csv
    pmid, pmcid, label, fulltext (yes/no), source, statement
"""
import argparse
import csv
import os
import re
import time
import xml.etree.ElementTree as ET

import requests

EUROPEPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/{}/fullTextXML"
NCBI_PMC = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
EMAIL = os.environ.get("NCBI_EMAIL", "")  # NCBI asks for a contact e-mail; set NCBI_EMAIL
RAW_DIR = "data/raw/fulltext"
PAUSE = 0.3  # stay polite with the API

TITLE_RE = re.compile(
    r"data\s+(availability|accessibility|access|sharing)"
    r"|availability\s+of\s+(the\s+)?(data|supporting data|data and materials)"
    r"|(data|code)\s+and\s+(code|data|materials?)\s+availability"
    r"|data\s+deposition",
    re.IGNORECASE)

HEADER_RE = re.compile(
    r"^\s*(data\s+(availability|accessibility|access|sharing)(\s+statement)?"
    r"|availability\s+of\s+(the\s+)?(data|supporting data|data and materials)"
    r"|(data|code)\s+and\s+(code|data|materials?)\s+availability)"
    r"\s*[:.\-–]",
    re.IGNORECASE)

SENTENCE_RE = re.compile(
    r"(data|dataset|datasets)[^.]{0,150}"
    r"(available|deposited|shared|accessible|obtained|provided)[^.]{0,150}"
    r"(request|repository|zenodo|dryad|figshare|github|osf|supplementa|"
    r"corresponding author|accession|restrict|ethic|privacy|confidential)"
    r"[^.]*\.",
    re.IGNORECASE)


def clean(text):
    return " ".join(text.split())


def text_of(el):
    return clean("".join(el.itertext())) if el is not None else ""


def extract_statement(root):
    """Returns (source, statement) from a JATS XML tree, or ("none", "")."""
    # 1. Sections, notes and footnote groups tagged or titled "data availability"
    for el in root.iter():
        if el.tag not in ("sec", "notes", "fn-group", "fn", "ack"):
            continue
        tag_type = (el.get("sec-type") or el.get("notes-type") or el.get("fn-type") or "")
        title = text_of(el.find("title"))
        if "availability" in tag_type.lower() or TITLE_RE.search(title):
            body = text_of(el)
            if title and body.startswith(title):
                body = body[len(title):].strip()
            if body:
                return "section", body

    # 2. custom-meta "Data Availability" (common in PLOS)
    for meta in root.iter("custom-meta"):
        name = text_of(meta.find("meta-name"))
        if TITLE_RE.search(name) or "availability" in name.lower():
            value = text_of(meta.find("meta-value"))
            if value:
                return "custom-meta", value

    # 3. A paragraph that STARTS with a statement header written inline,
    #    e.g. "<p><bold>Data Sharing Statement:</bold> The data are ...</p>"
    paragraphs = list(root.iter("p"))
    for i, p in enumerate(paragraphs):
        text = text_of(p)
        m = HEADER_RE.match(text)
        if m:
            body = text[m.end():].strip()
            if not body and i + 1 < len(paragraphs):   # header alone in its paragraph
                body = text_of(paragraphs[i + 1])
            if body:
                return "inline-header", body

    # 4. Fallback: sentences that look like a statement, anywhere in the body/back
    hits = []
    for part in (root.find(".//body"), root.find(".//back")):
        if part is None:
            continue
        for p in part.iter("p"):
            for m in SENTENCE_RE.finditer(text_of(p)):
                hits.append(clean(m.group(0)))
    if hits:
        return "sentence", " | ".join(dict.fromkeys(hits))[:2000]
    return "none", ""


def _get(url, params=None):
    """One request, one retry on a network error. Returns bytes or None."""
    for attempt in range(2):
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.status_code == 200 and r.content.strip():
                return r.content
            return None              # 404, 500...: not available from this source
        except requests.RequestException:
            time.sleep(2)
    return None


def has_body(xml):
    try:
        return ET.fromstring(xml).find(".//body") is not None
    except ET.ParseError:
        return False


def fetch_xml(pmcid):
    """Full-text XML from cache, Europe PMC, or NCBI PMC. Returns bytes or None."""
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, f"{pmcid}.xml")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()

    xml = _get(EUROPEPMC.format(pmcid))
    if xml is None or not has_body(xml):
        time.sleep(PAUSE)
        xml = _get(NCBI_PMC, {"db": "pmc", "id": pmcid.replace("PMC", ""),
                              "retmode": "xml", "tool": "light-data-commons",
                              "email": EMAIL})
    time.sleep(PAUSE)
    if xml is None or not has_body(xml):
        return None                  # no open full text anywhere
    with open(path, "wb") as f:
        f.write(xml)
    return xml


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/labeled.csv")
    p.add_argument("--out", default="data/availability_statements.csv")
    p.add_argument("--all", action="store_true", help="all papers, not only eligible ones")
    args = p.parse_args()

    with open(args.data, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not args.all:
        rows = [r for r in rows if str(r["label"]).strip() == "1"]

    out, counts = [], {}
    for i, r in enumerate(rows, 1):
        pmcid = (r.get("pmcid") or "").strip()
        xml = fetch_xml(pmcid) if pmcid else None
        if xml is None:
            source, statement, fulltext = "no-fulltext", "", "no"
        else:
            try:
                source, statement = extract_statement(ET.fromstring(xml))
            except ET.ParseError:
                source, statement = "parse-error", ""
            fulltext = "yes"
        counts[source] = counts.get(source, 0) + 1
        out.append({"pmid": r["pmid"], "pmcid": pmcid, "label": r["label"],
                    "fulltext": fulltext, "source": source, "statement": statement})
        print(f"{i}/{len(rows)} {r['pmid']} -> {source}")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pmid", "pmcid", "label", "fulltext",
                                          "source", "statement"])
        w.writeheader()
        w.writerows(out)

    print("\nSummary:", counts)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()