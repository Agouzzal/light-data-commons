"""
Fetches title, abstract, affiliations, MeSH, etc. for a list of PMIDs
(via the official PubMed E-utilities API), then merges them with the labels.

Usage:
    python src/fetch_pubmed.py --labels data/labels.csv --out data/labeled.csv

Input : data/labels.csv  (columns: pmid,label)
Output: data/labeled.csv (pmid, label, title, abstract, affiliations,
          mesh, keywords, pub_types, journal, year, doi, pmcid)
"""
import argparse
import csv
import os
import time
import xml.etree.ElementTree as ET

import requests

EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
BATCH = 200          # number of PMIDs per request
PAUSE = 0.4          # < 3 requests/s without an API key (NCBI rule)


def text_of(el):
    """All the text of an XML element (including <i>, <sup>... tags).
    Line breaks and odd separators are replaced by single spaces."""
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def parse_article(art):
    """Turns a <PubmedArticle> into a dictionary."""
    cit = art.find("MedlineCitation")
    a = cit.find("Article")
    ids = art.find("PubmedData/ArticleIdList")

    # Abstract: may have several parts (Background:, Methods:, ...)
    parts = []
    for ab in a.findall("Abstract/AbstractText"):
        label = ab.get("Label")
        txt = text_of(ab)
        parts.append(f"{label}: {txt}" if label else txt)

    affs = {text_of(x) for x in a.findall(".//AffiliationInfo/Affiliation")}
    mesh = [text_of(x) for x in cit.findall("MeshHeadingList/MeshHeading/DescriptorName")]
    kws = [text_of(x) for x in cit.findall("KeywordList/Keyword")]
    ptypes = [text_of(x) for x in a.findall("PublicationTypeList/PublicationType")]

    year = text_of(a.find("Journal/JournalIssue/PubDate/Year"))
    if not year:  # sometimes only <MedlineDate>2019 Jan-Feb</MedlineDate>
        year = text_of(a.find("Journal/JournalIssue/PubDate/MedlineDate"))[:4]

    def article_id(kind):
        if ids is None:
            return ""
        for x in ids.findall("ArticleId"):
            if x.get("IdType") == kind:
                return text_of(x)
        return ""

    return {
        "pmid": text_of(cit.find("PMID")),
        "title": text_of(a.find("ArticleTitle")),
        "abstract": " ".join(parts),
        "affiliations": " | ".join(sorted(affs)),
        "mesh": " | ".join(mesh),
        "keywords": " | ".join(kws),
        "pub_types": " | ".join(ptypes),
        "journal": text_of(a.find("Journal/Title")),
        "year": year,
        "doi": article_id("doi"),
        "pmcid": article_id("pmc"),
    }


def fetch(pmids, email):
    """Downloads the articles in batches of BATCH."""
    out = {}
    for i in range(0, len(pmids), BATCH):
        chunk = pmids[i:i + BATCH]
        params = {"db": "pubmed", "id": ",".join(chunk), "retmode": "xml",
                  "tool": "light-data-commons", "email": email}
        for attempt in range(3):
            try:
                r = requests.post(EFETCH, data=params, timeout=60)
                r.raise_for_status()
                break
            except requests.RequestException as e:
                print(f"  error ({e}), retrying...")
                time.sleep(3)
        else:
            raise RuntimeError("PubMed is not responding, try again later.")

        root = ET.fromstring(r.content)
        for art in root.findall("PubmedArticle"):
            d = parse_article(art)
            out[d["pmid"]] = d
        print(f"{min(i + BATCH, len(pmids))}/{len(pmids)} articles fetched")
        time.sleep(PAUSE)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", default="data/labels.csv")
    p.add_argument("--out", default="data/labeled.csv")
    p.add_argument("--email", default=os.environ.get("NCBI_EMAIL", ""),
                   help="contact e-mail sent to NCBI (default: $NCBI_EMAIL)")
    args = p.parse_args()

    with open(args.labels, newline="", encoding="utf-8") as f:
        labels = list(csv.DictReader(f))
    pmids = [row["pmid"].strip() for row in labels]

    articles = fetch(pmids, args.email)

    missing = [x for x in pmids if x not in articles]
    if missing:
        print("⚠️ PMIDs not found:", missing)

    cols = ["pmid", "label", "title", "abstract", "affiliations", "mesh",
            "keywords", "pub_types", "journal", "year", "doi", "pmcid"]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in labels:
            d = articles.get(row["pmid"].strip())
            if d:
                w.writerow({**d, "label": row["label"]})
    print(f"✅ {len(pmids) - len(missing)} articles written to {args.out}")


if __name__ == "__main__":
    main()