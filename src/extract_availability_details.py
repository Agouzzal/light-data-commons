"""
Second pass on the full texts downloaded by src/fetch_availability_bulk.py
(data/raw/fulltext_bulk/*.xml.gz): no network access, the
extract_statement() of src/fetch_availability.py is reused unchanged.

For every paper, each element is searched FIRST in the data availability
statement (DAS) and, only if nothing is found there (or there is no DAS),
in the whole text (front + body + back, links, footnotes, references):

  * statement        : DAS from extract_statement(); if none, a broader
                       search for statement-like sentences in the whole text
  * repositories     : repository / data portal links (GitHub, Zenodo, Dryad,
                       figshare, OSF, Dataverse, GEO, DHS, MICS, ...)
  * dataset ids      : accession numbers (GEO, SRA/BioProject, dbGaP, EGA,
                       ArrayExpress, ...) and data DOIs (Zenodo, Dryad, ...)
  * data citations   : references typed as data/dataset in the XML
  * supplementary    : supplementary files listed in the XML (label, caption,
                       file name) -- their CONTENT is not downloaded
Each column has a *_where companion: "das", "fulltext" or "" (not found).

  python -m src.extract_availability_details [--limit N] [--workers 8]
Output: data/filter_b/availability/availability_details_filter_b.csv
"""
import argparse
import csv
import gzip
import os
import re
import xml.etree.ElementTree as ET
from multiprocessing import Pool

from src.fetch_availability import TITLE_RE, extract_statement

RAW = "data/raw/fulltext_bulk"
STATEMENTS = "data/filter_b/availability/availability_statements_filter_b.csv"
OUT = "data/filter_b/availability/availability_details_filter_b.csv"
XLINK = "{http://www.w3.org/1999/xlink}href"

# repository / data portal -> URL or DOI pattern
REPOS = {
    "GitHub": r"github\.com/[\w.-]+",
    "GitLab": r"gitlab\.com/[\w.-]+",
    "Zenodo": r"zenodo\.org/|10\.5281/zenodo",
    "Dryad": r"datadryad\.org|10\.5061/dryad",
    "figshare": r"figshare\.com|10\.6084/m9\.figshare",
    "OSF": r"osf\.io/|10\.17605/osf",
    "Dataverse": r"dataverse\.[\w.]+|10\.7910/dvn",
    "Mendeley Data": r"data\.mendeley\.com|10\.17632/",
    "ICPSR": r"icpsr\.umich\.edu|10\.3886/icpsr",
    "UK Data Service": r"ukdataservice\.ac\.uk|10\.5255/ukda",
    "PhysioNet": r"physionet\.org|10\.13026/",
    "Kaggle": r"kaggle\.com/(datasets|c)/",
    "Synapse": r"synapse\.org",
    "Vivli": r"vivli\.org",
    "GEO": r"ncbi\.nlm\.nih\.gov/geo",
    "SRA / BioProject": r"ncbi\.nlm\.nih\.gov/(sra|bioproject)",
    "dbGaP": r"ncbi\.nlm\.nih\.gov/gap|dbgap",
    "GenBank": r"ncbi\.nlm\.nih\.gov/(nuccore|genbank)",
    "ENA": r"ebi\.ac\.uk/ena",
    "EGA": r"ega-archive\.org|ebi\.ac\.uk/ega",
    "ArrayExpress": r"ebi\.ac\.uk/(arrayexpress|biostudies)",
    "PRIDE": r"ebi\.ac\.uk/pride",
    "MetaboLights": r"ebi\.ac\.uk/metabolights",
    "GISAID": r"gisaid\.org",
    "DHS Program": r"dhsprogram\.com",
    "UNICEF MICS": r"mics\.unicef\.org",
    "World Bank Microdata": r"microdata\.worldbank\.org",
    "IPUMS": r"ipums\.org",
    "GHDx (IHME)": r"ghdx\.healthdata\.org",
    "WHO data": r"who\.int/data|apps\.who\.int/gho",
    "INDEPTH iSHARE": r"indepth-ishare\.org",
    "data.gov portals": r"data\.gov(\.\w+)?/",
    "Open Science / other DOI data": r"10\.15468/|10\.1594/pangaea",
}
REPO_RE = {k: re.compile(v, re.I) for k, v in REPOS.items()}

# accession numbers (word boundaries; conservative patterns to limit false hits)
ACCESSIONS = {
    "GEO": r"\bGS[EM]\d{3,8}\b",
    "SRA": r"\b[SED]R[APRSX]\d{6,9}\b",
    "BioProject": r"\bPRJ(?:NA|EB|DB)\d{3,9}\b",
    "BioSample": r"\bSAM(?:N|EA|D)\d{6,10}\b",
    "dbGaP": r"\bphs\d{6}(?:\.v\d+)?(?:\.p\d+)?\b",
    "EGA": r"\bEGA[SD]\d{11}\b",
    "ArrayExpress": r"\bE-[A-Z]{4}-\d{1,6}\b",
    "PRIDE": r"\bPXD\d{6}\b",
    "MetaboLights": r"\bMTBLS\d{1,6}\b",
    "GISAID": r"\bEPI_ISL_\d{4,9}\b",
}
ACC_RE = {k: re.compile(v) for k, v in ACCESSIONS.items()}
DATA_DOI_RE = re.compile(
    r"\b10\.(?:5281/zenodo|5061/dryad|6084/m9\.figshare|7910/dvn|17632/|3886/icpsr|"
    r"17605/osf|5255/ukda|13026/|15468/|1594/pangaea)[^\s\"<>;,)]*", re.I)

# broader statement-like sentences, for papers without a DAS: "data ... are
# (publicly) available / deposited / shared", "upon request", "cannot be shared"
WIDE_RE = re.compile(
    r"(?:[^.\n]|\.(?=\S))*\b(?:data|datasets?|database|materials?)\b(?:[^.\n]|\.(?=\S)){0,150}?\b(?:"
    r"(?:are|is|were|was|will be|can be|may be|be made|been made|been)\s+(?:made\s+)?"
    r"(?:publicly\s+|freely\s+|openly\s+)?(?:available|accessible|obtainable|deposited|shared)"
    r"|(?:up)?on (?:reasonable |justified )?request"
    r"|cannot be (?:made )?(?:publicly )?(?:shared|available))\b(?:[^.\n]|\.(?=\S))*\.",
    re.I)

# a sentence must also carry a sharing cue (not just "data were available for 1140")
SHARE_CUE = re.compile(
    r"request|corresponding author|from the authors?\b|repository|deposited|publicly|freely|"
    r"openly|accession|https?://|www\.|supplementa|additional file|"
    r"cannot be (?:made )?(?:publicly )?(?:shared|available)|restrictions? apply", re.I)

# parts of the article that are never a data statement: references,
# affiliations, authors, journal metadata, licence text, funding
SKIP = {"ref-list", "aff", "contrib-group", "journal-meta", "permissions", "funding-group",
        "history", "pub-date", "kwd-group", "title-group"}
BLOCK = {"p", "title", "sec", "fn", "list-item", "td", "th", "caption", "label", "notes",
         "ack", "boxed-text", "disp-quote", "abstract", "supplementary-material"}


def scoped(el, parts=None, nodes=None):
    """Text and elements of el, without the SKIP subtrees."""
    if parts is None:
        parts, nodes = [], []
    nodes.append(el)
    if el.text:
        parts.append(el.text)
    for c in el:
        if c.tag not in SKIP:
            scoped(c, parts, nodes)
        if c.tag in BLOCK:
            parts.append("\n")              # paragraph boundary = sentence boundary
        if c.tail:
            parts.append(c.tail)
    return parts, nodes


def text(el):
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def find_das_element(root):
    """Same rule as extract_statement step 1 (section / notes titled data availability)."""
    for el in root.iter():
        if el.tag not in ("sec", "notes", "fn-group", "fn", "ack"):
            continue
        tag_type = (el.get("sec-type") or el.get("notes-type") or el.get("fn-type") or "")
        if "availability" in tag_type.lower() or TITLE_RE.search(text(el.find("title"))):
            return el
    return None


def links_of_node(e):
    if e.tag in ("ext-link", "uri", "self-uri") and e.get(XLINK):
        return [e.get(XLINK)]
    if e.tag == "pub-id" and (e.get("pub-id-type") or "").lower() == "doi" and e.text:
        return ["doi:" + e.text.strip()]
    return []


def links_of(el):
    return [l for e in el.iter() for l in links_of_node(e)]


def scan(txt, links):
    """-> repos (set of names), repo_links, accessions (set 'TYPE:ID'), data DOIs."""
    blob = txt + " " + " ".join(links)
    repos, repo_links = set(), set()
    for name, rx in REPO_RE.items():
        if rx.search(blob):
            repos.add(name)
            repo_links |= {l for l in links if rx.search(l)}
            repo_links |= {m.group(0) for m in re.finditer(r"https?://\S*?(?=[\s)\],;]|$)", txt)
                           if rx.search(m.group(0))}
    accs = {f"{k}:{m}" for k, rx in ACC_RE.items() for m in rx.findall(txt)}
    dois = {m.group(0).rstrip(".") for m in DATA_DOI_RE.finditer(blob)}
    return repos, repo_links, accs, dois


def data_citations(root):
    out = []
    for c in root.iter():
        if c.tag in ("element-citation", "mixed-citation") and \
                (c.get("publication-type") or "").lower() in ("data", "dataset", "database"):
            out.append(text(c)[:300])
    return out


def supplements(root):
    out = []
    for s in root.iter("supplementary-material"):
        href = s.get(XLINK) or next((m.get(XLINK) for m in s.iter("media") if m.get(XLINK)), "")
        label = text(s.find("label"))
        cap = text(s.find("caption"))
        out.append(" ".join(x for x in (label, href, f"({cap[:150]})" if cap else "") if x))
    return out


def process(path):
    pmcid = os.path.basename(path)[:-7]
    try:
        root = ET.fromstring(gzip.open(path).read())
    except (ET.ParseError, OSError, EOFError) as e:
        return {"pmcid": pmcid, "error": type(e).__name__}
    source, statement = extract_statement(root)
    das_el = find_das_element(root)
    das_text = text(das_el) if das_el is not None else statement
    das_links = links_of(das_el) if das_el is not None else []
    parts, nodes = scoped(root)
    full_text = "\n".join(" ".join(x.split()) for x in "".join(parts).split("\n") if x.strip())
    full_links = [l for n in nodes if n.tag in ("ext-link", "uri", "self-uri", "pub-id")
                  for l in links_of_node(n)]

    row = {"pmcid": pmcid, "source": source, "statement": statement, "error": ""}

    # statement: DAS first, else broader sentence search in the whole text
    if source != "none":
        row["statement_where"] = "das"
        row["statement_fulltext"] = ""
    else:
        hits = [m.group(0).strip() for m in WIDE_RE.finditer(full_text)
                if len(m.group(0)) < 600 and SHARE_CUE.search(m.group(0))]
        hits = list(dict.fromkeys(hits))
        row["statement_where"] = "fulltext" if hits else ""
        row["statement_fulltext"] = " | ".join(hits)[:3000]

    # repositories / accessions / data DOIs: DAS first, else the whole text
    d_repos, d_links, d_accs, d_dois = scan(das_text, das_links) if das_text else (set(),) * 4
    f_repos, f_links, f_accs, f_dois = scan(full_text, full_links)
    for key, d, f in (("repositories", d_repos, f_repos), ("repo_links", d_links, f_links),
                      ("dataset_ids", d_accs, f_accs), ("data_dois", d_dois, f_dois)):
        if d:
            row[key], row[key + "_where"] = " | ".join(sorted(d)), "das"
        elif f:
            row[key], row[key + "_where"] = " | ".join(sorted(f))[:3000], "fulltext"
        else:
            row[key], row[key + "_where"] = "", ""

    cites = data_citations(root)
    row["data_citations"] = " | ".join(cites)[:3000]
    row["n_data_citations"] = len(cites)
    sup = supplements(root)
    row["n_supplementary"] = len(sup)
    row["supplementary_files"] = " | ".join(sup)[:3000]
    row["das_mentions_supplementary"] = bool(re.search(r"supplement|additional file|appendix",
                                                        das_text or "", re.I))
    return row


COLS = ["pmid", "pmcid", "label", "fulltext", "source", "statement", "statement_where",
        "statement_fulltext", "repositories", "repositories_where", "repo_links",
        "repo_links_where", "dataset_ids", "dataset_ids_where", "data_dois", "data_dois_where",
        "n_data_citations", "data_citations", "n_supplementary", "supplementary_files",
        "das_mentions_supplementary", "error"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = p.parse_args()
    with open(STATEMENTS, newline="", encoding="utf-8") as f:
        papers = list(csv.DictReader(f))
    if a.limit:
        papers = papers[:a.limit]
    paths = [f"{RAW}/{r['pmcid']}.xml.gz" for r in papers
             if r["fulltext"] == "yes" and os.path.exists(f"{RAW}/{r['pmcid']}.xml.gz")]
    print(f"{len(papers)} papers, {len(paths)} full texts to analyse", flush=True)
    res = {}
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(process, paths, chunksize=50), 1):
            res[r["pmcid"]] = r
            if k % 10000 == 0:
                print(f"  {k}/{len(paths)}", flush=True)
    with open(OUT + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in papers:
            d = res.get(r["pmcid"], {})
            w.writerow({**{c: "" for c in COLS}, **r, **d,
                        "pmid": r["pmid"], "label": r["label"], "fulltext": r["fulltext"]})
    os.replace(OUT + ".tmp", OUT)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
