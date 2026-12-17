"""DataCards V1: one candidate card per on_request / restricted paper, no LLM.

Local only (JATS XML + existing CSVs). Every value carries its status
(author_stated / extracted / inferred / unknown), its method and, when it comes
from the text, an exact quote. A missing value stays null with status unknown.

Run from the repository root:
    python -m src.datacards_v1                 # all 52,078 papers
    python -m src.datacards_v1 --limit 200     # quick test
Outputs in data/filter_b/datacards/v1/:
    cards.jsonl            one card per line (schemas/datacard.schema.json)
    html/records_NNN.json  the same cards in the flat format of DataCards.html
    summary.json           coverage of every field, with denominators
"""
import argparse
import csv
import gzip
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from multiprocessing import Pool
from xml.etree import ElementTree as ET

csv.field_size_limit(10**9)
AV = "data/filter_b/availability"
RAW = "data/raw/fulltext_bulk"
OUT = "data/filter_b/datacards/v1"
VERSION = "datacards_v1.0"
XLINK = "{http://www.w3.org/1999/xlink}href"
CATEGORIES = ("on_request", "restricted")
SHARD = 1000

PERSONAL_DOMAINS = re.compile(
    r"@(gmail|googlemail|yahoo|ymail|hotmail|outlook|live|msn|aol|icloud|me|mail|"
    r"protonmail|proton|163|126|qq|sina|sohu|yandex|rediffmail|gmx|zoho)\.", re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}", re.I)
TRIAL = re.compile(r"\b(NCT\d{8}|ISRCTN\d{6,}|PACTR\d{12,}|CTRI/\d{4}/\d{2,3}/\d+|"
                   r"ChiCTR-?[A-Z]*-?\d{6,}|IRCT\d{6,}N?\d*|ACTRN\d{14}|TCTR\d{11}|"
                   r"SLCTR/\d{4}/\d+|DRKS\d{8}|KCT\d{7}|UMIN\d{9}|RBR-\w{6,})\b")
ETHICS = re.compile(r"[^.]*\b(ethic\w*\s+(?:review\s+)?(?:committee|board|approval|clearance)|"
                    r"institutional review board|\bIRB\b|research ethics)[^.]*\.", re.I)
ETHICS_REF = re.compile(r"\b(?:ref(?:erence)?\.?|no\.?|number|protocol|approval|code)\s*"
                        r"(?:number|no\.?|#)?\s*[:#]?\s*([A-Z]{0,8}[\w/.-]*\d[\w/.-]*)", re.I)

# Statement rules: (field, regex). One quote = the sentence that matched.
REQUIREMENTS = {
    "reasonable_request": r"reasonable request",
    "research_proposal": r"proposal|research plan|analysis plan|study protocol for|protocol submission|"
                         r"intended use|purpose of the request",
    "ethics_approval_of_requester": r"(?:with|after|following|subject to|require\w*)\s+(?:\w+\s+){0,4}"
                                    r"ethic\w* (?:approval|clearance)|IRB approval",
    "data_use_agreement": r"data (?:use|sharing|transfer|access|processing) agreement|\bDUA\b|\bDTA\b|"
                          r"material transfer agreement|signed agreement|confidentiality agreement",
    "custodian_permission": r"permission|approv(?:al|ed) (?:of|by|from)|with the (?:consent|agreement) of|"
                            r"authori[sz]ation",
    "non_commercial_only": r"non-?commercial|academic (?:purposes?|research) only|not for commercial",
    "deidentified_only": r"de-?identified|anonymi[sz]ed|anonymous data",
    "collaboration_or_coauthorship": r"collaborat|co-?authorship",
    "fee": r"\bfees?\b|cost recovery|charge",
}
REASONS = {
    "privacy": r"privacy|confidential|identif|sensitive",
    "ethics_committee": r"ethic|\bIRB\b|review board",
    "consent_scope": r"consent",
    "third_party_ownership": r"third[- ]party|owned by|property of|belong\w* to|proprietary",
    "legal_or_government": r"\blaw\b|legal|regulation|legislation|government|ministry|national policy",
    "commercial": r"commercial",
    "ongoing_analysis": r"ongoing|further (?:analys|publication)|not yet (?:been )?(?:completed|published)|"
                        r"future (?:publication|analys)",
}
CUSTODIAN_TYPES = [
    ("data_access_committee", r"data (?:access|management|sharing) committee|steering committee|access committee"),
    ("ethics_committee", r"ethic\w* (?:review )?(?:committee|board)|institutional review board|\bIRB\b"),
    ("government", r"minist\w+|government|national (?:institute|bureau|office|centre|center|statistics)|"
                   r"department of health|public health (?:agency|authority)|health bureau"),
    ("funder", r"foundation|wellcome|\bnih\b|gates"),
    ("third_party", r"third[- ]party"),
    ("institution", r"universit\w+|hospital|institute|institution|centre|center|council|programme|program"),
]
CUSTODIAN_KEYWORD = re.compile(
    r"Minist\w+|Committee|Board|Institute|University|Universit\w+|Hospital|Foundation|Centre|Center|"
    r"Council|Agency|Authority|Programme|Program|Department|Bureau|Trust|Organi[sz]ation|Network|Unit")
TIMING = [
    ("after", r"after\s+(?:(?:\d{1,2}\s+)?(?:january|february|march|april|may|june|july|august|september|"
              r"october|november|december)\s+)?\d{1,2}?,?\s*\d{4}"),
    ("embargo", r"embargo"),
    ("milestone", r"(?:\d+|six|twelve|three|two|one|eighteen|twenty-four)\s+(?:months?|years?)\s+"
                  r"(?:after|following|from)|after (?:the )?(?:end|completion|publication|close)|"
                  r"upon (?:completion|publication)|at the end of|once (?:the )?(?:study|trial|analys)"),
]
ROUTE_FROM_CUSTODIAN = {"data_access_committee": "data_access_committee",
                        "ethics_committee": "institutional_custodian",
                        "government": "government_body", "funder": "institutional_custodian",
                        "third_party": "institutional_custodian",
                        "institution": "institutional_custodian"}


def norm(s):
    return " ".join((s or "").split())


def text(e):
    return norm("".join(e.itertext())) if e is not None else ""


def sentences(s):
    return [x.strip() for x in re.split(r"(?<=[.;])\s+(?=[A-Z(\[])", s) if x.strip()]


def first_sentence_matching(s, rx):
    for sent in sentences(s):
        if re.search(rx, sent, re.I):
            return sent
    return None


def assertion(value, status, method, quote=None, section=None, source_url=None):
    if value is None or value == [] or value == "":
        return {"value": None if not isinstance(value, list) else [], "status": "unknown",
                "method": "none", "evidence": None}
    ev = {"quote": quote, "section": section, "source_url": source_url} if quote else None
    return {"value": value, "status": status, "method": method, "evidence": ev}


def unknown(list_=False):
    return {"value": [] if list_ else None, "status": "unknown", "method": "none", "evidence": None}


# ----------------------------------------------------------------- JATS
def person_name(c):
    n = c.find("name")
    if n is not None:
        given, sur = text(n.find("given-names")), text(n.find("surname"))
        return norm(f"{given} {sur}"), given, sur
    col = text(c.find("collab"))
    return col, "", col


def parse_jats(path):
    root = ET.parse(gzip.open(path)).getroot()
    am = root.find(".//article-meta")
    affs = {}
    for a in root.iter("aff"):
        for lab in a.findall("label"):
            lab.text = ""
        t = text(a)
        affs[a.get("id")] = t
    corresp_notes = [text(c) for c in (am.findall(".//author-notes/corresp") if am is not None else [])]
    note_emails = [e for c in (am.findall(".//author-notes/corresp") if am is not None else [])
                   for e in [text(x) for x in c.iter("email")]]
    authors = []
    for c in (am.findall(".//contrib-group/contrib") if am is not None else []):
        if c.get("contrib-type", "author") != "author":
            continue
        name, given, sur = person_name(c)
        orcid = next((text(x) for x in c.findall("contrib-id")
                      if "orcid" in (x.get("contrib-id-type", "") + text(x)).lower()), None)
        emails = [text(x) for x in c.iter("email")]
        aff_ids = [x.get("rid") for x in c.findall("xref[@ref-type='aff']")]
        aff = "; ".join(affs[i] for r in aff_ids for i in (r or "").split() if i in affs)
        if not aff:
            aff = "; ".join(text(x) for x in c.findall("aff"))
        if not aff and len(affs) == 1:
            aff = next(iter(affs.values()))
        corresp = c.get("corresp") == "yes" or c.find("xref[@ref-type='corresp']") is not None
        authors.append({"name": name, "given": given, "surname": sur, "orcid": orcid,
                        "emails": emails, "affiliation": aff or None, "corresp": corresp})
    # Attach note emails to corresponding authors that have none.
    corr = [a for a in authors if a["corresp"]]
    if note_emails:
        if len(corr) == 1 and not corr[0]["emails"]:
            corr[0]["emails"] = note_emails
        elif corr and not any(a["emails"] for a in corr):
            for a in corr:  # match e-mail local part to surname when possible
                a["emails"] = [e for e in note_emails
                               if a["surname"] and a["surname"].lower()[:4] in e.lower()] or []
            if not any(a["emails"] for a in corr):
                corr[0]["emails"] = note_emails
        elif not corr:
            for a in authors:
                if a["surname"] and any(a["surname"].lower() in n.lower() for n in corresp_notes):
                    a["corresp"], a["emails"] = True, a["emails"] or note_emails
                    break
    pub = None
    for kind in ("epub", "ppub", "pub", "collection"):
        for p in (am.findall("pub-date") if am is not None else []):
            if kind in (p.get("pub-type"), p.get("date-type"), p.get("publication-format")):
                y, m, d = (text(p.find(k)) for k in ("year", "month", "day"))
                if y:
                    pub = "-".join(x.zfill(2) for x in (y, m, d) if x)
                    break
        if pub:
            break
    lic = am.find(".//permissions/license") if am is not None else None
    licence = None
    if lic is not None:
        licence = lic.get(XLINK) or next((x.get(XLINK) for x in lic.iter("ext-link") if x.get(XLINK)), None) \
            or text(lic)[:200]
    funding = []
    for g in (am.findall(".//funding-group/award-group") if am is not None else []):
        src = text(g.find("funding-source"))
        ids = ", ".join(text(x) for x in g.findall("award-id"))
        if src:
            funding.append(f"{src} ({ids})" if ids else src)
    funding_quote = None
    if not funding:
        for sec in root.iter("sec"):
            if re.search(r"fund", text(sec.find("title")), re.I):
                funding_quote = text(sec)[:500]
                break
        if funding_quote is None:
            for fn in root.iter("fn"):
                if fn.get("fn-type") in ("financial-disclosure", "supported-by"):
                    funding_quote = text(fn)[:500]
                    break
    body = text(root.find(".//body"))
    back = text(root.find(".//back"))
    abstract = text(am.find("abstract")) if am is not None else ""
    ethics = ETHICS.search(body + " " + back)
    ethics_quote = norm(ethics.group(0))[:600] if ethics else None
    trials = sorted(set(TRIAL.findall(" ".join([abstract, body, back, text(am)]))))
    journal = text(root.find(".//journal-meta//journal-title"))
    return {"authors": authors, "pub_date": pub, "licence": licence, "funding": funding,
            "funding_quote": funding_quote, "ethics_quote": ethics_quote, "trials": trials,
            "journal": journal or None}


# ------------------------------------------------------------- statement rules
def custodian_from_statement(st):
    for kind, rx in CUSTODIAN_TYPES:
        m = re.search(rx, st, re.I)
        if not m:
            continue
        sent = first_sentence_matching(st, rx)
        # Named organisation: capitalised span around a keyword, if any.
        name = None
        for km in CUSTODIAN_KEYWORD.finditer(sent):
            left = sent[:km.start()].split()
            right = sent[km.end():].split()
            span = []
            for w in reversed(left[-8:]):
                if w[:1].isupper() or w.lower() in ("of", "and", "for", "the", "&", "de", "du"):
                    span.insert(0, w)
                else:
                    break
            tail = []
            for w in right[:8]:
                if w[:1].isupper() or w.lower() in ("of", "and", "for", "the", "&", "de"):
                    tail.append(w)
                else:
                    break
            cand = " ".join(span + [km.group(0)] + tail).strip(" ,.;:()")
            cand = re.sub(r"^(?:The|the|and|of|for)\s+", "", cand)
            cand = re.sub(r"(?:\s+(?:and|of|for|the|&|de|du))+$", "", cand)
            if len(cand.split()) >= 2:
                name = cand
                break
        return kind, name, sent
    return None, None, None


def statement_rules(st, authors):
    out = {}
    out["requirements"] = {}
    for k, rx in REQUIREMENTS.items():
        sent = first_sentence_matching(st, rx)
        if k == "fee":
            out["requirements"][k] = assertion(sent, "author_stated",
                                               "rule", sent, "das") if sent else unknown()
        else:
            out["requirements"][k] = (assertion(True, "author_stated", "rule", sent, "das")
                                      if sent else unknown())
    reasons, rq = [], None
    for k, rx in REASONS.items():
        sent = first_sentence_matching(st, rx)
        if sent:
            reasons.append(k)
            rq = rq or sent
    out["restriction_reasons"] = assertion(reasons, "author_stated", "rule", rq, "das")
    plan = None
    for kind, rx in TIMING:
        sent = first_sentence_matching(st, rx)
        if sent:
            m = re.search(rx, sent, re.I)
            plan = {"timingType": kind, "date": "", "dateLabel": norm(m.group(0)),
                    "conditions": "Timing stated by the authors; release not verified.",
                    "quote": sent, "sourceType": "Publication", "sourceUrl": "",
                    "recordedOn": "", "verifiedReleased": False}
            break
    out["availability_plan"] = plan
    kind, name, sent = custodian_from_statement(st)
    emails = list(dict.fromkeys(EMAIL.findall(st)))
    out["custodian"] = ({"value": name, "name": name, "type": kind, "email": None, "url": None,
                         "status": "author_stated", "method": "rule",
                         "evidence": {"quote": sent, "section": "das", "source_url": None}}
                        if kind else {"value": None, "name": None, "type": None, "email": None,
                                      "url": None, "status": "unknown", "method": "none",
                                      "evidence": None})
    # People named in the statement: e-mails, surnames, initials such as "(DP)" or "author MS".
    named = []
    for a in authors:
        hit = None
        if a["surname"] and len(a["surname"]) > 2 and re.search(rf"\b{re.escape(a['surname'])}\b", st):
            hit = first_sentence_matching(st, rf"\b{re.escape(a['surname'])}\b")
        else:
            ini = "".join(w[0] for w in (a["given"] + " " + a["surname"]).replace("-", " ").split()
                          if w[:1].isalpha()).upper()
            if len(ini) >= 2 and re.search(rf"(?:\(|\[|author\s+|Dr\.?\s+){re.escape(ini)}\b", st):
                hit = first_sentence_matching(st, rf"\b{re.escape(ini)}\b")
        if hit:
            named.append((a, hit))
    out["named_authors"] = named
    out["statement_emails"] = emails
    if kind in ROUTE_FROM_CUSTODIAN:
        route = ROUTE_FROM_CUSTODIAN[kind]
    elif named or emails:
        route = "named_person"
    elif re.search(r"corresponding author|the authors?|first author|senior author|\bauthors?\b", st, re.I):
        route = "author_request"
    else:
        route = "none_stated"
    rsent = first_sentence_matching(st, r"request|contact|available|obtain|access") or st[:300]
    out["declared_route"] = {"value": route, "status": "author_stated" if route != "none_stated" else "unknown",
                             "method": "rule", "evidence": {"quote": rsent, "section": "das",
                                                            "source_url": None}}
    scope = first_sentence_matching(st, r"de-?identified|anonymi[sz]ed|subset|transcript|"
                                        r"individual (?:participant|patient)|raw data|data dictionary|"
                                        r"aggregate|summary")
    out["scope_offered"] = assertion(scope, "author_stated", "rule", scope, "das")
    return out


# -------------------------------------------------------------------- card
def contact(a, role, source, quote, year, section):
    email = a["emails"][0] if a and a["emails"] else None
    return {"name": a["name"] if a else None, "role": role, "email": email,
            "all_emails": a["emails"] if a else [],
            "email_domain_type": ("personal" if email and PERSONAL_DOMAINS.search(email)
                                  else "institutional" if email else "unknown"),
            "orcid": a["orcid"] if a else None, "affiliation": a["affiliation"] if a else None,
            "source": source,
            "evidence": {"quote": quote, "section": section, "source_url": None} if quote else None,
            "published_year": year, "deliverability": "untested",
            "is_confirmed_data_holder": False}


def build(row):
    pmid, pmcid = row["pmid"], row["pmcid"]
    try:
        j = parse_jats(f"{RAW}/{pmcid}.xml.gz")
        err = None
    except Exception as e:  # noqa: BLE001 — the card is still produced, flagged
        j = {"authors": [], "pub_date": None, "licence": None, "funding": [], "funding_quote": None,
             "ethics_quote": None, "trials": [], "journal": None}
        err = f"{type(e).__name__}: {e}"
    st = row["statement"]
    rules = statement_rules(st, j["authors"])
    url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
    year = row["year"] or (j["pub_date"] or "")[:4] or None

    contacts, seen = [], set()

    def add(c):
        key = (c["name"], c["email"])
        if key not in seen and (c["name"] or c["email"]):
            seen.add(key)
            contacts.append(c)

    free_emails = [e for e in rules["statement_emails"]
                   if not any(e.lower() in [x.lower() for x in au["emails"]] for au in j["authors"])]
    for a, q in rules["named_authors"]:
        c = contact(a, "named_in_statement", "statement", q, year, "das")
        if not c["email"]:   # e-mail given in the statement, matched by name in its local part
            local = [e for e in free_emails if a["surname"] and
                     a["surname"].lower().replace(" ", "")[:4] in e.split("@")[0].lower()]
            if local:
                c["email"] = local[0]
                c["email_domain_type"] = "personal" if PERSONAL_DOMAINS.search(local[0]) else "institutional"
                free_emails.remove(local[0])
                rules["statement_emails"] = [e for e in rules["statement_emails"] if e != local[0]]
        add(c)
    for e in rules["statement_emails"]:
        owner = next((a for a in j["authors"] if e.lower() in [x.lower() for x in a["emails"]]), None)
        c = contact(owner, "named_in_statement", "statement",
                    first_sentence_matching(st, re.escape(e)), year, "das")
        c["email"] = e
        c["email_domain_type"] = "personal" if PERSONAL_DOMAINS.search(e) else "institutional"
        add(c)
    for a in [a for a in j["authors"] if a["corresp"]]:
        add(contact(a, "corresponding_author", "jats_corresp", None, year, None))
    if j["authors"]:
        add(contact(j["authors"][-1], "last_author", "jats_contrib", None, year, None))
        add(contact(j["authors"][0], "first_author", "jats_contrib", None, year, None))

    cat = row["availability_category"]
    countries = [c.strip() for c in re.split(r"[;,]", row["lmic_countries"] or "") if c.strip()]
    ids = []
    for t in j["trials"]:
        ids.append({"scheme": "trial_registry", "value": t, "where": "fulltext", "evidence": None})
    for v in filter(None, row["dataset_ids"].split(" | ")):
        ids.append({"scheme": "accession", "value": v, "where": row["dataset_ids_where"] or "fulltext",
                    "evidence": None})
    for v in filter(None, row["data_dois"].split(" | ")):
        ids.append({"scheme": "data_doi", "value": v, "where": row["data_dois_where"] or "fulltext",
                    "evidence": None})
    repo = row["repositories_das"] or None
    gaps = ["dataset title (LLM pending)", "description (LLM pending)", "data types (LLM pending)",
            "sample size (LLM pending)", "collection period (LLM pending)", "variables (LLM pending)",
            "file format and size unconfirmed", "dataset licence unknown",
            "contact deliverability untested"]
    if not any(c["email"] for c in contacts):
        gaps.append("no published e-mail found")

    card = {
        "schema_version": "0.1",
        "card_id": f"GDC-S-{pmid}-1",
        "merged_ids": [],
        "dataset": {
            "title": unknown(), "description": unknown(), "study_design": unknown(),
            "data_types": unknown(True),
            "countries": assertion(countries, "inferred", "llm", None) if countries else unknown(True),
            "subnational_location": unknown(), "population": unknown(),
            "sample_size": {**unknown(), "unit": None, "label": None, "explanation": None},
            "collection_period": {**unknown(), "start": None, "end": None, "label": None},
            "variables": unknown(), "data_language": unknown(True),
            "file_format": unknown(), "file_size_bytes": unknown(),
            "sensitivity_flags": unknown(True), "dataset_version": unknown(),
            "cohort_family": unknown(), "identifiers": ids,
        },
        "publications": [{
            "pmid": pmid, "pmcid": pmcid, "doi": row["doi"] or None, "role": "primary",
            "title": row["title"], "journal": j["journal"], "year": year,
            "published_date": j["pub_date"], "article_licence": j["licence"],
            "statement": {"text": st, "category": cat, "category_method": "rules_v1",
                          "location": row["statement_source"], "source_url": url},
            "screening": {"decision": row["screening_decision"],
                          "score": float(row["score"]) if row["score"] else None,
                          "lmic_countries": row["lmic_countries"] or None,
                          "new_dataset_why": None, "human_verified": False},
            "funding": (assertion(j["funding"], "extracted", "jats") if j["funding"] else
                        assertion([j["funding_quote"]], "author_stated", "jats", j["funding_quote"],
                                  "funding") if j["funding_quote"] else unknown(True)),
            "ethics_approval": assertion(j["ethics_quote"], "author_stated", "rule", j["ethics_quote"],
                                         "ethics"),
            "trial_registration": assertion(j["trials"], "extracted", "rule", None),
        }],
        "access": {
            "html_access": HTML_ACCESS.get(cat, "unclear"),
            "html_access_note": HTML_ACCESS_NOTE.get(cat, "Access not verified"),
            "declared_category": cat,
            "declared_route": rules["declared_route"],
            "custodian": rules["custodian"],
            "scope_offered": rules["scope_offered"],
            "requirements": rules["requirements"],
            "restriction_reasons": rules["restriction_reasons"],
            "availability_plan": rules["availability_plan"],
            "repository": {"url": repo, "where_found": "das" if repo else None, "verified": False,
                           "verified_on": None, "files": []},
            "verified_open": False,
        },
        "contacts": contacts,
        "contact_history": [],
        "review": {"eligibility_status": "llm_screened_not_human_verified",
                   "dedup_status": "unreviewed", "dedup_candidates": [], "priority_score": None,
                   "gaps": gaps, "reviewer_notes": None},
        "provenance": {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       "pipeline_version": VERSION,
                       "sources": ["availability_final_filter_b.csv", f"{RAW}/{pmcid}.xml.gz"],
                       "llm": None, "parse_error": err},
    }
    return card


# ------------------------------------------------------------- dedup, html
def dedup(cards):
    """Strong keys only (trial id, accession, data DOI). Nothing is merged."""
    by_key = defaultdict(set)
    for c in cards:
        for i in c["dataset"]["identifiers"]:
            if i["scheme"] in ("trial_registry", "data_doi") or i["scheme"] == "accession":
                by_key[(i["scheme"], i["value"].upper())].add(c["card_id"])
    n_groups = 0
    links = defaultdict(set)
    for k, ids in by_key.items():
        if 1 < len(ids) <= 50:          # very common IDs (e.g. reference datasets) are not a signal
            n_groups += 1
            for a in ids:
                links[a] |= ids - {a}
    for c in cards:
        if links[c["card_id"]]:
            c["review"]["dedup_status"] = "candidate_duplicate"
            c["review"]["dedup_candidates"] = sorted(links[c["card_id"]])
    return n_groups


def v(a, default):
    return a["value"] if a and a.get("value") not in (None, [], "") else default


def to_html(c):
    p = c["publications"][0]
    acc = c["access"]
    req = acc["requirements"]
    cust = acc["custodian"]
    people = [x for x in c["contacts"] if x["email"]][:3] or c["contacts"][:1]
    route_bits = []
    r = acc["declared_route"]["value"]
    route_bits.append({"author_request": "Request to the authors",
                       "named_person": "Request to the person named in the statement",
                       "institutional_custodian": "Request through the institution named in the statement",
                       "data_access_committee": "Application to a data access committee",
                       "government_body": "Permission from a government body",
                       "none_stated": "Route not stated"}.get(r, r))
    if cust["name"]:
        route_bits.append(f"custodian named: {cust['name']}")
    conds = [k.replace("_", " ") for k, a in req.items() if a["value"] is True and k != "reasonable_request"]
    if conds:
        route_bits.append("stated conditions: " + ", ".join(conds))
    if not any(x["role"] in ("named_in_statement",) for x in c["contacts"]):
        route_bits.append("corresponding author listed as potential contact, not confirmed data holder")
    claim = {"on_request": "Author-stated: available on request",
             "restricted": "Author-stated: restricted access"}[acc["declared_category"]]
    dua = ("Required in statement" if req["data_use_agreement"]["value"] else "Not specified")
    ds = c["dataset"]
    return {
        "id": c["card_id"], "title": v(ds["title"], p["title"]),
        "types": v(ds["data_types"], []),
        "country": "; ".join(v(ds["countries"], [])) or "Not extracted",
        "organization": next((x["affiliation"] for x in c["contacts"] if x["affiliation"]), "Not extracted"),
        "description": v(ds["description"], "Dataset description not yet extracted."),
        "access": acc["html_access"], "origin": "Systematic screening", "originKey": "screening",
        "evidence": "Automatic extraction (rules, JATS); human verification pending",
        "count": ds["sample_size"].get("label") or "Not extracted",
        "countExplanation": ds["sample_size"].get("explanation") or "Not extracted",
        "size": "Not reported", "format": "Not confirmed",
        "period": ds["collection_period"].get("label") or "Not extracted",
        "population": v(ds["population"], "Not extracted"),
        "language": ", ".join(v(ds["data_language"], [])) or "Not extracted",
        "variables": v(ds["variables"], "Not extracted"),
        "version": "Not extracted", "family": v(ds["cohort_family"], "Not yet linked"),
        "licence": "Not specified; confirm with custodian", "fee": "Not documented", "dua": dua,
        "claim": claim, "publicEvidence": "No public release verified",
        "route": "; ".join(route_bits) + ".",
        "repository": acc["repository"]["url"] or "", "verifiedOpen": False,
        "author": "; ".join(x["name"] for x in people if x["name"]) or "Not extracted",
        "email": "; ".join(x["email"] for x in people if x["email"]),
        "paper": p["title"], "paperUrl": p["statement"]["source_url"], "doi": p["doi"] or "",
        "pmid": p["pmid"], "published": p["published_date"] or p["year"] or "",
        "statement": p["statement"]["text"], "statementExtracted": True,
        "statementLocation": f"Data availability ({p['statement']['location']}); source publication",
        "statementUrl": p["statement"]["source_url"],
        "checked": c["provenance"]["generated_at"][:10], "gaps": " / ".join(c["review"]["gaps"]),
        "related": "; ".join(c["review"]["dedup_candidates"][:10]),
        "custodian": "Not contacted yet", "contactStatus": "Not contacted yet",
        "repositoryLabel": "Repository named in statement (not verified)" if acc["repository"]["url"]
        else "Dataset or repository link",
        "files": [], "contactHistory": [],
        "eligibilityStatus": "Eligible by LLM screening; not human-verified",
        "availabilityPlan": acc["availability_plan"],
        "declaredCategory": acc["declared_category"],
    }


# Validated mapping (team decision): the original category is always kept in declared_category.
HTML_ACCESS = {"on_request": "conditional", "restricted": "conditional",
               "not_available": "inaccessible", "open": "unclear", "in_paper": "unclear"}
HTML_ACCESS_NOTE = {
    "on_request": "Conditional access as declared by the authors (on request)",
    "restricted": "Conditional access as declared by the authors (restricted)",
    "not_available": "Unavailability declared by the authors; not verified",
    "open": "Authors declare open data; repository/files not verified",
    "in_paper": "Data declared in paper/supplement; individual-level data not confirmed",
}


def coverage(cards):
    n = len(cards)
    c = Counter()
    for k in cards:
        ct = k["contacts"]
        c["any_contact_email"] += any(x["email"] for x in ct)
        c["corresponding_author"] += any(x["role"] == "corresponding_author" for x in ct)
        c["corresponding_with_email"] += any(x["role"] == "corresponding_author" and x["email"] for x in ct)
        c["named_in_statement"] += any(x["role"] == "named_in_statement" for x in ct)
        c["orcid_any_contact"] += any(x["orcid"] for x in ct)
        c["personal_email_first_contact"] += bool(ct and ct[0]["email_domain_type"] == "personal")
        a = k["access"]
        c["custodian_type"] += a["custodian"]["type"] is not None
        c["custodian_named"] += a["custodian"]["name"] is not None
        c["availability_plan"] += a["availability_plan"] is not None
        c["scope_offered"] += a["scope_offered"]["value"] is not None
        c["any_requirement_beyond_request"] += any(
            x["value"] for kk, x in a["requirements"].items() if kk != "reasonable_request")
        c["restriction_reason"] += bool(a["restriction_reasons"]["value"])
        for kk, x in a["requirements"].items():
            c[f"req_{kk}"] += bool(x["value"])
        c[f"route_{a['declared_route']['value']}"] += 1
        p = k["publications"][0]
        c["published_date"] += bool(p["published_date"])
        c["funding"] += bool(p["funding"]["value"])
        c["ethics_quote"] += bool(p["ethics_approval"]["value"])
        c["trial_registration"] += bool(p["trial_registration"]["value"])
        c["identifiers_any"] += bool(k["dataset"]["identifiers"])
        c["dedup_candidate"] += k["review"]["dedup_status"] == "candidate_duplicate"
        c["parse_error"] += bool(k["provenance"]["parse_error"])
    return {"denominator_cards": n, **{kk: {"n": vv, "pct": round(100 * vv / n, 1)}
                                       for kk, vv in sorted(c.items())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    with open(f"{AV}/availability_final_filter_b.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["availability_category"] in CATEGORIES]
    rows.sort(key=lambda r: int(r["pmid"]))
    if a.limit:
        rows = rows[:a.limit]
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        cards = pool.map(build, rows, chunksize=200)
    n_groups = dedup(cards)
    os.makedirs(f"{a.out}/html", exist_ok=True)
    tmp = f"{a.out}/cards.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for c in cards:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    os.replace(tmp, f"{a.out}/cards.jsonl")
    for old in os.listdir(f"{a.out}/html"):
        os.remove(f"{a.out}/html/{old}")
    for i in range(0, len(cards), SHARD):
        with open(f"{a.out}/html/records_{i // SHARD:03d}.json", "w", encoding="utf-8") as f:
            json.dump([to_html(c) for c in cards[i:i + SHARD]], f, ensure_ascii=False)
    summary = {"version": VERSION, "cards": len(cards),
               "by_category": dict(Counter(r["availability_category"] for r in rows)),
               "dedup_groups_strong_keys": n_groups, "coverage": coverage(cards)}
    with open(f"{a.out}/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
