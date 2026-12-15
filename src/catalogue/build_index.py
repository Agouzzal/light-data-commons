"""Build the read-only SQLite index behind the local DataCards catalogue.

    python src/catalogue/build_index.py [--cards PATH] [--out PATH]

Reads the enriched DataCards (cards.jsonl, never modified) and writes one SQLite file with:
  cards  one row per card: display columns, filter flags and the full card JSON (zlib)
  facet  (rowid, f, v) rows for multi-valued filters (country, domain, data type, ...)
  fts    FTS5 full-text index for keyword search

Derived at indexing time only (labelled as such in the interface, not written to the cards):
countries normalised from the screening free text, medical domains (keyword rules),
organisations (from affiliations), and the contact / holder / procedure flags.
"""
import argparse
import json
import os
import sqlite3
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vocab import countries_from, domains_from, organisation_from  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_CARDS = os.path.join(ROOT, "data/filter_b/datacards/v1_llm/cards.jsonl")
DEFAULT_OUT = os.path.join(ROOT, "data/filter_b/datacards/catalogue/catalogue.sqlite")

# Routes / requirements that count as a *documented access procedure* (beyond "ask the
# authors on reasonable request"). Definition shown in the interface.
PROCEDURE_ROUTES = {"data_access_committee", "institutional_custodian", "government_body"}
PROCEDURE_REQS = {"research_proposal", "ethics_approval_of_requester", "data_use_agreement",
                  "custodian_permission", "non_commercial_only", "deidentified_only",
                  "collaboration_or_coauthorship", "fee"}

SCHEMA = """
CREATE TABLE cards (
  rowid INTEGER PRIMARY KEY, card_id TEXT UNIQUE, pmid TEXT, pmcid TEXT, doi TEXT,
  year INTEGER, title TEXT, pub_title TEXT, journal TEXT, description TEXT,
  countries TEXT, country_uncertain INTEGER, country_text TEXT,
  data_types TEXT, domains TEXT, design TEXT, sensitivity TEXT,
  sample_size INTEGER, sample_label TEXT, period TEXT, location TEXT, population TEXT,
  category TEXT, html_access TEXT, route TEXT, requirements TEXT, reasons TEXT,
  custodian_name TEXT, custodian_type TEXT, scope_offered TEXT,
  organisation TEXT, contact_name TEXT, contact_role TEXT, contact_email TEXT, contact_orcid TEXT,
  has_email INTEGER, has_holder INTEGER, has_procedure INTEGER, has_route INTEGER,
  has_orcid INTEGER, multiple_datasets INTEGER, dedup_n INTEGER, statement TEXT, json BLOB);
CREATE TABLE facet (rowid INTEGER, f TEXT, v TEXT);
CREATE VIRTUAL TABLE fts USING fts5(title, description, pub_title, population, variables,
  location, statement, organisations, countries, tokenize='unicode61 remove_diacritics 2');
CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT);
"""


def val(a, default=None):
    return a.get("value", default) if isinstance(a, dict) else default


def row_of(rowid, c):
    ds, pub, acc = c["dataset"], c["publications"][0], c["access"]
    contacts = c.get("contacts") or []
    first = contacts[0] if contacts else {}
    countries, uncertain, ctext = countries_from(pub["screening"].get("lmic_countries"))
    title = val(ds["title"]) or pub["title"]
    desc = val(ds["description"]) or ""
    population = val(ds["population"]) or ""
    variables = val(ds["variables"]) or ""
    domains = domains_from(" ".join([title or "", desc, population, variables, pub["title"] or ""]))
    reqs = sorted(k for k, v in acc["requirements"].items() if v.get("value"))
    reasons = val(acc["restriction_reasons"]) or []
    route = val(acc["declared_route"]) or "none_stated"
    cust = acc["custodian"]
    orgs = [o for o in dict.fromkeys([organisation_from(x.get("affiliation")) for x in contacts]
                                     + [cust.get("name")]) if o]
    named = [x for x in contacts if x["role"] == "named_in_statement"]
    has_holder = bool(cust.get("name") or named)
    has_procedure = route in PROCEDURE_ROUTES or bool(set(reqs) & PROCEDURE_REQS)
    ss = val(ds["sample_size"])
    try:
        year = int(pub.get("year") or 0) or None
    except ValueError:
        year = None
    r = dict(
        rowid=rowid, card_id=c["card_id"], pmid=pub.get("pmid"), pmcid=pub.get("pmcid"),
        doi=pub.get("doi"), year=year, title=title, pub_title=pub["title"],
        journal=pub.get("journal"), description=desc,
        countries="; ".join(countries), country_uncertain=int(uncertain), country_text=ctext,
        data_types="; ".join(val(ds["data_types"]) or []), domains="; ".join(domains),
        design=val(ds["study_design"]) or "", sensitivity="; ".join(val(ds["sensitivity_flags"]) or []),
        sample_size=ss if isinstance(ss, int) else None, sample_label=ds["sample_size"].get("label") or "",
        period=val(ds["collection_period"]) or "", location=val(ds["subnational_location"]) or "",
        population=population, category=acc["declared_category"], html_access=acc["html_access"],
        route=route, requirements="; ".join(reqs), reasons="; ".join(reasons),
        custodian_name=cust.get("name"), custodian_type=cust.get("type"),
        scope_offered=val(acc["scope_offered"]) or "",
        organisation=orgs[0] if orgs else None,
        contact_name=first.get("name"), contact_role=first.get("role"),
        contact_email=first.get("email"), contact_orcid=first.get("orcid"),
        has_email=int(any(x.get("email") for x in contacts)), has_holder=int(has_holder),
        has_procedure=int(has_procedure), has_route=int(route != "none_stated"),
        has_orcid=int(any(x.get("orcid") for x in contacts)),
        multiple_datasets=int("several datasets" in (c["review"].get("reviewer_notes") or "")),
        dedup_n=len(c["review"].get("dedup_candidates") or []),
        statement=pub["statement"]["text"],
        json=zlib.compress(json.dumps(c, ensure_ascii=False).encode(), 6),
    )
    facets = ([("country", x) for x in countries or ["Not specified"]]
              + [("domain", x) for x in domains]
              + [("type", x) for x in val(ds["data_types"]) or ["Not extracted"]]
              + [("design", r["design"] or "unclear"), ("category", r["category"]),
                 ("route", route), ("access", r["html_access"])]
              + [("requirement", x) for x in reqs] + [("reason", x) for x in reasons]
              + [("sensitivity", x) for x in val(ds["sensitivity_flags"]) or []]
              + [("custodian_type", r["custodian_type"])] * bool(r["custodian_type"])
              + [("org", o) for o in orgs])
    fts = (title, desc, pub["title"], population, variables, r["location"], r["statement"],
           " | ".join(orgs + [x.get("affiliation") or "" for x in contacts]), ctext)
    return r, facets, fts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cards", default=DEFAULT_CARDS)
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tmp = a.out + ".building"
    if os.path.exists(tmp):
        os.remove(tmp)
    db = sqlite3.connect(tmp)
    db.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;" + SCHEMA)
    t0, n, cols = time.time(), 0, None
    with open(a.cards, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            r, facets, fts = row_of(i, json.loads(line))
            if cols is None:
                cols = list(r)
                ins = f"INSERT INTO cards ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})"
            db.execute(ins, [r[k] for k in cols])
            db.executemany("INSERT INTO facet VALUES (?,?,?)", [(i, k, v) for k, v in facets])
            db.execute("INSERT INTO fts (rowid, title, description, pub_title, population, variables,"
                       " location, statement, organisations, countries) VALUES (?,?,?,?,?,?,?,?,?,?)",
                       (i, *fts))
            n = i
            if i % 10000 == 0:
                print(f"  {i} cards ({time.time() - t0:.0f}s)", flush=True)
    db.executescript("""
      CREATE INDEX facet_fv ON facet(f, v, rowid); CREATE INDEX facet_r ON facet(rowid);
      CREATE INDEX cards_year ON cards(year); CREATE INDEX cards_ss ON cards(sample_size);
      CREATE INDEX cards_flags ON cards(has_email, has_holder, has_procedure);
      INSERT INTO fts(fts) VALUES('optimize'); ANALYZE;""")
    st = os.stat(a.cards)
    db.executemany("INSERT INTO meta VALUES (?,?)", [
        ("source", os.path.relpath(a.cards, ROOT)), ("source_size", str(st.st_size)),
        ("source_mtime", str(int(st.st_mtime))), ("cards", str(n)),
        ("built_at", time.strftime("%Y-%m-%dT%H:%M:%S"))])
    db.commit()
    db.close()
    os.replace(tmp, a.out)
    print(f"{n} cards indexed -> {a.out} ({os.path.getsize(a.out) / 1e6:.0f} MB, "
          f"{time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
