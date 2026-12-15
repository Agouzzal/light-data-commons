"""Local, internal DataCards catalogue server (Python standard library only).

    python src/catalogue/server.py [--db PATH] [--port 8765] [--open]

Serves the catalogue page and a small JSON API over the read-only SQLite index built by
build_index.py. Listens on 127.0.0.1 only and rejects requests whose Host header is not
local: the catalogue contains author e-mails and stays internal to the research team.
"""
import argparse
import csv
import io
import json
import os
import re
import sqlite3
import sys
import threading
import webbrowser
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_index import DEFAULT_CARDS, DEFAULT_OUT  # noqa: E402

STATIC = os.path.join(HERE, "static")
FACETS = ["country", "domain", "type", "design", "category", "route", "requirement", "reason",
          "sensitivity", "custodian_type"]
FLAGS = ["has_email", "has_holder", "has_procedure", "has_route", "has_orcid", "multiple_datasets"]
SORTS = {"year_desc": "c.year DESC, c.rowid", "year_asc": "c.year ASC, c.rowid",
         "size_desc": "c.sample_size IS NULL, c.sample_size DESC, c.rowid", "title": "c.title COLLATE NOCASE"}
LIST_COLS = ("card_id, pmid, pmcid, doi, year, title, pub_title, journal, description, countries,"
             " country_uncertain, data_types, domains, design, sample_label, period, location,"
             " category, html_access, route, requirements, custodian_name, organisation,"
             " contact_name, contact_role, contact_email, has_email, has_holder, has_procedure,"
             " has_orcid, multiple_datasets, dedup_n")
CSV_COLS = ["card_id", "pmid", "pmcid", "doi", "year", "title", "pub_title", "journal", "description",
            "countries", "country_uncertain", "country_text", "domains", "data_types", "design",
            "sensitivity", "sample_size", "sample_label", "period", "location", "population",
            "category", "html_access", "route", "requirements", "reasons", "custodian_name",
            "custodian_type", "scope_offered", "organisation", "contact_name", "contact_role",
            "contact_email", "contact_orcid", "has_email", "has_holder", "has_procedure",
            "multiple_datasets", "dedup_n", "statement"]
MAX_PAGE = 100

_local = threading.local()
DB_PATH = DEFAULT_OUT


def db():
    if not hasattr(_local, "con"):
        _local.con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, check_same_thread=False)
        _local.con.row_factory = sqlite3.Row
    return _local.con


def fts_query(q):
    """User text -> safe FTS5 query: quoted phrases kept, words quoted, trailing * = prefix,
    uppercase OR kept, everything else AND-ed."""
    out = []
    for phrase, word in re.findall(r'"([^"]+)"|(\S+)', q):
        if phrase:
            out.append('"' + phrase.replace('"', "") + '"')
        elif word == "OR":
            out.append("OR")
        else:
            prefix = word.endswith("*")
            w = re.sub(r"[^\w\-']", " ", word, flags=re.U).strip()
            for t in w.split():
                out.append('"' + t + '"' + ("*" if prefix else ""))
    while out and out[0] == "OR":
        out.pop(0)
    while out and out[-1] == "OR":
        out.pop()
    return " ".join(out)


def where(p, skip=None):
    """Query-string params -> (SQL condition, params). Values OR-ed inside a facet,
    facets AND-ed together. `skip` leaves one facet out (for disjunctive facet counts)."""
    conds, args = [], []
    q = fts_query(p.get("q", [""])[0])
    if q:
        conds.append("c.rowid IN (SELECT rowid FROM fts WHERE fts MATCH ?)")
        args.append(q)
    for f in FACETS:
        vals = [v for v in p.get(f, []) if v]
        if vals and f != skip:
            conds.append(f"c.rowid IN (SELECT rowid FROM facet WHERE f=? AND v IN ({','.join('?' * len(vals))}))")
            args += [f, *vals]
    org = p.get("org", [""])[0].strip()
    if org:
        conds.append("c.rowid IN (SELECT rowid FROM facet WHERE f='org' AND v LIKE ?)")
        args.append(f"%{org}%")
    for f in FLAGS:
        v = p.get(f, [""])[0]
        if v in ("0", "1"):
            conds.append(f"c.{f}=?")
            args.append(int(v))
    if p.get("country_certain", [""])[0] == "1":
        conds.append("c.country_uncertain=0")
    for k, op in (("year_min", ">="), ("year_max", "<=")):
        v = p.get(k, [""])[0]
        if v.isdigit():
            conds.append(f"c.year {op} ?")
            args.append(int(v))
    return (" AND ".join(conds) or "1"), args


def stats(cond, args):
    r = db().execute(f"""SELECT count(*) n, sum(has_email) has_email, sum(has_holder) has_holder,
        sum(has_procedure) has_procedure, sum(has_route) has_route, sum(has_orcid) has_orcid,
        sum(sample_size IS NOT NULL) has_size, sum(period != '') has_period,
        sum(multiple_datasets) multiple_datasets, sum(dedup_n > 0) dedup
        FROM cards c WHERE {cond}""", args).fetchone()
    return {k: r[k] or 0 for k in r.keys()}


def facet_counts(p):
    out = {}
    for f in FACETS:
        cond, args = where(p, skip=f)
        sub = "" if cond == "1" else f" AND rowid IN (SELECT c.rowid FROM cards c WHERE {cond})"
        rows = db().execute(f"SELECT v, count(*) n FROM facet WHERE f=?{sub} GROUP BY v ORDER BY n DESC",
                            [f, *args])
        out[f] = [[r["v"], r["n"]] for r in rows]
    return out


def search(p):
    cond, args = where(p)
    size = min(max(int(p.get("size", ["24"])[0] or 24), 1), MAX_PAGE)
    page = max(int(p.get("page", ["1"])[0] or 1), 1)
    sort = p.get("sort", ["relevance"])[0]
    q = fts_query(p.get("q", [""])[0])
    if sort == "relevance" and q:
        sql = (f"SELECT {LIST_COLS} FROM cards c JOIN "
               f"(SELECT rowid, bm25(fts, 10, 5, 4, 3, 2, 2, 1, 2, 2) s FROM fts WHERE fts MATCH ?) m "
               f"ON m.rowid=c.rowid WHERE {cond} ORDER BY m.s LIMIT ? OFFSET ?")
        rows = db().execute(sql, [q, *args, size, (page - 1) * size])
    else:
        order = SORTS.get(sort, SORTS["year_desc"])
        rows = db().execute(f"SELECT {LIST_COLS} FROM cards c WHERE {cond} ORDER BY {order} "
                            f"LIMIT ? OFFSET ?", [*args, size, (page - 1) * size])
    res = {"page": page, "size": size, "items": [dict(r) for r in rows], "stats": stats(cond, args)}
    if p.get("facets", ["0"])[0] == "1":
        res["facets"] = meta()["facets"] if cond == "1" else facet_counts(p)
    return res


_META = {}


def meta():
    if _META:
        return _META
    con = db()
    m = dict(con.execute("SELECT k, v FROM meta").fetchall())
    yr = con.execute("SELECT min(year), max(year) FROM cards").fetchone()
    _META.update({"meta": m, "years": list(yr), "global": stats("1", []), "facets": facet_counts({}),
                  "stale": stale(m)})
    return _META


def stale(m):
    try:
        st = os.stat(os.path.join(os.path.dirname(os.path.dirname(HERE)), m["source"]))
        return str(st.st_size) != m["source_size"] or str(int(st.st_mtime)) != m["source_mtime"]
    except (OSError, KeyError):
        return None


def card(card_id):
    r = db().execute("SELECT json, countries, country_uncertain, country_text, domains, organisation "
                     "FROM cards WHERE card_id=?", [card_id]).fetchone()
    if not r:
        return None
    c = json.loads(zlib.decompress(r["json"]))
    c["_catalogue"] = {"countries": r["countries"], "country_uncertain": bool(r["country_uncertain"]),
                       "country_text": r["country_text"], "domains": r["domains"],
                       "organisation": r["organisation"]}
    return c


def orgs(q):
    if len(q.strip()) < 2:
        return []
    rows = db().execute("SELECT v, count(*) n FROM facet WHERE f='org' AND v LIKE ? GROUP BY v "
                        "ORDER BY n DESC LIMIT 20", [f"%{q.strip()}%"])
    return [[r["v"], r["n"]] for r in rows]


def safe_cell(v):
    """Neutralise spreadsheet formulas in exported text."""
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + v
    return v


class Handler(BaseHTTPRequestHandler):
    server_version = "DataCardsCatalogue/1.0"

    def log_message(self, fmt, *a):
        if os.environ.get("CATALOGUE_LOG"):
            super().log_message(fmt, *a)

    def send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        if host not in ("127.0.0.1", "localhost", "::1"):
            return self.send(403, {"error": "local access only"})
        u = urlparse(self.path)
        p = parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                return self.static("index.html")
            if u.path.startswith("/static/"):
                return self.static(u.path[len("/static/"):])
            if u.path == "/api/meta":
                return self.send(200, meta())
            if u.path == "/api/search":
                return self.send(200, search(p))
            if u.path.startswith("/api/card/"):
                c = card(u.path[len("/api/card/"):])
                return self.send(200, c) if c else self.send(404, {"error": "not found"})
            if u.path == "/api/orgs":
                return self.send(200, orgs(p.get("q", [""])[0]))
            if u.path == "/api/export.csv":
                return self.export(p)
            return self.send(404, {"error": "not found"})
        except (ValueError, sqlite3.OperationalError) as e:
            return self.send(400, {"error": str(e)})

    def static(self, name):
        path = os.path.realpath(os.path.join(STATIC, name))
        if not path.startswith(os.path.realpath(STATIC) + os.sep) or not os.path.isfile(path):
            return self.send(404, {"error": "not found"})
        ctype = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8"}.get(os.path.splitext(path)[1], "application/octet-stream")
        with open(path, "rb") as f:
            self.send(200, f.read(), ctype)

    def export(self, p):
        cond, args = where(p)
        self.send_response(200)
        self.send_header("Content-Type", "text/csv; charset=utf-8")
        self.send_header("Content-Disposition", 'attachment; filename="datacards_export.csv"')
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        buf = io.StringIO()
        w = csv.writer(buf)
        self.wfile.write("﻿".encode())                     # Excel-friendly UTF-8
        w.writerow(CSV_COLS + ["pubmed_url", "pmc_url", "doi_url"])
        cur = db().execute(f"SELECT {', '.join(CSV_COLS)} FROM cards c WHERE {cond} ORDER BY c.rowid", args)
        for i, r in enumerate(cur, 1):
            w.writerow([safe_cell(r[k]) for k in CSV_COLS] + [
                f"https://pubmed.ncbi.nlm.nih.gov/{r['pmid']}/" if r["pmid"] else "",
                f"https://pmc.ncbi.nlm.nih.gov/articles/{r['pmcid']}/" if r["pmcid"] else "",
                f"https://doi.org/{r['doi']}" if r["doi"] else ""])
            if i % 500 == 0:
                self.wfile.write(buf.getvalue().encode())
                buf.seek(0)
                buf.truncate()
        self.wfile.write(buf.getvalue().encode())


def main():
    global DB_PATH
    ap = argparse.ArgumentParser(description="Local DataCards catalogue (internal use only)")
    ap.add_argument("--db", default=DEFAULT_OUT)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="open the catalogue in the default browser")
    a = ap.parse_args()
    DB_PATH = a.db
    if not os.path.exists(DB_PATH):
        sys.exit(f"Index not found: {DB_PATH}\nBuild it first: python src/catalogue/build_index.py "
                 f"(reads {os.path.relpath(DEFAULT_CARDS)})")
    m = meta()
    if m["stale"]:
        print("WARNING: cards.jsonl changed since the index was built; rebuild with build_index.py")
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"DataCards catalogue: {m['global']['n']} cards — {url}  (local only, Ctrl+C to stop)", flush=True)
    if a.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
